# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Bake leaderboard JSON snapshots into the static board at docs/leaderboard/index.html.

Reads the full-benchmark report output, joins model metadata from `models.toml`
(params/type/display name — METADATA, not a scoring concern, so it lives outside the
frozen scorer), and regenerates the block between the __BAKE_START__/__BAKE_END__ markers.
The HTML is the product for v0; data-driven serving is tracked separately (issue #21).

  uv run scripts/bake_leaderboard.py \
      --full data/full-2026-08/leaderboard.json
  # Merging the baked page to main deploys it: .github/workflows/sync-leaderboard.yml uploads
  # docs/leaderboard/ to the Space finebooks/bhl-ocr-leaderboard.

The 372-page sample board was DROPPED on 2026-08-04. Its raw completions were cached
neither locally nor in any bucket — only its scorecards survive — so it could not be
re-scored under POSTPROC 3, and nine of its ten models are in the full run anyway. Left
in place it would have shown DeepSeek-OCR at 0.1017 beside the corrected 0.0617, a gap
a reader would attribute to sample size rather than to the grounding-markup fix.
"""

import argparse
import datetime
import json
import pathlib
import re
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
HTML = ROOT / "docs" / "leaderboard" / "index.html"
MODELS_PATH = ROOT / "models.toml"


def load_models(path: pathlib.Path = MODELS_PATH) -> dict[str, dict]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


MODELS = load_models()


def _round(value, digits=4):
    return None if value is None else round(value, digits)


def _row(model_id, card, *, with_strata):
    meta = MODELS[model_id]
    org = model_id.split("/")[0] if "/" in model_id else "—"
    pipeline = meta.get("pipeline")
    row = {
        "name": meta["display"],
        "org": org,
        "model_id": model_id,
        "repo": None if pipeline is not None else meta.get("repo", model_id),
        "pipeline": pipeline,
        "type": meta["type"],
        "params": meta.get("params"),
        "cer_read": _round(card["cer_reading_micro"]),
        "cer_all": _round(card["cer_reading_all_pages_micro"]),
        "ci_all": [_round(card["cer_all_pages_ci"][0]), _round(card["cer_all_pages_ci"][1])],
        "cer_dip": _round(card["cer_diplomatic_micro"]),
        "ci": [_round(card["cer_ci"][0]), _round(card["cer_ci"][1])]
        if card.get("cer_ci")
        else None,
        "recall": _round(card["recall_micro"]),
        "overx": _round(card["over_extraction_micro"]),
        "furn": _round(card["furniture_global_token_recall_micro"]),
        "lang": {k: _round(v) for k, v in (card.get("by_language") or {}).items()},
        "n": card["n"],  # already the successful-page count (submitted - errors)
        "err": card.get("producer_errors", card["errors"]),
        # Repetition-loop rate: a board column, not a diagnostic. Truncated pages are
        # excluded from every number but cer_all, which counts them as pages with no output.
        # A loop on a page with no reference text costs nothing in cer_all, so the rate and
        # the page count sit next to the headline.
        "looped": card["truncated"],
        "loop": _round(card.get("truncation_rate"), 5),
        "eligible": card.get("eligible", True),
    }
    if with_strata:
        strata = card.get("by_sample_stratum") or {}
        row["content_cer"] = _round(
            (strata.get("content") or {}).get("cer_reading_micro")
        )
        row["sparse_cer"] = _round(
            (strata.get("sparse_blank") or {}).get("cer_reading_micro")
        )
    return row


def load_board(path, *, with_strata):
    board = json.loads(pathlib.Path(path).read_text())
    if board["schema_version"] != "2.2":
        raise SystemExit(
            f"{path} has report schema {board['schema_version']}; the board needs 2.2 (all-pages "
            "CER). Regenerate it from the scorecards with runners/leaderboard.py."
        )
    scored, excluded = [], []
    # order = eligible models only; ineligible_order models never enter the ranked DATA table.
    for model_id in board["order"]:
        card = board["scorecards"][model_id]
        if model_id not in MODELS:
            raise SystemExit(
                f"Model {model_id!r} has no entry in models.toml — add display/type/params first."
            )
        scored.append(_row(model_id, card, with_strata=with_strata))
    for model_id in board.get("ineligible_order", []):
        card = board["scorecards"][model_id]
        if model_id not in MODELS:
            raise SystemExit(
                f"Model {model_id!r} has no entry in models.toml — add display/type/params first."
            )
        excluded.append(
            {
                "name": MODELS[model_id]["display"],
                "model_id": model_id,
                "err": card.get("producer_errors", card["errors"]),
                "missing": card.get("missing", 0),
                "n": card["n"],
                "submitted": card["submitted"],
                "all_errored": card["cer_reading_micro"] is None,
            }
        )
    scored.sort(key=lambda r: r["cer_all"])
    return board, scored, excluded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default=str(ROOT / "data" / "full" / "leaderboard.json"))
    ap.add_argument(
        "--baked-date",
        default=None,
        help="date stamped on the board (defaults to today, ISO)",
    )
    ap.add_argument(
        "--board-version",
        default=None,
        help="git tag this board state is released under (defaults to board-<baked date>)",
    )
    args = ap.parse_args()

    full_board, full_rows, full_excluded = load_board(args.full, with_strata=True)
    fp = full_board["provenance"]
    baked = args.baked_date or datetime.datetime.now(tz=datetime.timezone.utc).date().isoformat()

    prov = {
        "norm": fp["norm_version"],
        "scorer": fp["scorer_version"],
        "postproc": fp["postproc_version"],
        "grapheme": fp["score"]["grapheme_mode"],
        "volumes": 6,
        "full_pages": fp["page_count"],
        "baked": baked,
        # The tag a reader cites: scores and ranks change between tags, never within one.
        "version": args.board_version or f"board-{baked}",
    }

    block = (
        "/* __BAKE_START__ — generated by scripts/bake_leaderboard.py; do not edit by hand */\n"
        f"const PROV={json.dumps(prov)};\n"
        f"const DATA={json.dumps(full_rows)};\n"
        f"const EXCLUDED={json.dumps(full_excluded)};\n"
        "/* __BAKE_END__ */"
    )
    html = HTML.read_text()
    pattern = re.compile(r"/\* __BAKE_START__.*?__BAKE_END__ \*/", re.DOTALL)
    if not pattern.search(html):
        raise SystemExit("Bake markers not found in leaderboard/index.html.")
    HTML.write_text(pattern.sub(lambda _: block, html))
    print(
        f"Baked {len(full_rows)} models on the full 2,165-page benchmark "
        f"({len(full_excluded)} excluded) into {HTML.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
