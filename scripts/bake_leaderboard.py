# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Bake leaderboard JSON snapshots into the static board at docs/leaderboard/index.html.

Reads the full-benchmark report output, joins model metadata
(params/type/display name — METADATA, not a scoring concern, so it lives here and not in the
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

ROOT = pathlib.Path(__file__).resolve().parent.parent
HTML = ROOT / "docs" / "leaderboard" / "index.html"

# Parameter counts (billions), model family, short display name.
#
# Counts are MEASURED, not transcribed from the model name or card — every weight in the
# repo's safetensors index, summed across dtypes, so vision towers and projectors are
# included. Regenerate with:
#
#   from huggingface_hub import get_safetensors_metadata
#   sum(get_safetensors_metadata(model_id).parameter_count.values()) / 1e9
#
# Measured 2026-08-03. Two names mislead badly enough to be worth stating: GLM-OCR is
# 1.33B (widely listed as 0.9B, including in uv-scripts/ocr/models.json), and
# olmOCR-2-7B is 8.29B once its vision tower is counted.
META = {
    "ATH-MaaS/OvisOCR2": (0.853, "specialist", "OvisOCR2"),
    "datalab-to/surya-ocr-2": (0.686, "specialist", "surya-ocr-2"),
    "zai-org/GLM-OCR": (1.325, "specialist", "GLM-OCR"),
    "rednote-hilab/dots.mocr": (3.039, "specialist", "dots.mocr"),
    "rednote-hilab/dots.ocr": (3.039, "specialist", "dots.ocr"),
    "deepseek-ai/DeepSeek-OCR": (3.336, "specialist", "DeepSeek-OCR"),
    "lightonai/LightOnOCR-2-1B": (1.006, "specialist", "LightOnOCR-2"),
    "allenai/olmOCR-2-7B-1025-FP8": (8.294, "specialist", "olmOCR-2"),
    "ds4sd/SmolDocling-256M-preview": (0.256, "specialist", "SmolDocling"),
    "tiiuae/Falcon-OCR": (0.3, "specialist", "Falcon-OCR (v1)"),
    # A different model published under the same repo id: TII replaced the weights in place
    # on 2026-09-11. The board keeps both rows; REPOS maps the versioned key back to the repo.
    "tiiuae/Falcon-OCR@v1.5": (0.3, "specialist", "Falcon-OCR 1.5"),
    "PaddlePaddle/PaddleOCR-VL-1.6": (0.959, "specialist", "PaddleOCR-VL-1.6"),
    "PaddlePaddle/PP-OCRv6_medium": (None, "classical", "PP-OCRv6"),
    "tesseract-5": (None, "classical", "Tesseract 5"),
    # kraken's PP-OCRv6, which is NOT PaddlePaddle's despite the shared architecture name — the
    # entry above is Baidu's own detection+recognition pair, this one is Benjamin Kiessling's
    # from-scratch retrain on historical ATR corpora for kraken. Both are on the board on
    # purpose; the display names have to keep them apart for a reader who only sees the column.
    #
    # 0.0159B is the RECOGNISER, summed from the safetensors header the same way as every other
    # row (15,920,372 parameters). It excludes kraken's bundled blla segmenter, which ships
    # inside the package, publishes no parameter count, and is not something a user picks — so
    # the row is a pipeline like Tesseract and PP-OCRv6, hence the PIPELINES entry below.
    # Type "classical": the board's vocabulary is {VLM, specialist, classical} and a CTC line
    # recogniser behind a layout segmenter is Tesseract's shape, not a generative page model's.
    "kraken/PP-OCRv6-medium": (0.0159, "classical", "kraken PP-OCRv6"),
    # Added 2026-08-04 for the full-2026-08 run, measured the same way. Note
    # Unlimited-OCR is 3.336B — byte-identical to DeepSeek-OCR's count, and it ships
    # DeepSeek's NGram anti-repetition processor pattern too, so treat the two as
    # architecturally related rather than independent data points.
    "deepseek-ai/DeepSeek-OCR-2": (3.389, "specialist", "DeepSeek-OCR-2"),
    "baidu/Unlimited-OCR": (3.336, "specialist", "Unlimited-OCR"),
    "baidu/Qianfan-OCR": (4.741, "specialist", "Qianfan-OCR"),
    # The only VLM on the board, and the reason the generalist-vs-specialist comparison
    # exists again after the router-served entries were withdrawn. Type is "VLM", NOT
    # "generalist": the board's CATCOL/filter vocabulary is {VLM, specialist, classical},
    # and an unknown type renders a colourless dot with no error.
    "Qwen/Qwen3.5-9B": (9.653, "VLM", "Qwen3.5-9B"),
    # Added 2026-10-23, measured the same way (safetensors header).
    "lightonai/LightOnOCR-3-4B": (4.539, "specialist", "LightOnOCR-3-4B"),
    "lightonai/LightOnOCR-3-0.8B": (0.853, "specialist", "LightOnOCR-3-0.8B"),
    "datalab-to/chandra-ocr-2": (5.296, "specialist", "Chandra-OCR-2"),
    # Added 2026-10-25, measured the same way: 630,800,504 in the header (stored F32), which
    # includes the one MTP head; the card states 630,800,496 trainable.
    "nvidia/Nemotron-3.5-Parse": (0.631, "specialist", "Nemotron-3.5-Parse"),
    # A CPU pipeline of small ONNX models, like kraken's row. 0.00125B is the repo's one
    # safetensors file (1,250,566 parameters, the main Latin recogniser); the vendor puts the
    # whole default set (detector, orientation, script classifier, four recognisers, layout,
    # reading order) at 7.3M, which ships as ONNX with no parameter header to sum. Type
    # "classical" for the same reason as kraken: line recognisers behind a layout pipeline,
    # not a generative page model.
    "datalab-to/indra-ocr": (0.00125, "classical", "Indra OCR"),
    # Added 2026-10-26, measured the same way. OvisOCR3: 852,985,920 (BF16), the same count
    # as OvisOCR2. OXR-1.0: 1,534,378,216 (BF16) for the recognition VLM; the card says 1.3B.
    # The D-FINE layout model ships as a 78.8 MB layout_analysis/last.pth with no safetensors
    # header and is not counted, as kraken's bundled segmenter is not.
    "ATH-MaaS/OvisOCR3": (0.853, "specialist", "OvisOCR3"),
    "SoMarkAI/OXR-1.0": (1.534, "specialist", "OXR-1.0"),
    # Added 2026-10-27, measured the same way: 3,343,978,240 (BF16) at 9cf077c, 7.9M more than
    # Unlimited-OCR's 3,336,106,240. The card calls it a 3B MoE with ~0.5B active per token;
    # the board counts total parameters, as for every other row.
    "baidu/Unlimited-OCR-2": (3.344, "specialist", "Unlimited-OCR-2"),
    # Added 2026-10-28, measured the same way: 1,300,434,160 (BF16) at a59a4ac. The PP-DocLayoutV3
    # layout model (Paddle inference format, no safetensors header) and the DSpark draft model
    # (speeds decoding, does not change the output) are not counted, as for OXR-1.0's D-FINE.
    "openbmb/MiniCPM-OCR-1.0": (1.300, "specialist", "MiniCPM-OCR-1.0"),
    # Added 2026-10-30, measured the same way: 689,356,864 (BF16) at 00c843e. One VLM does layout
    # and OCR; the package's separate text-line detector is not used on the full-page path.
    "datalab-to/surya-ocr-2.5": (0.689, "specialist", "Surya OCR 2.5"),
    # No router-served entries. Six models scored via the Inference Providers router were
    # held out on 2026-08-03 — provider, quantization and serving configuration were never
    # recorded, so their scores are not attributable to the named model. Rationale and the
    # held-out scorecards: data/sample/excluded-inference-providers/README.md. A model
    # returns here only once it has been re-run under a pinned serve.
}


# Entries whose board identifier is NOT a resolvable Hub repo. Two of the models here are
# pipelines rather than single checkpoints, which is why they cannot be named by one id:
# PP-OCRv6 is a detection model plus a recognition model, and Tesseract is a CPU binary with
# per-language trained data and no Hub presence at all. The key stays as-is because it is the
# scorecard's `model` value and the board's join key; `repo` is what may be linked, and is
# None here precisely so nothing links to an id that 404s.
PIPELINES = {
    "PaddlePaddle/PP-OCRv6_medium": {
        "det": "PaddlePaddle/PP-OCRv6_medium_det",
        "rec": "PaddlePaddle/PP-OCRv6_medium_rec",
    },
    "tesseract-5": {"engine": "tesseract 5 — CPU binary, no Hub repo"},
    # Published on Zenodo, not the Hub, so the recogniser is named by DOI rather than repo id —
    # and the segmenter has no publication of its own at all, because it ships inside the kraken
    # package and is versioned by the kraken commit the run pinned.
    "kraken/PP-OCRv6-medium": {
        "seg": "kraken blla — bundled with kraken, pinned by the kraken commit",
        "rec": "doi:10.5281/zenodo.21788410 — PP-OCRv6 medium",
    },
}


# Board keys that are not themselves a Hub repo id but belong to one.
REPOS = {"tiiuae/Falcon-OCR@v1.5": "tiiuae/Falcon-OCR"}


def _round(value, digits=4):
    return None if value is None else round(value, digits)


def _row(model_id, card, *, with_strata):
    params, mtype, display = META[model_id]
    org = model_id.split("/")[0] if "/" in model_id else "—"
    row = {
        "name": display,
        "org": org,
        "model_id": model_id,
        "repo": None if model_id in PIPELINES else REPOS.get(model_id, model_id),
        "pipeline": PIPELINES.get(model_id),
        "type": mtype,
        "params": params,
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
        if model_id not in META:
            raise SystemExit(
                f"Model {model_id!r} has no META entry — add params/type/display first."
            )
        scored.append(_row(model_id, card, with_strata=with_strata))
    for model_id in board.get("ineligible_order", []):
        card = board["scorecards"][model_id]
        if model_id not in META:
            raise SystemExit(
                f"Model {model_id!r} has no META entry — add params/type/display first."
            )
        _, _, display = META[model_id]
        excluded.append(
            {
                "name": display,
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
