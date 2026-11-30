"""Structural and cross-script invariants for models.toml."""
import json
import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_PATH = ROOT / "models.toml"
ALLOWED_TYPES = {"VLM", "specialist", "classical"}
ALLOWED_KEYS = {"display", "type", "params", "slug", "driver", "in_process", "token_cap", "repo", "pipeline"}


def _models() -> dict[str, dict]:
    return tomllib.loads(MODELS_PATH.read_text(encoding="utf-8"))


def test_models_manifest_schema_and_files():
    models = _models()
    assert models, "models.toml must not be empty"
    slugs = set()
    for model_id, entry in models.items():
        unknown = set(entry) - ALLOWED_KEYS
        assert not unknown, f"{model_id} has unknown manifest keys: {sorted(unknown)}"
        assert isinstance(entry.get("display"), str) and entry["display"].strip(), model_id
        assert entry.get("type") in ALLOWED_TYPES, f"{model_id}: bad type {entry.get('type')!r}"
        if "params" in entry:
            assert isinstance(entry["params"], (int, float)) and not isinstance(entry["params"], bool)
            assert entry["params"] > 0, model_id
        if "token_cap" in entry:
            assert isinstance(entry["token_cap"], int) and not isinstance(entry["token_cap"], bool)
            assert entry["token_cap"] > 0, model_id
        assert not ("repo" in entry and "pipeline" in entry), f"{model_id}: set repo or pipeline, not both"
        if "pipeline" in entry:
            assert isinstance(entry["pipeline"], dict) and entry["pipeline"], model_id
        if "in_process" in entry:
            assert isinstance(entry["in_process"], bool), model_id
        if "driver" in entry:
            assert (ROOT / "drivers" / entry["driver"]).is_file(), f"{model_id}: missing drivers/{entry['driver']}"
        if "slug" in entry:
            slug = entry["slug"]
            assert isinstance(slug, str) and slug and slug not in slugs, f"duplicate/empty slug {slug!r}"
            slugs.add(slug)


def test_board_models_have_registered_postproc():
    import normalize_outputs as NO

    for model_id, entry in _models().items():
        # Every model with a driver goes through normalize_outputs.py except tesseract-5 (plain text).
        if "driver" in entry and model_id != "tesseract-5":
            assert model_id in NO.REGISTRY, f"{model_id} has a driver in models.toml but no normalize_outputs REGISTRY entry"


def test_committed_provenance_matches_manifest():
    models = _models()
    by_slug = {entry["slug"]: (model_id, entry) for model_id, entry in models.items() if "slug" in entry}
    for path in sorted((ROOT / "data" / "full-2026-08" / "provenance").glob("*.json")):
        prov = json.loads(path.read_text(encoding="utf-8"))
        assert path.stem in by_slug, f"provenance/{path.name} slug missing from models.toml"
        _, entry = by_slug[path.stem]
        assert prov["script"] == f"drivers/{entry['driver']}", path.name
        assert ("in-process" in prov["producer"]) == entry.get("in_process", False), (
            f"{path.name}: producer {prov['producer']!r} disagrees with in_process={entry.get('in_process', False)}"
        )


def test_bake_leaderboard_and_emit_provenance_read_manifest(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import bake_leaderboard as BL
    import emit_run_provenance as ERP

    assert set(BL.MODELS) == set(_models())
    by_slug = ERP._models_by_slug()
    assert by_slug["tesseract"]["driver"] == "tesseract-port.py"
    assert "tesseract-port.py" in ERP._in_process_drivers()
    assert "surya-ocr25-port.py" in ERP._in_process_drivers()
    assert "chandra-ocr2-port.py" not in ERP._in_process_drivers()

    # Overriding driver_name must decide `in-process` vs `via saturate` from the driver, not the slug.
    monkeypatch.setattr(ERP, "job_record", lambda jid: {"id": jid})
    plan = {
        "run_id": "test",
        "driver_revision": "abc123",
        "benchmark": {"repo": "ds", "revision": "rev", "page_set_fingerprint": "fp"},
        "scoring": {"norm_version": "n", "scorer_version": "s"},
    }
    in_proc = ERP.build("custom-diag", "m", ["j1"], "r1", plan, {}, driver_name="surya-ocr25-port.py")
    assert "in-process" in in_proc["producer"]
    sat = ERP.build("surya-ocr25", "m", ["j1"], "r1", plan, {}, driver_name="chandra-ocr2-port.py")
    assert "via saturate" in sat["producer"]
