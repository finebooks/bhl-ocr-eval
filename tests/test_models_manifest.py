"""Structural and cross-script invariants for models.toml."""
import json
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_PATH = ROOT / "models.toml"
ALLOWED_TYPES = {"VLM", "specialist", "classical"}
ALLOWED_KEYS = {
    "display", "type", "params", "slug", "driver", "driver_source",
    "in_process", "token_cap", "repo", "pipeline",
}
DRIVER_SOURCE_KEYS = {"repo", "commit", "path"}
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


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
        assert not ("driver" in entry and "driver_source" in entry), (
            f"{model_id}: set local driver or external driver_source, not both"
        )
        if "driver" in entry:
            assert (ROOT / "drivers" / entry["driver"]).is_file(), f"{model_id}: missing drivers/{entry['driver']}"
        if "driver_source" in entry:
            src = entry["driver_source"]
            assert isinstance(src, dict) and set(src) == DRIVER_SOURCE_KEYS, (
                f"{model_id}: driver_source must have keys {sorted(DRIVER_SOURCE_KEYS)}"
            )
            assert isinstance(src["repo"], str) and "/" in src["repo"] and src["repo"].strip() == src["repo"], model_id
            assert isinstance(src["commit"], str) and COMMIT_SHA_RE.fullmatch(src["commit"]), (
                f"{model_id}: driver_source.commit must be a 40-char hex SHA"
            )
            rel = pathlib.PurePosixPath(src["path"])
            assert isinstance(src["path"], str) and src["path"] and not rel.is_absolute() and ".." not in rel.parts, (
                f"{model_id}: invalid driver_source.path {src['path']!r}"
            )
        if "slug" in entry:
            slug = entry["slug"]
            assert isinstance(slug, str) and slug and slug not in slugs, f"duplicate/empty slug {slug!r}"
            slugs.add(slug)


def test_board_models_have_registered_postproc():
    import normalize_outputs as NO

    for model_id, entry in _models().items():
        # Every model with a driver (local or external) goes through normalize_outputs.py except tesseract-5.
        if ("driver" in entry or "driver_source" in entry) and model_id != "tesseract-5":
            assert model_id in NO.REGISTRY, f"{model_id} has a driver in models.toml but no normalize_outputs REGISTRY entry"


def test_committed_provenance_matches_manifest():
    models = _models()
    by_slug = {entry["slug"]: (model_id, entry) for model_id, entry in models.items() if "slug" in entry}
    for path in sorted((ROOT / "data" / "full-2026-08" / "provenance").glob("*.json")):
        prov = json.loads(path.read_text(encoding="utf-8"))
        assert path.stem in by_slug, f"provenance/{path.name} slug missing from models.toml"
        _, entry = by_slug[path.stem]
        if "driver_source" in entry:
            src = entry["driver_source"]
            assert prov["script"] == f"{src['repo']}/{src['path']}", path.name
            assert prov["script_commit"] == src["commit"], path.name
        else:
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
    assert "liteparse-ocria-nano-port.py" in ERP._in_process_drivers()
    assert "indra-ocr-13-port.py" in ERP._in_process_drivers()
    assert "pleias-ocr-port.py" in ERP._in_process_drivers()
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


def test_emit_provenance_supports_external_driver_source(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import emit_run_provenance as ERP

    sha = "a" * 40
    monkeypatch.setattr(ERP, "job_record", lambda jid: {"id": jid})
    monkeypatch.setattr(
        ERP,
        "_models_by_slug",
        lambda: {
            "ext-model": {
                "display": "Ext Model",
                "type": "specialist",
                "slug": "ext-model",
                "driver_source": {
                    "repo": "davanstrien/uv-scripts",
                    "commit": sha,
                    "path": "ocr/ext-saturate.py",
                },
            }
        },
    )
    local_script = tmp_path / "ext-saturate.py"
    local_script.write_text('SERVING = {"model": "org/ext", "temperature": 0.0}\nPROMPT = "<doclang>"\n')
    plan = {
        "run_id": "test-ext",
        "driver_revision": "ignored-for-external",
        "benchmark": {"repo": "ds", "revision": "rev", "page_set_fingerprint": "fp"},
        "scoring": {"norm_version": "n", "scorer_version": "s"},
    }
    rec = ERP.build("ext-model", "org/ext", ["j1"], "mrev", plan, {}, driver_file=local_script)
    assert rec["script"] == "davanstrien/uv-scripts/ocr/ext-saturate.py"
    assert rec["script_commit"] == sha
    assert rec["producer"] == "davanstrien/uv-scripts ocr/ext-saturate.py via saturate on HF Jobs"
    assert rec["prompt"] == "<doclang>"
    assert rec["settings"] == {"model": "org/ext", "temperature": 0.0}

    # External driver_source with in_process=True must emit "in-process (no saturate pump)" and
    # omit SERVING even when no local drivers/ file exists.
    monkeypatch.setattr(
        ERP,
        "_models_by_slug",
        lambda: {
            "ext-inproc": {
                "display": "Ext InProc",
                "type": "specialist",
                "slug": "ext-inproc",
                "in_process": True,
                "driver_source": {
                    "repo": "davanstrien/uv-scripts",
                    "commit": sha,
                    "path": "ocr/ext-inproc.py",
                },
            }
        },
    )
    inproc = ERP.build("ext-inproc", "org/inproc", ["j2"], "mrev2", plan, {})
    assert inproc["script"] == "davanstrien/uv-scripts/ocr/ext-inproc.py"
    assert inproc["script_commit"] == sha
    assert inproc["producer"] == "davanstrien/uv-scripts ocr/ext-inproc.py in-process (no saturate pump) on HF Jobs"
    assert inproc["settings"] is None and inproc["prompt"] is None

    # main() must accept a plan job with slug + model and no local "driver" key.
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps({
        **plan,
        "jobs": [{"slug": "ext-inproc", "model": "org/inproc"}],
    }))
    job_map = tmp_path / "job-map.tsv"
    job_map.write_text("ext-inproc\tj2\tmrev2\n")
    out_dir = tmp_path / "prov"
    monkeypatch.setattr(sys, "argv", [
        "emit_run_provenance.py", "--plan", str(plan_file), "--job-map", str(job_map), "--out", str(out_dir),
    ])
    ERP.main()
    written = json.loads((out_dir / "ext-inproc.json").read_text())
    assert written["producer"] == "davanstrien/uv-scripts ocr/ext-inproc.py in-process (no saturate pump) on HF Jobs"
    assert written["script"] == "davanstrien/uv-scripts/ocr/ext-inproc.py"
