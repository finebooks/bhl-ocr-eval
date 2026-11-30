"""Integration-light guards for leaderboard completeness policy wiring."""
import pandas as pd
import pytest

import leaderboard as LB


@pytest.mark.parametrize(("argv", "expected"), [(["score.parquet"], True),
                                                  (["--allow-incomplete", "score.parquet"], False)])
def test_leaderboard_wires_allow_incomplete_to_report(monkeypatch, argv, expected):
    seen = {}

    class StopAfterReport(Exception):
        pass

    monkeypatch.setattr(LB.glob, "glob", lambda _pattern: ["score.parquet"])
    monkeypatch.setattr(LB.pd, "read_parquet", lambda _path: pd.DataFrame(
        {"model": ["m"], "page_id": [1]}))

    def report(_rows, *, require_complete, include_policy_diagnostics):
        seen["require_complete"] = require_complete
        seen["include_policy_diagnostics"] = include_policy_diagnostics
        raise StopAfterReport

    monkeypatch.setattr(LB.RPT, "report", report)
    with pytest.raises(StopAfterReport):
        LB.main(argv)
    assert seen == {"require_complete": expected, "include_policy_diagnostics": False}


def test_leaderboard_wires_policy_diagnostics(monkeypatch):
    seen = {}

    class StopAfterReport(Exception):
        pass

    monkeypatch.setattr(LB.glob, "glob", lambda _pattern: ["score.parquet"])
    monkeypatch.setattr(LB.pd, "read_parquet", lambda _path: pd.DataFrame(
        {"model": ["m"], "page_id": [1]}))

    def report(_rows, **kwargs):
        seen.update(kwargs)
        raise StopAfterReport

    monkeypatch.setattr(LB.RPT, "report", report)
    with pytest.raises(StopAfterReport):
        LB.main(["--policy-diagnostics", "score.parquet"])
    assert seen["include_policy_diagnostics"] is True


def test_bake_leaderboard_excludes_ineligible_models_from_ranked_data(tmp_path):
    import json
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
    import bake_leaderboard as BL

    board = {
        "schema_version": "2.2",
        "order": ["tesseract-5"],
        "ineligible_order": ["zai-org/GLM-OCR"],
        "scorecards": {
            "tesseract-5": {
                "n": 10, "submitted": 10, "errors": 0, "producer_errors": 0, "truncated": 0,
                "truncation_rate": 0.0, "eligible": True, "cer_reading_micro": 0.05,
                "cer_reading_all_pages_micro": 0.05, "cer_all_pages_ci": [0.04, 0.06],
                "cer_diplomatic_micro": 0.06, "cer_ci": [0.04, 0.06], "recall_micro": 0.95,
                "over_extraction_micro": 0.02, "furniture_global_token_recall_micro": 0.5,
            },
            "zai-org/GLM-OCR": {
                "n": 9, "submitted": 10, "errors": 1, "producer_errors": 1, "truncated": 0,
                "truncation_rate": 0.0, "eligible": False, "cer_reading_micro": 0.03,
                "cer_reading_all_pages_micro": 0.04, "cer_all_pages_ci": [0.02, 0.05],
                "cer_diplomatic_micro": 0.04, "cer_ci": [0.02, 0.05], "recall_micro": 0.97,
                "over_extraction_micro": 0.01, "furniture_global_token_recall_micro": 0.3,
            },
        },
    }
    path = tmp_path / "board.json"
    path.write_text(json.dumps(board))
    _, scored, excluded = BL.load_board(path, with_strata=False)
    assert [r["model_id"] for r in scored] == ["tesseract-5"]
    assert len(excluded) == 1
    assert excluded[0]["model_id"] == "zai-org/GLM-OCR"
    assert excluded[0]["err"] == 1 and excluded[0]["submitted"] == 10


def test_emit_run_provenance_extracts_all_driver_prompt_forms():
    import hashlib
    import pathlib
    import sys

    root = pathlib.Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    import emit_run_provenance as ERP

    chandra = ERP._driver_prompt(root / "drivers" / "chandra-ocr2-port.py", None)
    assert chandra and hashlib.sha256(chandra.encode()).hexdigest()[:16] == "025935f3e1de1acd"
    assert ERP._driver_prompt(root / "drivers" / "ovis-ocr2-port.py", None)
    assert ERP._driver_prompt(root / "drivers" / "ovis-ocr3-port.py", None)
    nemo_serving = ERP.literal_from_module(root / "drivers" / "nemotron-parse-35-port.py", "SERVING")
    assert ERP._driver_prompt(root / "drivers" / "nemotron-parse-35-port.py", nemo_serving)


def test_rescore_cached_validates_local_gt_identity_and_rejects_duplicate_keys():
    import pathlib
    import sys

    root = pathlib.Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    import gt_score as GS
    import rescore_cached as RC

    class FakeDS:
        def __init__(self, fp, rows):
            self._fingerprint = fp
            self._rows = rows
            self.column_names = list(rows[0].keys())

        def __getitem__(self, key):
            return [r[key] for r in self._rows]

        def __iter__(self):
            return iter(self._rows)

    rows = [{"PageID": 1, "text": "hello world"}]
    ds_orig = FakeDS("fp-orig", rows)
    bench = GS.benchmark_provenance("/tmp/local-gt", None, ds_orig)

    loaded = RC._load_gt(bench, "PageID", lambda *_a, **_kw: ds_orig)
    assert loaded["1"]["text"] == "hello world"

    ds_changed = FakeDS("fp-mutated", rows)
    with pytest.raises(SystemExit, match="no longer matches stored benchmark provenance"):
        RC._load_gt(bench, "PageID", lambda *_a, **_kw: ds_changed)

    dup_ocr = pd.DataFrame({"PageID": [1, 1], "ocr": ["a", "b"]})
    with pytest.raises(SystemExit, match="duplicate key"):
        RC._text_by_key(dup_ocr, "PageID", "ocr", "m", "dup.parquet")


def test_olmocr2_parse_front_matter_handles_blank_and_yaml_dates():
    import importlib.util
    import json
    import pathlib

    pytest.importorskip("yaml")
    root = pathlib.Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("olmocr2_port", root / "drivers" / "olmocr2-port.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert json.loads(mod.parse_front_matter("---\ndate: 2026-11-30\n---")) == {"date": "2026-11-30"}
    assert json.loads(mod.parse_front_matter("---\nis_table: false\n---")) == {"is_table": False}
    assert mod.parse_front_matter("---\n: [broken\n---") == "{}"
