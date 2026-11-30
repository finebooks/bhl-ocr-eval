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
