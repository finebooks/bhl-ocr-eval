"""Truncation is a third state: excluded from aggregates, but not disqualifying.

These pin a policy decision, not an implementation detail. Under the previous rule
(`errors == 0`) every neural model on the 2026-08 board would have been ineligible —
all eleven truncate, 0.32% to 6.47% — leaving only the classical engines rankable.
"""
import report as RPT


def _rows(n_clean=8, n_err=0, model="m"):
    """Minimal scorecard rows: only the fields model_scorecard actually reads."""
    def row(err):
        return {
            "error": err, "volume": "v1", "sample_stratum": "content",
            "cer_body_read_s": 0 if err else 100, "cer_body_read_d": 0,
            "cer_body_read_i": 0, "cer_body_read_h": 0,
            "cer_body_dip_s": 0 if err else 100, "cer_body_dip_d": 0,
            "cer_body_dip_i": 0, "cer_body_dip_h": 0,
            "recall_matched": 0 if err else 10, "recall_reference": 0 if err else 10,
            "over_extraction_extra": 0, "over_extraction_output": 0 if err else 10,
            "furniture_global_token_recall_matched": 0,
            "furniture_global_token_recall_reference": 0,
            "model": model,
        }
    return [row(False) for _ in range(n_clean)] + [row(True) for _ in range(n_err)]


def test_a_model_that_only_truncates_stays_eligible():
    card = RPT.model_scorecard(_rows(n_clean=97, n_err=3), ci_n=5,
                               expected_n=100, missing_n=0, truncated_n=3)
    assert card["truncated"] == 3
    assert card["producer_errors"] == 0
    assert card["eligible"] is True, "a repetition loop is model behaviour, not a broken run"


def test_a_producer_error_still_disqualifies():
    card = RPT.model_scorecard(_rows(n_clean=97, n_err=3), ci_n=5,
                               expected_n=100, missing_n=0, truncated_n=2)
    assert card["producer_errors"] == 1
    assert card["eligible"] is False, "a transport failure is still a broken run"


def test_truncated_pages_are_excluded_from_the_aggregates():
    # Same clean pages, different truncation counts -> identical CER. The metric must not
    # move, or a runaway page would be scored as a transcription.
    a = RPT.model_scorecard(_rows(n_clean=50, n_err=0), ci_n=5, expected_n=50, missing_n=0)
    b = RPT.model_scorecard(_rows(n_clean=50, n_err=10), ci_n=5, expected_n=60,
                            missing_n=0, truncated_n=10)
    assert a["cer_reading_micro"] == b["cer_reading_micro"]
    assert a["n"] == b["n"] == 50


def test_truncation_rate_is_reported_over_submitted_rows():
    card = RPT.model_scorecard(_rows(n_clean=90, n_err=10), ci_n=5,
                               expected_n=100, missing_n=0, truncated_n=10)
    assert card["truncation_rate"] == 0.1
    assert card["submitted"] == 100


def test_omitting_the_count_preserves_the_old_strict_behaviour():
    card = RPT.model_scorecard(_rows(n_clean=97, n_err=3), ci_n=5,
                               expected_n=100, missing_n=0)
    assert card["truncated"] == 0
    assert card["producer_errors"] == 3
    assert card["eligible"] is False


def test_truncated_count_cannot_exceed_error_rows():
    # Defensive: a miscounted upstream tally must not manufacture eligibility.
    card = RPT.model_scorecard(_rows(n_clean=99, n_err=1), ci_n=5,
                               expected_n=100, missing_n=0, truncated_n=99)
    assert card["truncated"] == 1
    assert card["producer_errors"] == 0


def test_missing_pages_still_disqualify_regardless_of_truncation():
    card = RPT.model_scorecard(_rows(n_clean=90, n_err=5), ci_n=5,
                               expected_n=100, missing_n=5, truncated_n=5)
    assert card["producer_errors"] == 0
    assert card["eligible"] is False, "an unsubmitted page is not the same as a looped one"


def test_all_pages_cer_counts_a_truncated_page_as_no_output():
    # Clean pages: 90 hits + 10 substitutions each -> CER 0.10. An error row is scored
    # against empty OCR, so its whole 100-character reference is a deletion.
    def row(err):
        base = _rows(n_clean=0 if err else 1, n_err=1 if err else 0)[0]
        if err:
            base.update(cer_body_read_d=100)
        else:
            base.update(cer_body_read_s=10, cer_body_read_h=90)
        return base
    rows = [row(False) for _ in range(8)] + [row(True) for _ in range(2)]
    card = RPT.model_scorecard(rows, ci_n=5, expected_n=10, missing_n=0, truncated_n=2)
    assert card["cer_reading_micro"] == 0.1            # the 8 finished pages only
    assert card["cer_reading_all_pages_micro"] == 0.28  # (80 + 200) / 1000


def test_all_pages_cer_equals_reading_cer_without_truncations():
    card = RPT.model_scorecard(_rows(n_clean=20), ci_n=5, expected_n=20, missing_n=0)
    assert card["cer_reading_all_pages_micro"] == card["cer_reading_micro"]


def test_truncated_on_clean_row_never_masks_a_producer_error():
    rows = _rows(n_clean=2, n_err=1)
    rows[0]["truncated"] = True  # invalid: clean row falsely marked truncated
    rows[2]["truncated"] = False  # real producer error
    card = RPT.model_scorecard(rows, ci_n=5, expected_n=3, missing_n=0)
    assert card["truncated"] == 0
    assert card["producer_errors"] == 1
    assert card["eligible"] is False


def test_bootstrap_ci_is_invariant_to_row_order():
    # Three distinct volumes so reversing row order changes cluster order and would shift CIs
    # if bootstrap_ci did not sort cluster keys before resampling.
    rows = []
    for pid, vol, subs in [(1, "vol_a", 2), (2, "vol_b", 12), (3, "vol_c", 35)]:
        r = _rows(n_clean=1)[0]
        r.update(page_id=pid, volume=vol, cer_body_read_s=subs, cer_body_read_h=100 - subs)
        rows.append(r)
    a = RPT.model_scorecard(rows, ci_n=200, expected_n=3, missing_n=0)
    b = RPT.model_scorecard(list(reversed(rows)), ci_n=200, expected_n=3, missing_n=0)
    assert a["cer_ci"] == b["cer_ci"]
    assert a["cer_all_pages_ci"] == b["cer_all_pages_ci"]


def test_stratify_skips_nan_group_keys():
    rows = _rows(n_clean=2)
    rows[0]["language"] = "en"
    rows[1]["language"] = float("nan")
    assert RPT.stratify_micro(rows, "cer_body_read", "language") == {"en": 1.0}
    rows[0]["recall"] = 0.9
    rows[1]["recall"] = 0.5
    assert RPT.stratify_mean(rows, "recall", "language") == {"en": 0.9}


def test_validate_payload_rejects_bad_truncated_flag():
    import pytest
    import gt_score as GS
    import scorer as S

    row = S.score_page("hello", "hello", body_text="hello", furniture_text="", page_id=1)
    row.update(model="m", volume="v", error=False, truncated=True, sample_stratum="content",
               sample_stratum_threshold=80, scorecard_schema_version=GS.SCORECARD_SCHEMA_VERSION)
    with pytest.raises(ValueError, match="truncated=True when error=False"):
        RPT._validate_payload(row, row_index=0)
    row["truncated"] = "yes"
    with pytest.raises(ValueError, match="must be boolean"):
        RPT._validate_payload(row, row_index=0)
