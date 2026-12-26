import pytest

from scripts.revise_error_review import (count_unk, event_key, holdout_sample, public_qc_labels,
                                         summarize_ai_qc, validate_qc)
from thesis_asr.metrics.review_labels_v2 import revised_label


def event(reference, prediction, ref_index, pred_index, old="chưa chắc"):
    return {"reference_normalized": reference, "prediction_normalized": prediction,
            "reference_index_0based": str(ref_index), "prediction_index_0based": str(pred_index),
            "reference_unit": reference.split()[ref_index], "predicted_unit": prediction.split()[pred_index],
            "draft_category": old, "draft_reason": "original rule"}


def test_split_vitamin_and_canxi_use_prediction_context():
    assert revised_label(event("vitamin d", "vi ta min đê", 0, 2), "vi ta min đê")[0] == "khác cách viết"
    assert revised_label(event("canxi", "can xi", 0, 1), "can xi")[0] == "khác cách viết"
    assert revised_label(event("canxi", "cơn xi", 0, 1), "cơn xi")[0] == "thuật ngữ"
    assert revised_label(event("vitamin", "ta min", 0, 1), "ta min")[0] == "chưa chắc"


def test_implant_ambiguous_and_unknown_marker_not_claimed_as_ordinary_error():
    assert revised_label(event("implant", "im lan", 0, 1, "thuật ngữ"), "im lan")[0] == "chưa chắc"
    label, _, marker = revised_label(event("cái", "unk", 0, 0, "từ thường"), "<unk>")
    assert label == "chưa chắc" and "<unk>" in marker


def test_unk_counts_distinguish_literal_and_special_spelling():
    rows = [{"prediction": "unk a", "prediction_normalized": "unk a", "reference_normalized": "a"},
            {"prediction": "a <unk>", "prediction_normalized": "a unk", "reference_normalized": "a"}]
    result = count_unk(rows)
    assert result["prediction_raw_marker_rows"] == 1
    assert result["prediction_raw_plain_unk_rows"] == 1
    assert result["prediction_normalized_unk_rows"] == 2
    assert result["reference_normalized_unk_rows"] == 0


def test_qc_input_must_match_same_50_events():
    sample = []
    for n in range(50):
        sample.append({"sample_number": str(n + 1), "model": "small", "id": str(n),
                       "reference_index_0based": "0", "prediction_index_0based": "0",
                       "reference_unit": "a", "predicted_unit": "b", "draft_category": "chưa chắc",
                       "draft_reason": "reason", "reference_normalized": "a", "prediction_normalized": "b"})
    qc = [{**row, "reviewer_category": "từ thường", "reviewer_notes": ""} for row in sample]
    validate_qc(sample, qc)
    qc[0]["predicted_unit"] = "c"
    with pytest.raises(ValueError):
        validate_qc(sample, qc)


def test_holdout_excludes_original_events_and_is_reproducible():
    rows = [{"model": "small", "id": str(n), "reference_index_0based": "0",
             "prediction_index_0based": "0"} for n in range(60)]
    excluded = {event_key(row) for row in rows[:10]}
    first = holdout_sample(rows, excluded, 42)
    assert first == holdout_sample(rows, excluded, 42)
    assert len(first) == 50
    assert all(event_key(row) not in excluded for row in first)


def test_ai_qc_summary_preserves_abstentions_separately():
    rows = [{"draft_category": "từ thường", "reviewer_category": "từ thường"},
            {"draft_category": "thuật ngữ", "reviewer_category": "khác cách viết"},
            {"draft_category": "chưa chắc", "reviewer_category": "thuật ngữ"}]
    result = summarize_ai_qc(rows)
    assert result["previously_assigned"] == 2
    assert result["assigned_agreed"] == 1
    assert result["assigned_changed"] == 1
    assert result["previously_uncertain"] == 1


def test_qc_labels_exclude_ids_and_text():
    row = {"sample_number": "1", "model": "small", "draft_category": "chưa chắc",
           "other_ai_qc_category": "từ thường", "revised_draft_category": "chưa chắc",
           "human_review_status": "chưa kiểm tay", "id": "private-id",
           "reference_normalized": "private reference", "prediction_normalized": "private prediction"}
    result = public_qc_labels([row])[0]
    assert "id" not in result and "reference_normalized" not in result and "prediction_normalized" not in result
    assert result["sample_number"] == "1" and result["other_ai_qc_category"] == "từ thường"
