import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "export_r1_predictions", Path(__file__).resolve().parents[1] / "scripts" / "export_r1_predictions.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample():
    prediction = {"id": "id1", "reference": "Đau đầu!", "prediction": "Đau đầu", "wer_normalized": 0.0}
    metadata = {"utterance_id": "id1", "text": "Đau đầu!", "speaker_name": "s1", "accent": "North",
                "rec_condition": "Tel", "icd10_code": "R51", "duration": 5.0}
    return prediction, metadata


def test_join_and_normalize():
    prediction, metadata = sample()
    result = module.combine([prediction], [metadata])[0]
    assert result["speaker"] == "s1"
    assert result["reference_normalized"] == "đau đầu"
    assert result["prediction_normalized"] == "đau đầu"
    assert result["normalization_version"] == "v0.1"


def test_reject_mismatched_or_duplicate_rows():
    prediction, metadata = sample()
    with pytest.raises(ValueError, match="does not match"):
        module.combine([prediction], [{**metadata, "text": "Khác"}])
    with pytest.raises(ValueError, match="Duplicate"):
        module.combine([prediction, prediction], [metadata])
    with pytest.raises(ValueError, match="missing"):
        module.combine([prediction], [])
