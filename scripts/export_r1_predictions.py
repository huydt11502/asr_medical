"""Add metadata to saved R1 predictions without running the model again."""
import argparse
import json
import sys
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thesis_asr.text.normalize import NORMALIZE_VERSION, normalize

REVISION = "3cec171fa8653db0549783a47268f8680014df84"
FIELDS = ["utterance_id", "text", "speaker_name", "accent", "rec_condition", "icd10_code", "duration"]


def combine(predictions, metadata):
    """Join by ID and verify the reference transcript before export."""
    if NORMALIZE_VERSION != "v0.1":
        raise ValueError("R1 requires normalization version v0.1")
    index = {}
    for row in metadata:
        key = row["utterance_id"]
        if key in index:
            raise ValueError(f"Duplicate dataset ID: {key}")
        index[key] = row
    seen, output = set(), []
    for pred in predictions:
        key = pred["id"]
        if key in seen or key not in index:
            raise ValueError(f"Duplicate or missing prediction ID: {key}")
        seen.add(key)
        row = index[key]
        if pred["reference"] != row["text"]:
            raise ValueError(f"Reference does not match dataset: {key}")
        output.append({
            "id": key, "speaker": row["speaker_name"], "accent": row["accent"],
            "recording_condition": row["rec_condition"], "icd10": row["icd10_code"],
            "duration_seconds": row["duration"], "reference": pred["reference"],
            "prediction": pred["prediction"], "reference_normalized": normalize(pred["reference"]),
            "prediction_normalized": normalize(pred["prediction"]),
            "wer_normalized": pred["wer_normalized"], "normalization_version": NORMALIZE_VERSION,
        })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="R1 predictions.json")
    parser.add_argument("--cache", type=Path, required=True, help="VietMed dataset cache")
    parser.add_argument("--output", type=Path, required=True, help="new JSONL outside the repository")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(ROOT):
        parser.error("Output containing transcripts must be outside the repository")
    predictions = json.loads(args.input.read_text(encoding="utf-8"))
    dataset = load_dataset("leduckhai/VietMed", revision=REVISION, split="test", cache_dir=str(args.cache))
    # Read only the metadata columns; do not decode audio.
    rows = combine(predictions, dataset.select_columns(FIELDS))
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Exported {len(rows)} rows; normalization: {NORMALIZE_VERSION}")


if __name__ == "__main__":
    main()
