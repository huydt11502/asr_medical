"""Create a separate provisional review from the original drafts and AI QC."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thesis_asr.metrics.review_labels_v2 import revised_label

MODELS = ("small", "medium", "wav2vec2")
IDENTITY_FIELDS = ("model", "id", "reference_index_0based", "prediction_index_0based")
IMMUTABLE_FIELDS = IDENTITY_FIELDS + ("reference_unit", "predicted_unit", "draft_category", "draft_reason",
                                     "reference_normalized", "prediction_normalized")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def event_key(row):
    return tuple(row[field] for field in IDENTITY_FIELDS)


def validate_qc(sample, qc):
    """QC labels are another AI's unverified annotations, not human ground truth."""
    if len(sample) != 50 or len(qc) != 50:
        raise ValueError("Original sample and QC must each have 50 rows")
    if len({event_key(row) for row in sample}) != 50:
        raise ValueError("Sample event keys are not unique")
    for number, (original, checked) in enumerate(zip(sample, qc), start=1):
        if original["sample_number"] != checked["sample_number"] or any(
                original[field] != checked[field] for field in IMMUTABLE_FIELDS):
            raise ValueError(f"QC does not match original sample at position {number}")
        if not checked["reviewer_category"].strip():
            raise ValueError(f"Missing AI QC category at position {number}")


def count_unk(rows):
    marker = re.compile(r"<unk>", re.IGNORECASE)
    plain = re.compile(r"(?<![\w<])unk(?![\w>])", re.IGNORECASE)
    normalized = re.compile(r"(?<!\w)unk(?!\w)", re.IGNORECASE)
    return {"utterances": len(rows),
            "prediction_raw_marker_rows": sum(bool(marker.search(r["prediction"])) for r in rows),
            "prediction_raw_marker_occurrences": sum(len(marker.findall(r["prediction"])) for r in rows),
            "prediction_raw_plain_unk_rows": sum(bool(plain.search(r["prediction"])) for r in rows),
            "prediction_normalized_unk_rows": sum(bool(normalized.search(r["prediction_normalized"])) for r in rows),
            "prediction_normalized_unk_occurrences": sum(len(normalized.findall(r["prediction_normalized"])) for r in rows),
            "reference_normalized_unk_rows": sum(bool(normalized.search(r["reference_normalized"])) for r in rows)}


def summarize_ai_qc(qc):
    """Summarize another AI's QC; agreement is not human-validated accuracy."""
    assigned = [row for row in qc if row["draft_category"] != "chưa chắc"]
    return {"total": len(qc), "previously_assigned": len(assigned),
            "assigned_agreed": sum(row["draft_category"] == row["reviewer_category"] for row in assigned),
            "assigned_changed": sum(row["draft_category"] != row["reviewer_category"] for row in assigned),
            "previously_uncertain": len(qc) - len(assigned),
            "ai_category_counts": dict(sorted(Counter(row["reviewer_category"] for row in qc).items())),
            "reviewer": "second AI; not human verified"}


def holdout_sample(events, excluded_keys, seed, size=50):
    """Draw from events not used in the prior AI-reviewed sample."""
    pool = [row for row in events if event_key(row) not in excluded_keys]
    if len(pool) < size:
        raise ValueError("Not enough unseen events for holdout")
    return random.Random(seed).sample(pool, size)


def public_qc_labels(rows):
    """Keep QC status visible without exporting IDs, words or transcripts."""
    fields = ("sample_number", "model", "draft_category", "other_ai_qc_category",
              "revised_draft_category", "human_review_status")
    return [{field: row[field] for field in fields} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-dir", type=Path, default=ROOT / "results/local/error_analysis/sources/draft_v1")
    parser.add_argument("--qc-file", type=Path, default=ROOT / "results/local/error_analysis/sources/qc50_claude.csv")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/local/batch4")
    parser.add_argument("--edit-counts", type=Path, default=ROOT / "results/runs/E1-v02-batch4-analysis-20261225/edit_counts.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-seed", type=int, default=20261228)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to((ROOT / "results/local").resolve()):
        parser.error("output must be outside the repo or under results/local")
    if output.exists():
        parser.error("output directory already exists")

    manifest_path = args.draft_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample = read_csv(args.draft_dir / "sample_50_for_review.csv")
    qc = read_csv(args.qc_file)
    validate_qc(sample, qc)
    qc_by_key = {event_key(row): row for row in qc}
    edits = read_csv(args.edit_counts)
    totals = {row["model"]: int(row["substitutions"]) for row in edits
              if row["normalization"] == "v0.2" and row["unit"] == "word"}
    if set(totals) != set(MODELS):
        raise ValueError("Missing model substitution totals")

    revised_by_model, counts, unk_counts, sample_out = {}, [], [], []
    for model in MODELS:
        pred_path = args.predictions / model / "predictions.jsonl"
        if digest(pred_path) != manifest["input_sha256"][model]:
            raise ValueError(f"Prediction hash mismatch for {model}")
        preds = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_id = {row["id"]: row for row in preds}
        if len(preds) != 3437 or len(by_id) != len(preds):
            raise ValueError(f"Unexpected prediction rows for {model}")
        unk_counts.append({"model": model, **count_unk(preds)})
        draft = read_csv(args.draft_dir / f"{model}_context_draft.csv")
        if len(draft) != manifest["events_per_model"][model]:
            raise ValueError(f"Unexpected event count for {model}")
        revised = []
        for row in draft:
            prediction = by_id[row["id"]]
            if (row["reference_normalized"] != prediction["reference_normalized"] or
                    row["prediction_normalized"] != prediction["prediction_normalized"]):
                raise ValueError(f"Event context mismatch for {model}")
            label, reason, marker = revised_label(row, prediction["prediction"])
            other = qc_by_key.get(event_key(row))
            revised.append({**row, "revised_draft_category": label, "revised_draft_reason": reason,
                            "unk_indicator": marker,
                            "other_ai_qc_category": other["reviewer_category"] if other else "",
                            "other_ai_qc_notes": other["reviewer_notes"] if other else "",
                            "human_review_status": "chưa kiểm tay"})
        revised_by_model[model] = revised
        grouped = Counter(row["revised_draft_category"] for row in revised)
        for category, count in sorted(grouped.items()):
            counts.append({"model": model, "draft_category": category, "occurrences_top30": count,
                           "top30_total": len(revised), "all_substitutions": totals[model],
                           "top30_share_of_substitutions": len(revised) / totals[model],
                           "status": "nhãn nháp chưa được kiểm tay"})

    lookup = {event_key(row): row for model in MODELS for row in revised_by_model[model]}
    for original in sample:
        event = lookup[event_key(original)]
        sample_out.append({"sample_number": original["sample_number"], **event})
    if len(sample_out) != 50:
        raise ValueError("Failed to reconcile sample")
    candidates = [row for model in MODELS for row in revised_by_model[model]]
    holdout = holdout_sample(candidates, set(qc_by_key), args.holdout_seed)
    holdout = [{"holdout_number": number, **row} for number, row in enumerate(holdout, start=1)]
    provenance = {"status": "provisional AI-supported relabeling; no human validation",
                  "scope": "individual v0.2 substitution events from 30 most frequent pairs per model",
                  "warning": "The original sample informed the revisions and cannot independently validate these rules.",
                  "ai_qc_summary": summarize_ai_qc(qc),
                  "labels_use_audio": False, "normalization_changed": False, "baseline_metrics_changed": False,
                  "qc_file_sha256": digest(args.qc_file), "draft_manifest_sha256": digest(manifest_path),
                  "script_sha256": digest(Path(__file__)),
                  "rules_sha256": digest(ROOT / "src/thesis_asr/metrics/review_labels_v2.py"),
                  "sample_count": len(sample_out), "holdout_count": len(holdout),
                  "holdout_seed": args.holdout_seed,
                  "holdout_method": "uniform sample without replacement excluding the first AI QC sample",
                  "input_events": {m: len(revised_by_model[m]) for m in MODELS},
                  "python": sys.version.split()[0]}
    output.mkdir(parents=True)
    for model in MODELS:
        write_csv(output / f"{model}_context_draft_v2.csv", revised_by_model[model])
    write_csv(output / "top30_category_counts_draft.csv", counts)
    write_csv(output / "qc50_comparison_not_human_verified.csv", sample_out)
    write_csv(output / "qc50_labels_only.csv", public_qc_labels(sample_out))
    write_csv(output / "sample50_new_holdout_for_human.csv", holdout)
    write_csv(output / "unk_counts_batch4.csv", unk_counts)
    (output / "manifest.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"events": provenance["input_events"], "sample_qc": len(sample_out),
                      "unk_counts": unk_counts}, ensure_ascii=False))
    print(f"Private review outputs: {output}")


if __name__ == "__main__":
    main()
