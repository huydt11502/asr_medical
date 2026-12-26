"""Prepare and revise provisional E1 error-review files without model inference."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import sys

import jiwer
import rapidfuzz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from thesis_asr.metrics.review_rules import draft_label, revised_label

MODELS = ("small", "medium", "wav2vec2")
DEFAULT_SEED = 20261227
IDENTITY_FIELDS = ("model", "id", "reference_index_0based", "prediction_index_0based")
IMMUTABLE_FIELDS = IDENTITY_FIELDS + ("reference_unit", "predicted_unit", "draft_category", "draft_reason",
                                     "reference_normalized", "prediction_normalized")



def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract_occurrences(model, rows, expected_pairs):
    """Recover each aligned occurrence of the previously selected 30 pairs."""
    found, events = Counter(), []
    seen_ids = set()
    for row in rows:
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate ID for {model}")
        seen_ids.add(row["id"])
        result = jiwer.process_words(row["reference_normalized"], row["prediction_normalized"])
        source, target = result.references[0], result.hypotheses[0]
        for chunk in result.alignments[0]:
            if chunk.type != "substitute":
                continue
            length = chunk.ref_end_idx - chunk.ref_start_idx
            if length != chunk.hyp_end_idx - chunk.hyp_start_idx:
                raise ValueError("Unexpected substitution alignment")
            for offset in range(length):
                ref_idx = chunk.ref_start_idx + offset
                hyp_idx = chunk.hyp_start_idx + offset
                pair = (source[ref_idx], target[hyp_idx])
                if pair not in expected_pairs:
                    continue
                found[pair] += 1
                label, reason = draft_label(source, ref_idx, target[hyp_idx])
                events.append({"model": model, "id": row["id"], "reference_index_0based": ref_idx,
                               "prediction_index_0based": hyp_idx, "reference_unit": pair[0],
                               "predicted_unit": pair[1], "draft_category": label, "draft_reason": reason,
                               "reference_normalized": row["reference_normalized"],
                               "prediction_normalized": row["prediction_normalized"],
                               "reviewer_category": "", "reviewer_notes": ""})
    if found != expected_pairs:
        raise ValueError(f"Top-30 occurrence counts do not match for {model}")
    return events


def listening_queue(data, candidate_rows):
    """Prioritize workload, not a probability or confirmation of hallucination."""
    grouped = defaultdict(dict)
    for model in MODELS:
        for row in candidate_rows[model]:
            grouped[row["id"]][model] = row
    lookup = {model: {row["id"]: row for row in data[model]} for model in MODELS}
    queue = []
    for utterance_id, flags in grouped.items():
        repeat = [m for m in MODELS if m in flags and flags[m]["adjacent_repeated_trigram"] == "True"]
        long = [m for m in MODELS if m in flags and flags[m]["length_at_least_twice"] == "True"]
        if utterance_id == "utt_id_test_000865":
            rank, priority = 5, "đã nghe: nhãn gốc thiếu; xác minh chi tiết nếu cần"
        elif repeat and long:
            rank, priority = 1, "có dấu hiệu lặp và dài"
        elif len(repeat) >= 2:
            rank, priority = 2, "nhiều mô hình có dấu hiệu lặp"
        elif repeat:
            rank, priority = 3, "một mô hình có dấu hiệu lặp"
        else:
            rank, priority = 4, "dài bất thường, chưa có dấu hiệu lặp theo quy tắc"
        entry = {"priority_rank": rank, "priority_reason": priority, "id": utterance_id,
                 "repeat_models": ", ".join(repeat), "length_models": ", ".join(long),
                 "duration_seconds": lookup["small"][utterance_id]["duration_seconds"],
                 "reference": lookup["small"][utterance_id]["reference"],
                 **{f"prediction_{m}": lookup[m][utterance_id]["prediction"] for m in MODELS},
                 "review_small": "", "review_medium": "", "review_wav2vec2": "", "review_notes": ""}
        queue.append(entry)
    return sorted(queue, key=lambda row: (row["priority_rank"], row["id"]))


digest = file_hash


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


def prepare_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "results/local/batch4")
    parser.add_argument("--analysis-root", type=Path, default=ROOT / "results/local/error_analysis/sources/analysis")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/runs/E1-v02-batch4-analysis-20261225/metadata/analysis.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    private_root = (ROOT / "results/local").resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(private_root):
        parser.error("output must be outside the repo or under results/local")
    if output.exists():
        parser.error("output directory must not already exist")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["batch_size"] != 4 or manifest["normalization"] != "v0.2 and raw":
        raise ValueError("Unexpected analysis manifest")
    data, candidates, all_events, top_hashes = {}, {}, [], {}
    for model in MODELS:
        path = args.input_root / model / "predictions.jsonl"
        if file_hash(path) != manifest["source_sha256"][model]:
            raise ValueError(f"Prediction hash does not match analysis manifest for {model}")
        data[model] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(data[model]) != 3437:
            raise ValueError(f"Unexpected row count for {model}")
        top_path = args.analysis_root / f"{model}_top30_substitutions.csv"
        top = read_csv(top_path)
        expected = Counter({(row["reference_unit"], row["predicted_unit"]): int(row["count"]) for row in top})
        if len(top) != 30 or len(expected) != 30:
            raise ValueError(f"Top-30 file must contain 30 distinct pairs for {model}")
        top_hashes[model] = file_hash(top_path)
        all_events.extend(extract_occurrences(model, data[model], expected))
        candidates[model] = read_csv(args.analysis_root / f"{model}_screening_candidates.csv")
    all_events.sort(key=lambda row: (MODELS.index(row["model"]), row["id"],
                                     row["reference_index_0based"], row["prediction_index_0based"]))
    identifiers = {(r["model"], r["id"], r["reference_index_0based"], r["prediction_index_0based"]) for r in all_events}
    if len(identifiers) != len(all_events):
        raise ValueError("Repeated event IDs")
    sample = random.Random(args.seed).sample(all_events, 50)
    sample = [{"sample_number": number, **row} for number, row in enumerate(sample, start=1)]
    queue = listening_queue(data, candidates)
    counts = Counter((r["model"], r["draft_category"]) for r in all_events)
    counts_rows = [{"model": model, "draft_category": category, "occurrences": count}
                   for (model, category), count in sorted(counts.items())]
    info = {"status": "unverified provisional labels; human review required",
            "scope": "individual substitution events belonging to each model's 30 most frequent normalized pairs",
            "normalization": "v0.2; no changes to evaluation", "models": list(MODELS),
            "events": len(all_events), "events_per_model": {m: sum(r["model"] == m for r in all_events) for m in MODELS},
            "sample": {"size": 50, "seed": args.seed, "method": "uniform random sample without replacement across all events",
                       "per_model": {m: sum(r["model"] == m for r in sample) for m in MODELS}},
            "listening_queue": {"unique_ids": len(queue), "warning": "triage order only, not confirmed hallucination"},
            "input_sha256": {m: file_hash(args.input_root / m / "predictions.jsonl") for m in MODELS},
            "top30_sha256": top_hashes, "analysis_manifest_sha256": file_hash(args.manifest),
            "script_sha256": file_hash(Path(__file__)),
            "label_rules_sha256": file_hash(ROOT / "src/thesis_asr/metrics/review_rules.py"),
            "python": sys.version.split()[0], "jiwer": version("jiwer"), "rapidfuzz": rapidfuzz.__version__}
    output.mkdir(parents=True)
    for model in MODELS:
        write_csv(output / f"{model}_context_draft.csv", [row for row in all_events if row["model"] == model])
    write_csv(output / "sample_50_for_review.csv", sample)
    write_csv(output / "listening_priority.csv", queue)
    write_csv(output / "draft_label_counts.csv", counts_rows)
    (output / "metadata").mkdir()
    (output / "metadata" / "manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"events_per_model": info["events_per_model"], "sample": info["sample"],
                      "listening_queue": info["listening_queue"]}, ensure_ascii=False))
    print(f"Private outputs: {output}")


def apply_qc_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-dir", type=Path, default=ROOT / "results/local/error_analysis/sources/draft_v1")
    parser.add_argument("--qc-file", type=Path, default=ROOT / "results/local/error_analysis/sources/qc50_claude.csv")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/local/batch4")
    parser.add_argument("--edit-counts", type=Path, default=ROOT / "results/runs/E1-v02-batch4-analysis-20261225/tables/edit_counts.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-seed", type=int, default=20261228)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to((ROOT / "results/local").resolve()):
        parser.error("output must be outside the repo or under results/local")
    if output.exists():
        parser.error("output directory already exists")

    manifest_path = args.draft_dir / "metadata" / "manifest.json"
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
                  "rules_sha256": digest(ROOT / "src/thesis_asr/metrics/review_rules.py"),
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
    (output / "metadata").mkdir()
    (output / "metadata" / "manifest.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"events": provenance["input_events"], "sample_qc": len(sample_out),
                      "unk_counts": unk_counts}, ensure_ascii=False))
    print(f"Private review outputs: {output}")


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "prepare":
        prepare_main(argv[1:])
    elif argv and argv[0] == "apply-qc":
        apply_qc_main(argv[1:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("step", choices=("prepare", "apply-qc"))
        parser.parse_args(argv)


if __name__ == "__main__":
    main()
