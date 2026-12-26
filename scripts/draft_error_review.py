"""Prepare private, provisional context labels and a listening queue for review."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

import jiwer
import rapidfuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thesis_asr.metrics.draft_labels import draft_label

MODELS = ("small", "medium", "wav2vec2")
DEFAULT_SEED = 20261227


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "results/local/batch4")
    parser.add_argument("--analysis-root", type=Path, default=ROOT / "results/local/error_analysis/sources/analysis")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/runs/E1-v02-batch4-analysis-20261225/manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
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
            "label_rules_sha256": file_hash(ROOT / "src/thesis_asr/metrics/draft_labels.py"),
            "python": sys.version.split()[0], "jiwer": version("jiwer"), "rapidfuzz": rapidfuzz.__version__}
    output.mkdir(parents=True)
    for model in MODELS:
        write_csv(output / f"{model}_context_draft.csv", [row for row in all_events if row["model"] == model])
    write_csv(output / "sample_50_for_review.csv", sample)
    write_csv(output / "listening_priority.csv", queue)
    write_csv(output / "draft_label_counts.csv", counts_rows)
    (output / "manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"events_per_model": info["events_per_model"], "sample": info["sample"],
                      "listening_queue": info["listening_queue"]}, ensure_ascii=False))
    print(f"Private outputs: {output}")


if __name__ == "__main__":
    main()
