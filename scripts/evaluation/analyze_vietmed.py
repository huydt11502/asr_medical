"""Analyze saved batch-4 VietMed predictions without rerunning the models."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

import jiwer
import numpy as np
import rapidfuzz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from thesis_asr.metrics.analysis import (bootstrap_rates, counts, has_adjacent_repeated_ngram,
                                        percentile_interval, rate, substitution_pairs)
from thesis_asr.text.normalize_v02 import normalize_v02

MODELS = ("small", "medium", "wav2vec2")
MODEL_NAMES = {"small": "vinai/PhoWhisper-small", "medium": "vinai/PhoWhisper-medium",
               "wav2vec2": "nguyenvulebinh/wav2vec2-base-vi-vlsp2020"}
DATA_REVISION = "3cec171fa8653db0549783a47268f8680014df84"
VARIANTS = (("raw", "word"), ("v0.2", "word"), ("raw", "character"), ("v0.2", "character"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_predictions(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = set()
    for row in rows:
        for field in ("id", "speaker", "reference", "prediction", "reference_normalized", "prediction_normalized"):
            if not isinstance(row.get(field), str) or (field in ("id", "speaker") and not row[field].strip()):
                raise ValueError(f"Missing or invalid {field} in {path}")
        if row["id"] in ids:
            raise ValueError(f"Duplicate utterance ID in {path}")
        ids.add(row["id"])
        if row.get("normalization_version") != "v0.2":
            raise ValueError(f"Unexpected normalization version in {path}")
        if (normalize_v02(row["reference"]) != row["reference_normalized"] or
                normalize_v02(row["prediction"]) != row["prediction_normalized"]):
            raise ValueError(f"Saved normalized text does not match v0.2 in {path}")
    return rows


def validate_config(path, model, ctc_batch_size=4):
    """Check every part of an interrupted run before describing it as batch 4."""
    config = json.loads(path.read_text(encoding="utf-8"))
    parts = config.get("part_configs", [config])
    if not parts:
        raise ValueError(f"No run configurations in {path}")
    required = {"model": MODEL_NAMES[model], "dataset_revision": DATA_REVISION,
                "split": "test", "batch_size": ctc_batch_size if model == 'wav2vec2' else 4,
                "normalization_version": "v0.2"}
    for part in parts:
        if any(part.get(key) != value for key, value in required.items()):
            raise ValueError(f"Unexpected model, data, split, batch or normalization in {path}")


def private_path_allowed(path):
    """Detailed text must be outside the repository or in a Git-ignored path."""
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        return True
    relative = str(path.relative_to(ROOT)).replace("\\", "/") + "/"
    return subprocess.run(["git", "check-ignore", "-q", relative], cwd=ROOT).returncode == 0


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "results/local/batch4")
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--ctc-batch-size", type=int, choices=[1, 4], default=4,
                        help="Expected effective CTC batch size (4 for historical runs, 1 for corrected runs)")
    args = parser.parse_args()
    if args.iterations < 1000:
        parser.error("at least 1,000 bootstrap iterations are required")
    if args.summary_dir.resolve() == args.private_dir.resolve():
        parser.error("summary and private output directories must differ")
    if not private_path_allowed(args.private_dir):
        parser.error("private output must be outside the repo or Git-ignored")
    if args.summary_dir.exists() or args.private_dir.exists():
        parser.error("output directories must not already exist")

    paths = {m: args.input_root / m / "predictions.jsonl" for m in MODELS}
    config_paths = {m: args.input_root / m / "config.json" for m in MODELS}
    for model in MODELS:
        validate_config(config_paths[model], model, args.ctc_batch_size)
    data = {m: read_predictions(paths[m]) for m in MODELS}
    signature = [(r["id"], r["speaker"], r["reference"]) for r in data[MODELS[0]]]
    if len(signature) != 3437 or any([(r["id"], r["speaker"], r["reference"]) for r in data[m]] != signature
                                    for m in MODELS[1:]):
        raise ValueError("Predictions must contain the same 3,437 ordered IDs, speakers and references")
    speakers = sorted({r["speaker"] for r in data[MODELS[0]]})
    indices = np.random.default_rng(args.seed).integers(0, len(speakers), size=(args.iterations, len(speakers)))
    summary, edit_summary, samples, details, reviews = [], [], {}, {}, {}

    for model in MODELS:
        pair_counts, candidates, review_rows = Counter(), [], []
        for variant, unit in VARIANTS:
            per_speaker = defaultdict(lambda: Counter())
            totals = Counter()
            for row in data[model]:
                ref = row["reference"] if variant == "raw" else row["reference_normalized"]
                hyp = row["prediction"] if variant == "raw" else row["prediction_normalized"]
                edit = counts(ref, hyp, unit)
                totals.update(edit)
                per_speaker[row["speaker"]].update(edit)
                if variant == "v0.2" and unit == "word":
                    pair_counts.update(substitution_pairs(ref, hyp))
                    ref_words, hyp_words = len(ref.split()), len(hyp.split())
                    long_output = ref_words > 0 and hyp_words >= 2 * ref_words
                    repeated = has_adjacent_repeated_ngram(hyp)
                    record = {"id": row["id"], "speaker": row["speaker"], "reference": ref,
                              "prediction": hyp, "reference_words": ref_words, "prediction_words": hyp_words,
                              "substitutions": edit["substitutions"], "deletions": edit["deletions"],
                              "insertions": edit["insertions"], "length_at_least_twice": long_output,
                              "adjacent_repeated_trigram": repeated, "manual_category": "", "manual_notes": ""}
                    review_rows.append(record)
                    if long_output or repeated:
                        candidates.append(record)
            point = rate(totals)
            per_cluster = [[per_speaker[s]["substitutions"] + per_speaker[s]["deletions"] + per_speaker[s]["insertions"],
                            per_speaker[s]["reference_units"]] for s in speakers]
            distribution = bootstrap_rates(per_cluster, indices)
            samples[(model, variant, unit)] = distribution
            low, high = percentile_interval(distribution)
            summary.append({"model": model, "normalization": variant, "unit": unit,
                            "point_estimate": point, "ci95_lower": low, "ci95_upper": high,
                            "speaker_ids": len(speakers), "utterances": len(signature),
                            "reference_units": totals["reference_units"]})
            edit_summary.append({"model": model, "normalization": variant, "unit": unit,
                                 **{k: totals[k] for k in ("hits", "substitutions", "deletions", "insertions", "reference_units")}})
        top = [{"reference_unit": a, "predicted_unit": b, "count": n}
               for (a, b), n in sorted(pair_counts.items(), key=lambda x: (-x[1], x[0]))[:30]]
        details[model] = {"top_substitutions": top, "candidates": candidates}
        reviews[model] = sorted(review_rows, key=lambda x: (-(x["substitutions"] + x["deletions"] + x["insertions"]), x["id"]))[:30]
        print(f"Analyzed {model}: {len(data[model])} rows", flush=True)

    paired = []
    for variant, unit in VARIANTS:
        a = next(x["point_estimate"] for x in summary if x["model"] == "small" and x["normalization"] == variant and x["unit"] == unit)
        b = next(x["point_estimate"] for x in summary if x["model"] == "medium" and x["normalization"] == variant and x["unit"] == unit)
        low, high = percentile_interval(samples[("medium", variant, unit)] - samples[("small", variant, unit)])
        paired.append({"comparison": "medium_minus_small", "normalization": variant, "unit": unit,
                       "point_difference": b - a, "ci95_lower": low, "ci95_upper": high})
    flags = [{"model": m, "length_at_least_twice": sum(r["length_at_least_twice"] for r in details[m]["candidates"]),
              "adjacent_repeated_trigram": sum(r["adjacent_repeated_trigram"] for r in details[m]["candidates"]),
              "either_flag": len(details[m]["candidates"])} for m in MODELS]
    manifest = {"dataset_revision": DATA_REVISION, "split": "test",
                "batch_size": 4, "ctc_batch_size": args.ctc_batch_size, "normalization": "v0.2 and raw", "utterances": len(signature),
                "speaker_id_count": len(speakers), "bootstrap_unit": "speaker ID, sampled with replacement",
                "bootstrap_iterations": args.iterations, "bootstrap_seed": args.seed,
                "confidence_interval": "95% percentile", "character_space_policy": "spaces included as in jiwer.cer",
                "flag_rules": ["prediction has at least twice as many whitespace-separated units as reference",
                               "prediction contains an immediately repeated trigram"],
                "flag_warning": "Screening only; not confirmed hallucination or labeling errors",
                "source_sha256": {m: digest(paths[m]) for m in MODELS},
                "config_sha256": {m: digest(config_paths[m]) for m in MODELS},
                "script_sha256": digest(Path(__file__)), "analysis_module_sha256": digest(ROOT / "src/thesis_asr/metrics/analysis.py"),
                "python": sys.version.split()[0], "jiwer": version("jiwer"),
                "rapidfuzz": rapidfuzz.__version__, "numpy": np.__version__}

    args.summary_dir.mkdir(parents=True)
    tables_dir = args.summary_dir / "tables"
    metadata_dir = args.summary_dir / "metadata"
    tables_dir.mkdir()
    metadata_dir.mkdir()
    args.private_dir.mkdir(parents=True)
    write_csv(tables_dir / "confidence_intervals.csv", summary)
    write_csv(tables_dir / "paired_small_medium.csv", paired)
    write_csv(tables_dir / "edit_counts.csv", edit_summary)
    write_csv(tables_dir / "screening_counts.csv", flags)
    (metadata_dir / "analysis.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for model in MODELS:
        write_csv(args.private_dir / f"{model}_top30_substitutions.csv", details[model]["top_substitutions"])
        if details[model]["candidates"]:
            write_csv(args.private_dir / f"{model}_screening_candidates.csv", details[model]["candidates"])
        write_csv(args.private_dir / f"{model}_manual_review_30.csv", reviews[model])
    print(f"Summary: {args.summary_dir}\nPrivate review files: {args.private_dir}")


if __name__ == "__main__":
    main()
