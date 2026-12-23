"""Verify and merge consecutive VietMed prediction parts without inference."""
import argparse
import json
from pathlib import Path

import jiwer
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
CHECK_FIELDS = ("model", "model_revision", "dataset_revision", "split", "normalization_version",
                "script_sha256", "normalize_sha256", "normalize_v01_base_sha256", "decoding",
                "dtype", "batch_size", "sample_rate", "whisper_chunk_seconds", "ctc_chunk_seconds", "chunk_overlap_seconds")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", type=Path, nargs="+", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.resolve().is_relative_to(ROOT):
        p.error("output with transcripts must be outside the repository")
    configs = [json.loads((x / "config.json").read_text(encoding="utf-8")) for x in args.parts]
    if any(any(c.get(k) != configs[0].get(k) for k in CHECK_FIELDS) for c in configs[1:]):
        raise ValueError("incompatible model, revision, code, normalization or decoding")
    rows = []
    for directory, config in zip(args.parts, configs):
        if config["offset"] != len(rows):
            raise ValueError("parts are not contiguous or do not start at zero")
        part = [json.loads(line) for line in (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        if not part or len(part) > config["count"]:
            raise ValueError("invalid part length")
        rows.extend(part)
    config = configs[0]
    dataset = load_dataset("leduckhai/VietMed", revision=config["dataset_revision"], split=config["split"],
                           cache_dir=args.cache).select_columns(["utterance_id", "text"])
    if len(rows) != len(dataset) or len({r["id"] for r in rows}) != len(dataset):
        raise ValueError("predictions do not contain exactly one row per dataset example")
    if any(r["id"] != d["utterance_id"] or r["reference"] != d["text"] for r, d in zip(rows, dataset)):
        raise ValueError("prediction IDs or references do not match the dataset in order")
    refs = [r["reference"] for r in rows]
    hyps = [r["prediction"] for r in rows]
    nr = [r["reference_normalized"] for r in rows]
    nh = [r["prediction_normalized"] for r in rows]
    metrics = {"rows": len(rows), "wer_raw": jiwer.wer(refs, hyps), "cer_raw": jiwer.cer(refs, hyps),
               "wer_v02": jiwer.wer(nr, nh), "cer_v02": jiwer.cer(nr, nh),
               "rtf_inference": None, "rtf_note": "unavailable: first run stopped before timing was saved"}
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "predictions.jsonl").open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output / "config.json").write_text(json.dumps({"parts": [str(x) for x in args.parts],
                                                       "part_configs": configs}, indent=2), encoding="utf-8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
