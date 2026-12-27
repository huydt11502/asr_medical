"""Count ViMD clips above 30 seconds using audio headers, not transcripts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq
import soundfile as sf


def audit_shard(path):
    counts = Counter()
    maximum = 0.0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1, columns=["audio"]):
        for audio in batch.column(0).to_pylist():
            counts["rows"] += 1
            try:
                source = io.BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
                info = sf.info(source)
                duration = info.frames / info.samplerate
                if duration <= 0:
                    raise ValueError("Invalid duration")
                counts["over_30_seconds"] += duration > 30.0
                maximum = max(maximum, duration)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, ZeroDivisionError):
                counts["missing_duration"] += 1
    return dict(counts), maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    splits = {s: [] for s in ("train", "valid", "test")}
    for path in (args.snapshot / "data").glob("*.parquet"):
        m = re.fullmatch(r"(train|valid|test)-(\d+)-of-(\d+)\.parquet", path.name)
        if m:
            splits[m[1]].append((int(m[2]), int(m[3]), path))
    for split, files in splits.items():
        if not files or {i for i, _, _ in files} != set(range(files[0][1])) or any(n != files[0][1] for _, n, _ in files):
            raise ValueError("Missing or inconsistent shards: " + split)
    result = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split, files in splits.items():
            jobs = [pool.submit(audit_shard, str(path)) for _, _, path in sorted(files)]
            total, maximum = Counter(), 0.0
            for i, job in enumerate(as_completed(jobs), 1):
                counts, max_duration = job.result()
                total.update(counts)
                maximum = max(maximum, max_duration)
                if i % 10 == 0 or i == len(jobs):
                    print(f"{split}: {i}/{len(jobs)} shards", file=sys.stderr, flush=True)
            result[split] = {"rows": total["rows"], "over_30_seconds": total["over_30_seconds"],
                             "missing_duration": total["missing_duration"], "max_seconds": maximum}
    result["total"] = {"rows": sum(result[s]["rows"] for s in splits),
                       "over_30_seconds": sum(result[s]["over_30_seconds"] for s in splits),
                       "missing_duration": sum(result[s]["missing_duration"] for s in splits),
                       "max_seconds": max(result[s]["max_seconds"] for s in splits)}
    result["method"] = "audio header frames/sample rate; strictly greater than 30 seconds"
    result["revision"] = "3a5b30157034e7eadd5c75fae1a820c6f9383398"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
