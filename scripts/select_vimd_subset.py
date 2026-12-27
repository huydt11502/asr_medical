"""Select a balanced ViMD test manifest using only non-transcript metadata."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

REGIONS = ("North", "Central", "South")
REVISION = "3a5b30157034e7eadd5c75fae1a820c6f9383398"


def rank(seed, purpose, *items):
    payload = json.dumps([str(seed), purpose, *map(str, items)], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def choose(test_rows, excluded_speakers, seed):
    grouped = {region: defaultdict(list) for region in REGIONS}
    seen = set()
    excluded = Counter()
    for row in test_rows:
        region, speaker, filename = row["region"], row["speakerID"], row["filename"]
        if region not in grouped or not speaker or not filename:
            raise ValueError("Missing or unexpected test region, speaker ID or filename")
        if filename in seen:
            raise ValueError("Test filenames are not unique")
        seen.add(filename)
        if speaker in excluded_speakers:
            excluded[region] += 1
            continue
        grouped[region][speaker].append(filename)
    cross_regions = defaultdict(set)
    for region, speakers in grouped.items():
        for speaker in speakers:
            cross_regions[speaker].add(region)
    if any(len(regions) != 1 for regions in cross_regions.values()):
        raise ValueError("A speaker ID has multiple regions; resolve before sampling")
    n = min(len(speakers) for speakers in grouped.values())
    if not n:
        raise ValueError("At least one region has no eligible speakers")
    selected = []
    for region in REGIONS:
        ordered = sorted(grouped[region], key=lambda speaker: (rank(seed, "speaker", region, speaker), speaker))
        for speaker in ordered[:n]:
            name = min(grouped[region][speaker], key=lambda f: (rank(seed, "clip", region, speaker, f), f))
            selected.append({"region": region, "id": name, "_speaker": speaker})
    if len({row["_speaker"] for row in selected}) != len(selected):
        raise ValueError("Duplicate selected speaker")
    return sorted(selected, key=lambda r: (REGIONS.index(r["region"]), r["id"])), {
        "eligible_speaker_ids_per_region": {r: len(grouped[r]) for r in REGIONS},
        "excluded_test_utterances_by_region": {r: excluded[r] for r in REGIONS},
        "per_region": n, "total": n * len(REGIONS)}


def files(snapshot):
    result = defaultdict(list)
    for path in (snapshot / "data").glob("*.parquet"):
        m = re.fullmatch(r"(train|valid|test)-(\d+)-of-(\d+)\.parquet", path.name)
        if m:
            result[m[1]].append((int(m[2]), int(m[3]), path))
    for split in ("train", "valid", "test"):
        parts = result[split]
        if not parts or {i for i, _, _ in parts} != set(range(parts[0][1])) or any(n != parts[0][1] for _, n, _ in parts):
            raise ValueError("Missing shards: " + split)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("Output directory already exists")
    parts = files(args.snapshot)
    seen_train_valid = set()
    for split in ("train", "valid"):
        for _, _, path in sorted(parts[split]):
            for batch in pq.ParquetFile(path).iter_batches(columns=["speakerID"]):
                seen_train_valid.update(x for x in batch.column(0).to_pylist() if x)
    test_rows = []
    for _, _, path in sorted(parts["test"]):
        for batch in pq.ParquetFile(path).iter_batches(columns=["filename", "region", "speakerID"]):
            test_rows.extend(batch.to_pylist())
    selected, stats = choose(test_rows, seen_train_valid, args.seed)
    args.output.mkdir(parents=True)
    with (args.output / "vimd_test_balanced_ids.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["region", "id"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    manifest = {"dataset": "nguyendv02/ViMD_Dataset", "revision": REVISION, "split": "test",
                "seed": args.seed, "id_field": "filename", "candidate_test_rows": len(test_rows),
                "rule": "Exclude test speaker IDs seen in train or valid. Select the maximum equal number of unique speakers per region, one clip per speaker. Rank speakers and clips by SHA-256 of seed/purpose/region/speaker/clip as implemented in script.",
                "balance": "Equal utterance counts and distinct speaker counts; not guaranteed equal duration or province distribution.",
                "selection_uses": ["split", "filename", "region", "speakerID"], "stats": stats}
    (args.output / "vimd_test_balanced_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
