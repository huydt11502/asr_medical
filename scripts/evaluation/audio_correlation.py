"""Exploratory audio candidate search after the strict VietMed-NER comparison."""

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]


def decode(audio):
    if not audio or not audio.get("bytes"):
        return None
    try:
        return sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    except (RuntimeError, ValueError, OSError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vietmed-test", type=Path, required=True)
    parser.add_argument("--ner", type=Path, required=True)
    parser.add_argument("--audio-matches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Output already exists")
    if output.is_relative_to(ROOT) and not output.is_relative_to((ROOT / "results/local").resolve()):
        parser.error("Candidates contain IDs: use results/local or outside the repository")
    with args.audio_matches.open(encoding="utf-8-sig", newline="") as f:
        matched = {r["vietmed_id"] for r in csv.DictReader(f) if r["ner_split"] == "test"}
    with pa.memory_map(str(args.vietmed_test), "r") as source:
        rows = ipc.open_stream(source).read_all().select(["utterance_id", "audio"]).to_pylist()
    groups = defaultdict(list)
    unavailable = 0
    for row in rows:
        if row["utterance_id"] in matched:
            continue
        decoded = decode(row["audio"])
        if decoded is None:
            unavailable += 1
            continue
        signal, rate = decoded
        if not len(signal):
            unavailable += 1
            continue
        positions = np.linspace(0, len(signal) - 1, 256, dtype=int)
        groups[(rate, signal.shape)].append((row["utterance_id"], signal, signal[positions, 0]))
    found = defaultdict(list)
    offset = 0
    for batch in pq.ParquetFile(args.ner).iter_batches(batch_size=64, columns=["audio"]):
        for audio in batch.column(0).to_pylist():
            index = offset
            offset += 1
            decoded = decode(audio)
            if decoded is None:
                continue
            signal, rate = decoded
            possible = groups.get((rate, signal.shape), [])
            if not possible:
                continue
            anchor = signal[np.linspace(0, len(signal) - 1, 256, dtype=int), 0]
            if np.std(anchor) < 1e-6:
                continue
            for vid, reference, ref_anchor in possible:
                if np.std(ref_anchor) < 1e-6:
                    continue
                correlation = float(np.corrcoef(ref_anchor, anchor)[0, 1])
                if correlation < 0.995:
                    continue
                correlation = float(np.corrcoef(reference[:, 0], signal[:, 0])[0, 1])
                if correlation >= 0.9999:
                    found[vid].append({"ner_index": index, "correlation": correlation})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"unmatched_l_rows_scanned": sum(map(len, groups.values())),
                      "unavailable_l_audio": unavailable, "candidate_l_rows": len(found),
                      "candidate_pairs": sum(map(len, found.values()))}))


if __name__ == "__main__":
    main()
