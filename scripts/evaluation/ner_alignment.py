"""Audit VietMed-NER against VietMed-test without exporting source audio to Git."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from rapidfuzz import fuzz, process
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from thesis_asr.text.normalize_v02 import normalize_v02

NER_REVISION = "e3d0393c733858402a7c04228f45d351d2ce6d8f"
SPLITS = ("train", "validation", "test")
NER_FILES = {s: f"data/{s}-00000-of-00001.parquet" for s in SPLITS}
AUDIO_TOLERANCE = 0.0001
SILENCE_RMS = 0.0001
ANCHOR_COUNT = 64
FUZZY_THRESHOLD = 90.0
DURATION_TOLERANCE = 1.0


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def eligible_audio(audio):
    """Decode one embedded audio clip; don't treat silence as identity evidence."""
    if not audio or not audio.get("bytes"):
        return None, "missing_audio"
    try:
        signal, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    except (RuntimeError, ValueError, OSError):
        return None, "decode_error"
    if len(signal) == 0 or not np.all(np.isfinite(signal)):
        return None, "empty_or_nonfinite"
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))
    if rms < SILENCE_RMS:
        return None, "silent_or_near_silent"
    return (signal, rate), None


def audio_key(signal, rate):
    return (rate, signal.shape[0], signal.shape[1])


def audio_anchors(signal):
    """Fixed samples are only a fast filter; the whole waveform is compared later."""
    positions = np.linspace(0, len(signal) - 1, num=ANCHOR_COUNT, dtype=np.int64)
    return signal[positions].reshape(-1)


def whole_audio_matches(first, second, tolerance=AUDIO_TOLERANCE):
    """Require equal dimensions and a small difference at every decoded sample."""
    if first.shape != second.shape:
        return False, None
    difference = float(np.max(np.abs(first - second)))
    return difference <= tolerance, difference


def text_summary(l_rows, ner_rows, transform):
    """Count text matches in each NER split; duplicates are not treated as unique IDs."""
    l_keys = [transform(row["text"] or "") for row in l_rows]
    l_counts = Counter(key for key in l_keys if key)
    index = defaultdict(list)
    for split in SPLITS:
        for row_number, row in enumerate(ner_rows[split]):
            key = transform(row["text"] or "")
            if key:
                index[key].append((split, row_number))
    per_split = {}
    for split in SPLITS:
        matched, unique, multiple = 0, 0, 0
        for key in l_keys:
            candidates = [candidate for candidate in index.get(key, ()) if candidate[0] == split] if key else []
            if candidates:
                matched += 1
                if len(candidates) == 1 and l_counts[key] == 1:
                    unique += 1
                else:
                    multiple += 1
        per_split[split] = {"l_rows_with_match": matched, "l_rows_one_to_one_by_text": unique,
                            "l_rows_ambiguous_by_text": multiple}
    return {"by_ner_split": per_split,
            "l_rows_with_any_match": sum(bool(key and key in index) for key in l_keys),
            "l_rows_with_multiple_ner_candidates": sum(len(index.get(key, ())) > 1 for key in l_keys if key),
            "l_rows_with_duplicate_text_in_l_test": sum(l_counts[key] > 1 for key in l_keys if key)}, index


def valid_duration(value):
    return value is not None and math.isfinite(float(value)) and float(value) >= 0


def candidate_pool(rows, duration):
    """Include missing duration and never claim exhaustive search after filtering."""
    result = {}
    for index, row in enumerate(rows):
        d = row["duration"]
        if not row["normalized"]:
            continue
        if not valid_duration(duration) or not valid_duration(d) or abs(float(duration) - float(d)) <= DURATION_TOLERANCE:
            result[index] = row["normalized"]
    return result


def cross_method_coverage(l_rows, norm_index, audio_pairs, fuzzy_pairs):
    """Combine evidence without treating approximate candidates as confirmed matches."""
    all_ids = {row["utterance_id"] for row in l_rows}
    audio = {r["vietmed_id"] for r in audio_pairs if r["ner_split"] == "test"}
    exact = {row["utterance_id"] for row in l_rows
             if any(split == "test" for split, _ in norm_index.get(normalize_v02(row["text"] or ""), ())) }
    fuzzy = {r["vietmed_id"] for r in fuzzy_pairs if r["ner_split"] == "test"}
    return {"denominator_l_test": len(all_ids), "audio_matched": len(audio),
            "normalized_text_matched": len(exact), "both_audio_and_text": len(audio & exact),
            "audio_only": len(audio - exact), "text_only": len(exact - audio),
            "audio_or_normalized_text": len(audio | exact),
            "fuzzy_candidates_without_audio_or_exact_text": len(fuzzy - audio - exact),
            "no_audio_exact_text_or_fuzzy_candidate": len(all_ids - audio - exact - fuzzy),
            "interpretation": "Union of evidence only; ambiguous audio and fuzzy candidates require review."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ner-dir", type=Path, required=True, help="revision-pinned NER download directory")
    parser.add_argument("--vietmed-test", type=Path, required=True, help="VietMed-test Arrow file")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory outside Git or under results/local")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to((ROOT / "results/local").resolve()):
        parser.error("detailed audit output must be outside the repository or under results/local")
    if output.exists():
        parser.error("output directory must not already exist")
    download = json.loads((args.ner_dir / "download_manifest.json").read_text(encoding="utf-8"))
    if download.get("dataset") != "leduckhai/VietMed-NER" or download.get("revision") != NER_REVISION:
        raise ValueError("Unexpected NER dataset or revision")
    for filename in NER_FILES.values():
        if sha256(args.ner_dir / filename) != download["files"][filename]["sha256"]:
            raise ValueError(f"Downloaded file hash mismatch: {filename}")

    ner_rows = {}
    ner_columns = {}
    for split, filename in NER_FILES.items():
        parquet = pq.ParquetFile(args.ner_dir / filename)
        ner_columns[split] = parquet.schema_arrow.names
        if "utterance_id" in ner_columns[split]:
            raise ValueError("NER includes an utterance_id; implement ID matching before text matching")
        rows = parquet.read(columns=["text", "duration"]).to_pylist()
        for row in rows:
            row["normalized"] = normalize_v02(row["text"] or "")
        ner_rows[split] = rows

    with pa.memory_map(str(args.vietmed_test), "r") as source:
        l_table = ipc.open_stream(source).read_all()
        l_rows = l_table.select(["utterance_id", "text", "duration"]).to_pylist()
        if len(l_rows) != 3437 or len({row["utterance_id"] for row in l_rows}) != len(l_rows):
            raise ValueError("Unexpected VietMed-test count or duplicate IDs")
        raw, _ = text_summary(l_rows, ner_rows, lambda text: text)
        normalized, norm_index = text_summary(l_rows, ner_rows, normalize_v02)

        groups = defaultdict(list)
        l_audio_status = Counter()
        for index in range(len(l_rows)):
            audio = l_table.slice(index, 1).select(["audio"]).to_pylist()[0]["audio"]
            decoded, status = eligible_audio(audio)
            if status:
                l_audio_status[status] += 1
                continue
            signal, rate = decoded
            groups[audio_key(signal, rate)].append((index, audio_anchors(signal)))
            l_audio_status["readable_non_silent"] += 1
        for key in groups:
            entries = groups[key]
            groups[key] = (np.asarray([i for i, _ in entries]), np.stack([a for _, a in entries]))
        print(f"Indexed {l_audio_status['readable_non_silent']} VietMed-test audio clips", flush=True)

        audio_pairs = []
        ner_audio_status = {split: Counter() for split in SPLITS}
        for split, filename in NER_FILES.items():
            offset = 0
            parquet = pq.ParquetFile(args.ner_dir / filename)
            for batch in parquet.iter_batches(batch_size=64, columns=["audio"]):
                for audio in batch.column(0).to_pylist():
                    row_number = offset
                    offset += 1
                    decoded, status = eligible_audio(audio)
                    if status:
                        ner_audio_status[split][status] += 1
                        continue
                    signal, rate = decoded
                    ner_audio_status[split]["readable_non_silent"] += 1
                    group = groups.get(audio_key(signal, rate))
                    if group is None:
                        continue
                    l_indices, anchors = group
                    difference = np.max(np.abs(anchors - audio_anchors(signal)), axis=1)
                    for l_index in l_indices[difference <= AUDIO_TOLERANCE]:
                        l_index = int(l_index)
                        l_audio = l_table.slice(l_index, 1).select(["audio"]).to_pylist()[0]["audio"]
                        l_decoded, status = eligible_audio(l_audio)
                        if status:
                            raise RuntimeError("Previously indexed audio could not be decoded")
                        l_signal, l_rate = l_decoded
                        matched, maximum = whole_audio_matches(l_signal, signal)
                        if l_rate == rate and matched:
                            l_row, n_row = l_rows[l_index], ner_rows[split][row_number]
                            audio_pairs.append({"vietmed_id": l_row["utterance_id"], "ner_split": split,
                                                "ner_row_index_0based": row_number, "max_abs_difference": maximum,
                                                "raw_text_equal": (l_row["text"] or "") == (n_row["text"] or ""),
                                                "normalized_text_equal": normalize_v02(l_row["text"] or "") == n_row["normalized"],
                                                "vietmed_reference": l_row["text"] or "", "ner_reference": n_row["text"] or ""})
            print(f"Checked {offset} NER {split} audio rows", flush=True)

    # Fuzzy text is a screening list, including all L-test rows for train/dev leakage review.
    fuzzy_pairs = []
    pools = {}
    for l_row in l_rows:
        key = normalize_v02(l_row["text"] or "")
        if not key:
            continue
        for split in SPLITS:
            if split == "test" and any(s == split for s, _ in norm_index.get(key, ())):
                continue
            duration = l_row["duration"]
            pool_key = (split, duration)
            if pool_key not in pools:
                pools[pool_key] = candidate_pool(ner_rows[split], duration)
            matches = process.extract(key, pools[pool_key], scorer=fuzz.ratio,
                                      score_cutoff=FUZZY_THRESHOLD, limit=None)
            for _, score, n_index in matches:
                n_row = ner_rows[split][n_index]
                if key == n_row["normalized"]:
                    continue
                fuzzy_pairs.append({"vietmed_id": l_row["utterance_id"], "ner_split": split,
                                    "ner_row_index_0based": n_index, "similarity": float(score),
                                    "vietmed_duration": duration, "ner_duration": n_row["duration"],
                                    "vietmed_reference": l_row["text"] or "", "ner_reference": n_row["text"] or ""})
    print(f"Screened {len(l_rows)} text rows for approximate candidates", flush=True)

    audio_by_l = defaultdict(list)
    audio_by_ner = defaultdict(list)
    for row in audio_pairs:
        audio_by_l[row["vietmed_id"]].append(row)
        audio_by_ner[(row["ner_split"], row["ner_row_index_0based"])].append(row)
    audio_splits = {}
    for split in SPLITS:
        pairs = [row for row in audio_pairs if row["ner_split"] == split]
        l_ids = {row["vietmed_id"] for row in pairs}
        unique = {row["vietmed_id"] for row in pairs
                  if len(audio_by_l[row["vietmed_id"]]) == 1 and len(audio_by_ner[(split, row["ner_row_index_0based"])]) == 1}
        audio_splits[split] = {"matching_pairs": len(pairs), "matched_l_test_rows": len(l_ids),
                               "one_to_one_across_all_splits": len(unique),
                               "matched_l_rows_normalized_text_equal": len({r["vietmed_id"] for r in pairs if r["normalized_text_equal"]}),
                               "matched_l_rows_normalized_text_different": len({r["vietmed_id"] for r in pairs if not r["normalized_text_equal"]})}
    fuzzy_splits = {split: {"candidate_pairs": sum(r["ner_split"] == split for r in fuzzy_pairs),
                             "distinct_l_test_rows": len({r["vietmed_id"] for r in fuzzy_pairs if r["ner_split"] == split})}
                    for split in SPLITS}
    summary = {
        "dataset": {"ner_repository": "leduckhai/VietMed-NER", "ner_revision": NER_REVISION,
                    "vietmed_revision_declared": "3cec171fa8653db0549783a47268f8680014df84",
                    "ner_rows": {s: len(ner_rows[s]) for s in SPLITS}, "ner_columns": ner_columns,
                    "vietmed_test_rows": len(l_rows), "vietmed_test_arrow_sha256": sha256(args.vietmed_test),
                    "ner_file_sha256": {name: download["files"][name]["sha256"] for name in NER_FILES.values()}},
        "id_join": {"possible": False, "reason": "NER parquet lacks a shared utterance ID; row index is not an ID"},
        "text_raw_exact": raw, "text_v02_exact": normalized,
        "test_cross_method_coverage": cross_method_coverage(l_rows, norm_index, audio_pairs, fuzzy_pairs),
        "audio_comparison": {"method": "same decoded sample rate, dimensions and length; 64 anchors then all samples",
                             "max_absolute_sample_difference": AUDIO_TOLERANCE,
                             "minimum_rms": SILENCE_RMS,
                             "limitations": "Exact clip boundaries required; missing, silent, re-cut or differently processed audio may not match.",
                             "l_audio_status": dict(l_audio_status),
                             "ner_audio_status": {s: dict(ner_audio_status[s]) for s in SPLITS},
                             "by_ner_split": audio_splits},
        "fuzzy_text_screening": {"similarity": "rapidfuzz.fuzz.ratio on v0.2 text",
                                 "threshold": FUZZY_THRESHOLD, "duration_tolerance_seconds": DURATION_TOLERANCE,
                                 "missing_duration": "included", "test_scope": "L rows without exact normalized NER-test text match",
                                 "train_dev_scope": "all VietMed-test rows; exact normalized text excluded",
                                 "status": "unverified candidates, not confirmed matches or leakage",
                                 "by_ner_split": fuzzy_splits},
        "normalization": {"version": "v0.2", "sha256": sha256(ROOT / "src/thesis_asr/text/normalize_v02.py"),
                          "base_sha256": sha256(ROOT / "src/thesis_asr/text/normalize.py")},
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "pyarrow": pa.__version__,
                     "rapidfuzz": version("rapidfuzz"), "soundfile": sf.__version__},
        "script_sha256": sha256(Path(__file__))}
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, rows in (("audio_matches.csv", audio_pairs), ("fuzzy_candidates.csv", fuzzy_pairs)):
        if rows:
            with (output / name).open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps({"text_v02_exact": normalized, "audio_by_split": audio_splits,
                      "fuzzy_by_split": fuzzy_splits}, ensure_ascii=False), flush=True)
    print(f"Private audit outputs: {output}", flush=True)


if __name__ == "__main__":
    main()
