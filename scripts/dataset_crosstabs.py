"""Aggregate dataset metadata without exporting audio, transcripts or speaker IDs."""
import argparse
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import re
import sys

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import soundfile as sf

REVISIONS = {"vietmed": "3cec171fa8653db0549783a47268f8680014df84",
             "vimd": "3a5b30157034e7eadd5c75fae1a820c6f9383398"}


def accumulator():
    return {"rows": 0, "duration_count": 0, "seconds": 0.0, "minimum": None, "maximum": None,
            "over_30_seconds": 0, "missing_speaker": 0, "speakers": set()}


def add(acc, speaker, duration):
    acc["rows"] += 1
    if speaker is None or not str(speaker).strip():
        acc["missing_speaker"] += 1
    else:
        acc["speakers"].add(str(speaker))
    try:
        value = float(duration)
    except (TypeError, ValueError):
        return
    if not math.isfinite(value) or value < 0:
        return
    acc["duration_count"] += 1
    acc["seconds"] += value
    acc["minimum"] = value if acc["minimum"] is None else min(acc["minimum"], value)
    acc["maximum"] = value if acc["maximum"] is None else max(acc["maximum"], value)
    acc["over_30_seconds"] += value > 30


def finish(acc):
    n = acc["duration_count"]
    return {"utterances": acc["rows"], "speakers": len(acc["speakers"]),
            "missing_speaker": acc["missing_speaker"], "duration_missing": acc["rows"] - n,
            "hours": acc["seconds"] / 3600 if n else None,
            "min_seconds": acc["minimum"], "mean_seconds": acc["seconds"] / n if n else None,
            "max_seconds": acc["maximum"], "over_30_seconds": acc["over_30_seconds"]}


def label(value):
    return str(value).strip() if value is not None and str(value).strip() else "[missing]"


def duration_of_audio(audio):
    try:
        stream = io.BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
        info = sf.info(stream)
        return info.frames / info.samplerate
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return None


def arrow_rows(path):
    with pa.memory_map(str(path), "r") as source:
        table = ipc.open_stream(source).read_all()
        yield from table.select(["duration", "speaker_name", "accent", "rec_condition", "icd10_code"]).to_pylist()


def vimd_files(snapshot):
    files = defaultdict(list)
    for path in (snapshot / "data").glob("*.parquet"):
        match = re.fullmatch(r"(train|valid|test)-(\d+)-of-(\d+)\.parquet", path.name)
        if match:
            files[match[1]].append((int(match[2]), int(match[3]), path))
    if set(files) != {"train", "valid", "test"}:
        raise ValueError("ViMD split files missing")
    for split, parts in files.items():
        count = parts[0][1]
        if {x[0] for x in parts} != set(range(count)) or any(x[1] != count for x in parts):
            raise ValueError("Incomplete ViMD shard set: " + split)
    return files


def vimd_rows(file, metadata_only=False):
    columns = ["speakerID", "region", "province_code"] if metadata_only else ["speakerID", "region", "province_code", "audio"]
    batches = pq.ParquetFile(file).iter_batches(batch_size=1024 if metadata_only else 8, columns=columns)
    for batch in batches:
        yield from batch.to_pylist()


def compute(dataset, base, metadata_only=False):
    splits = ("train", "dev", "test") if dataset == "vietmed" else ("train", "valid", "test")
    tables = defaultdict(lambda: defaultdict(accumulator))
    overall = {s: accumulator() for s in (*splits, "total")}
    split_speakers = {s: set() for s in splits}
    speaker_metadata = {s: defaultdict(set) for s in splits}
    central_test_speakers = set()
    files = vimd_files(base) if dataset == "vimd" else None
    for split in splits:
        if dataset == "vietmed":
            streams = [(0, 1, arrow_rows(base / f"viet_med-{split}.arrow"))]
        else:
            streams = []
            for i, total, file in sorted(files[split]):
                streams.append((i, total, vimd_rows(file, metadata_only)))
        for index, total, stream in streams:
            for row in stream:
                if dataset == "vietmed":
                    speaker, duration = row["speaker_name"], row["duration"]
                    accent, condition, icd = map(label, (row["accent"], row["rec_condition"], row["icd10_code"]))
                    if split == "test" and accent in ("North Central Coast", "South Central Coast") and speaker:
                        central_test_speakers.add(str(speaker))
                    dimensions = (("accent", accent), ("condition", condition), ("icd10", icd),
                                  ("accent_condition_test", (accent, condition)) if split == "test" else None)
                else:
                    speaker = row["speakerID"]
                    duration = None if metadata_only else duration_of_audio(row["audio"])
                    dimensions = (("region", label(row["region"])),)
                    if speaker is not None and str(speaker).strip():
                        speaker_metadata[split][str(speaker)].add((label(row["region"]), label(row["province_code"])))
                for s in (split, "total"):
                    add(overall[s], speaker, duration)
                if speaker is not None and str(speaker).strip():
                    split_speakers[split].add(str(speaker))
                for dimension in dimensions:
                    if dimension is None:
                        continue
                    name, value = dimension
                    add(tables[name][(value, split)], speaker, duration)
                    if name != "accent_condition_test":
                        add(tables[name][(value, "total")], speaker, duration)
            if dataset == "vimd" and ((index + 1) % 10 == 0 or index + 1 == total):
                print(f"{split}: {index+1}/{total} shards", file=sys.stderr, flush=True)
    result_tables = {}
    for name, cells in tables.items():
        result_tables[name] = []
        for (value, split), acc in sorted(cells.items()):
            record = {"split": split, **finish(acc)}
            if isinstance(value, tuple):
                record.update({"accent": value[0], "condition": value[1]})
            else:
                record["group"] = value
            result_tables[name].append(record)
    overlaps = {f"{a}_{b}": len(split_speakers[a] & split_speakers[b])
                for i, a in enumerate(splits) for b in splits[i+1:]}
    overlap_metadata = {}
    if dataset == "vimd":
        for i, a in enumerate(splits):
            for b in splits[i+1:]:
                common = split_speakers[a] & split_speakers[b]
                overlap_metadata[f"{a}_{b}"] = {
                    "same_region_and_province_sets": sum(speaker_metadata[a][key] == speaker_metadata[b][key] for key in common),
                    "different_region_or_province_sets": sum(speaker_metadata[a][key] != speaker_metadata[b][key] for key in common)}
    result = {"dataset": dataset, "revision": REVISIONS[dataset],
            "duration_method": ("unavailable in metadata-only pass" if metadata_only else
                                "duration metadata seconds" if dataset == "vietmed" else "audio header frames/sample rate"),
            "speaker_method": "distinct nonempty speaker IDs; ID equality is not proof of individual identity",
            "splits": {s: finish(overall[s]) for s in (*splits, "total")},
            "speaker_id_overlap": overlaps, "overlap_metadata": overlap_metadata, "tables": result_tables}
    if dataset == "vietmed":
        result["central_coast_test_speaker_union"] = len(central_test_speakers)
    return result


def merge_vimd_timing(result, previous):
    if previous["methods"]["vimd_revision"] != REVISIONS["vimd"]:
        raise ValueError("Previous ViMD revision does not match")
    for split, row in result["splits"].items():
        old = previous["vimd"][split]
        if row["utterances"] != old["rows"] or row["speakers"] != old["speaker_ids"] or old["duration_missing"]:
            raise ValueError("Previous totals do not match current ViMD metadata or have missing durations")
        durations = old["duration_seconds"]
        row.update({"hours": old["hours"], "duration_missing": 0,
                    "min_seconds": durations["min"], "mean_seconds": durations["mean"],
                    "max_seconds": durations["max"], "over_30_seconds": None})
    for row in result["tables"]["region"]:
        old = previous["vimd"][row["split"]]["regions"].get(row["group"])
        if old is None or old["rows"] != row["utterances"] or old["hours"] is None:
            raise ValueError("Previous regional duration does not match current metadata")
        row.update({"hours": old["hours"], "duration_missing": 0, "over_30_seconds": None})
    result["duration_method"] = ("prior dataset_overview.json full scan: audio header frames/sample rate; "
                                 "region row counts, split counts and speaker totals revalidated")
    result["duration_source"] = "results/tables/dataset_overview.json"
    return result


def format_cell(row):
    if row is None:
        return "0 / 0 / 0.00"
    hours = f'{row["hours"]:.2f}' if row["hours"] is not None else "NA"
    if row["duration_missing"]:
        hours += "*"
    return f'{row["speakers"]:,} / {row["utterances"]:,} / {hours}'


def render_crosstab(dataset, name, splits):
    rows = dataset["tables"][name]
    groups = sorted({r["group"] for r in rows})
    cells = {(r["group"], r["split"]): r for r in rows}
    result = ["| Group | " + " | ".join(splits) + " |",
              "| --- | " + " | ".join(["---"] * len(splits)) + " |"]
    for group in groups:
        result.append("| " + group + " | " + " | ".join(format_cell(cells.get((group, s))) for s in splits) + " |")
    result.append("| **Total** | " + " | ".join(format_cell(dataset["splits"][s]) for s in splits) + " |")
    return "\n".join(result)


def render_report(vietmed, vimd, subset=None, duration_audit=None):
    if duration_audit:
        if duration_audit["revision"] != vimd["revision"]:
            raise ValueError("Duration audit revision differs from ViMD")
        for split in ("train", "valid", "test", "total"):
            old = vimd["splits"][split]
            checked = duration_audit[split]
            if (old["utterances"] != checked["rows"] or checked["missing_duration"] or
                    not math.isclose(old["max_seconds"], checked["max_seconds"], abs_tol=1e-7)):
                raise ValueError("Duration audit does not match existing ViMD statistics: " + split)
            old["over_30_seconds"] = checked["over_30_seconds"]
    vs, ms = ["train", "dev", "test", "total"], ["train", "valid", "test", "total"]
    lines = [
        "# Dataset profile — VietMed-L and ViMD",
        "Each cross-tab cell is **distinct speaker IDs / utterances / hours**. A zero cell means no rows in that group/split. Hours are rounded independently; speaker IDs can occur in multiple groups, so do not add group speaker counts. An asterisk means some row durations are missing. IDs are not confirmed individual identities.",
        "Source: [VietMed card](https://huggingface.co/datasets/leduckhai/VietMed) and [ViMD card](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset). Aggregate inputs: [VietMed](../../results/tables/dataset_crosstabs_vietmed.json), [ViMD](../../results/tables/dataset_crosstabs_vimd.json); code: [dataset_crosstabs.py](../../scripts/dataset_crosstabs.py).",
        f'Data versions: VietMed {vietmed["revision"]}; ViMD {vimd["revision"]}. VietMed uses its duration column; ViMD duration comes from audio header frames / sample rate.',
        "## VietMed-L: accent × split (six original labels)",
        render_crosstab(vietmed, "accent", vs),
        "## VietMed-L: recording condition × split (eight original labels)",
        render_crosstab(vietmed, "condition", vs),
        "## VietMed-L: ICD-10 label × split",
        "The original ICD-10 labels are reproduced as provided; similar labels such as O00-O9A and O00_O99 are not merged without source verification.",
        render_crosstab(vietmed, "icd10", vs),
        "## ViMD: region × split",
        render_crosstab(vimd, "region", ms),
    ]
    rows = vietmed["tables"]["accent_condition_test"]
    accents = sorted({r["group"] for r in vietmed["tables"]["accent"]})
    conditions = sorted({r["group"] for r in vietmed["tables"]["condition"]})
    cells = {(r["accent"], r["condition"]): r for r in rows}
    matrix = ["| Accent | " + " | ".join(conditions) + " |",
              "| --- | " + " | ".join(["---"] * len(conditions)) + " |"]
    for accent in accents:
        matrix.append("| " + accent + " | " + " | ".join(format_cell(cells.get((accent, cond)))
                                                            for cond in conditions) + " |")
    lines.extend(["## VietMed-L test: accent × recording condition", "\n".join(matrix),
                  "The full test is not perfectly one-to-one by accent and recording condition: North has 607 Tel and 86 Talkshow rows; South East has 283 News, 376 Podcast and 91 Diagnosis rows. Nonetheless several cells contain only one speaker ID. This is descriptive and does not isolate the effect of accent."])
    duration = ["| Dataset | Split | Min (s) | Mean (s) | Max (s) | Missing duration | >30 s |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, dataset, splits in (("VietMed-L", vietmed, vs), ("ViMD", vimd, ms)):
        for split in splits:
            r = dataset["splits"][split]
            def sec(key):
                return "NA" if r[key] is None else f'{r[key]:.2f}'
            over = "NA" if r["over_30_seconds"] is None else r["over_30_seconds"]
            duration.append(f'| {name} | {split} | {sec("min_seconds")} | {sec("mean_seconds")} | {sec("max_seconds")} | {r["duration_missing"]} | {over} |')
    lines.extend(["## Utterance duration", "\n".join(duration),
                  "The >30 s column is strictly greater than 30 seconds; NA means this count is unavailable. ViMD min/mean/max and regional hours reuse an earlier complete audio-header scan, checked against current metadata totals and per-region row counts. When present, >30 s counts come from a separate full audio-header audit."])
    overlap = ["| Dataset | Train–dev/valid | Train–test | Dev/valid–test |",
               "| --- | ---: | ---: | ---: |"]
    for name, dataset, key in (("VietMed-L", vietmed, "dev"), ("ViMD", vimd, "valid")):
        o = dataset["speaker_id_overlap"]
        overlap.append(f'| {name} | {o["train_"+key]} | {o["train_test"]} | {o[key+"_test"]} |')
    vimd_sum = sum(vimd["splits"][s]["speakers"] for s in ("train", "valid", "test"))
    vimd_total = vimd["splits"]["total"]["speakers"]
    lines.extend(["## Speaker ID overlap", "\n".join(overlap),
                  f'ViMD has {vimd_sum:,} when per-split distinct ID counts are added and {vimd_total:,} distinct IDs after combining splits. Overlap explains the difference in ID counts; equal IDs alone do not establish that they are the same person. Missing-ID counts are in the aggregate inputs.',
                  f'Of the shared ViMD valid/test IDs, {vimd["overlap_metadata"]["valid_test"]["same_region_and_province_sets"]} have matching region/province metadata across splits and {vimd["overlap_metadata"]["valid_test"]["different_region_or_province_sets"]} differ; this is not proof of identity.',
                  "## Dataset licenses",
                  "- VietMed-L: the [dataset card](https://huggingface.co/datasets/leduckhai/VietMed) declares MIT. MIT permits reuse and redistribution subject to retaining the copyright and permission notice; it includes a warranty disclaimer. See the [MIT text](https://opensource.org/license/mit).",
                  "- ViMD: the [dataset card](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) declares CC BY-NC-ND 4.0: attribution required, noncommercial use, and no distribution of adapted material; see the [license](https://creativecommons.org/licenses/by-nc-nd/4.0/). Source and other rights may also apply.",
                  "- VietMed: in the [arXiv paper, Appendix A.1](https://arxiv.org/pdf/2404.05659), the authors state that they collected and published the source data for noncommercial and research purposes in their fair-use discussion. This statement is distinct from the dataset card's MIT declaration; seek clarification before uses outside that context.",
                  "- Raw audio and transcripts remain outside Git."])
    accent = vietmed["tables"]["accent"]
    icd = vietmed["tables"]["icd10"]
    cond = vietmed["tables"]["condition"]
    present = lambda rows, split: {r["group"] for r in rows if r["split"] == split and r["utterances"]}
    unseen_accents = sorted(present(accent, "test") - present(accent, "train"))
    common_icd = sorted(present(icd, "test") & present(icd, "train"))
    lines.extend(["## Notes for R2",
                  "VietMed-L train lacks the following original accent labels present in test: " + ", ".join(unseen_accents) + ".",
                  "VietMed-L train/test share these original ICD-10 labels: " + ", ".join(common_icd) + ". The train recording-condition labels are " + ", ".join(sorted(present(cond, "train"))) + f'; test has {len(present(cond, "test"))} labels. Fine-tuning evaluation may therefore include both unseen diagnostic-label groups and recording conditions; it does not isolate their causal effects.',
                  f'Combining the North Central Coast and South Central Coast labels gives {vietmed["central_coast_test_speaker_union"]} distinct VietMed-L test speaker IDs (21 and 809 utterances respectively). Accent results for these speakers are descriptive.'])
    if subset:
        st = subset["stats"]
        lines.extend(["## Balanced ViMD-test subset",
                      f'The manifest selects {st["total"]:,} test clips: {st["per_region"]:,} in each region, one clip per distinct speaker ID. Seed: {subset["seed"]}; ranking uses deterministic SHA-256 as implemented in [select_vimd_subset.py](../../scripts/select_vimd_subset.py). This is a project choice, not a subset size specified by G2.',
                      f'Eligible test speaker IDs: North {st["eligible_speaker_ids_per_region"]["North"]:,}, Central {st["eligible_speaker_ids_per_region"]["Central"]:,}, South {st["eligible_speaker_ids_per_region"]["South"]:,}. Test clips from any speaker ID also present in train or valid were excluded; this excluded {sum(st["excluded_test_utterances_by_region"].values())} test clips.',
                      'Counts and distinct speaker IDs are equal by region; duration and provincial distribution are not guaranteed equal. The ID-only [selection](../../results/tables/vimd_test_balanced_ids.csv) and [manifest](../../results/tables/vimd_test_balanced_manifest.json) contain no transcript or audio.'])
    if duration_audit:
        lines.append("The full-scan [ViMD duration audit](../../results/tables/vimd_duration_audit.json) records counts and revision; no audio or transcript is exported.")
    return "\n\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("vietmed", "vimd", "report"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--vimd", type=Path, help="ViMD aggregate JSON when rendering a report")
    parser.add_argument("--prior-overview", type=Path, help="Reuse verified ViMD audio-duration aggregates")
    parser.add_argument("--subset", type=Path, help="Balanced ViMD subset manifest for report")
    parser.add_argument("--duration-audit", type=Path, help="ViMD >30-second full-scan audit for report")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.dataset == "report":
        if args.vimd is None:
            parser.error("--vimd is required for a report")
        vietmed = json.loads(args.input.read_text(encoding="utf-8-sig"))
        vimd = json.loads(args.vimd.read_text(encoding="utf-8-sig"))
        subset = json.loads(args.subset.read_text(encoding="utf-8-sig")) if args.subset else None
        audit = json.loads(args.duration_audit.read_text(encoding="utf-8-sig")) if args.duration_audit else None
        args.output.write_text(render_report(vietmed, vimd, subset, audit), encoding="utf-8")
    else:
        if args.prior_overview and args.dataset != "vimd":
            parser.error("--prior-overview applies only to ViMD")
        result = compute(args.dataset, args.input, metadata_only=bool(args.prior_overview))
        if args.prior_overview:
            result = merge_vimd_timing(result, json.loads(args.prior_overview.read_text(encoding="utf-8-sig")))
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
