"""Exploratory VietMed-NER MTER on local transcripts; never a final test score."""

import argparse
from collections import Counter, defaultdict
import csv
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import sys

import jiwer
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from thesis_asr.text.normalize_v02 import normalize_v02

MEDICAL = {"DISEASESYMTOM", "DRUGCHEMICAL", "ORGAN", "DIAGNOSTICS",
           "TREATMENT", "SURGERY", "PREVENTIVEMED", "MEDDEVICETECHNIQUE"}
MODELS = ("small", "medium", "wav2vec2")
SAMPLE_SEED = 20261227


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_labeled_words(words, labels, sentence):
    """Expand each labeled input word, refusing BIO or sentence-normalization mismatch."""
    if len(words) != len(labels):
        return None, "word_label_count_mismatch"
    tokens, entities, current = [], [], None
    for word, label in zip(words, labels):
        start = len(tokens)
        tokens.extend(normalize_v02(word).split())
        end = len(tokens)
        if label == "0":
            current = None
        elif label.startswith("B-"):
            current = {"kind": label[2:], "start": start, "end": end}
            if current["kind"] in MEDICAL:
                entities.append(current)
        elif label.startswith("I-") and current is not None and current["kind"] == label[2:]:
            current["end"] = end
        else:
            return None, "invalid_bio"
        if label != "0" and end == start:
            return None, "labeled_word_normalizes_to_empty"
    if tokens != normalize_v02(sentence or "").split():
        return None, "per_word_normalization_mismatch"
    return (tokens, entities), None


def match_spans(ner_tokens, l_tokens, entities):
    """Only transfer complete spans inside one exact equal block, unique in L."""
    opcodes = SequenceMatcher(None, ner_tokens, l_tokens, autojunk=False).get_opcodes()
    equal = [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in opcodes if tag == "equal"]
    lengths = [i2 - i1 for i1, i2, _, _ in equal]
    longest = max(lengths, default=0)
    largest = [block for block in equal if block[1] - block[0] == longest]
    # A tie is not resolved using test outcomes.
    common = largest[0] if longest and len(largest) == 1 else None
    accepted, rejected = [], []
    for entity in entities:
        start, end = entity["start"], entity["end"]
        tokens = ner_tokens[start:end]
        occurrences = [i for i in range(len(l_tokens) - len(tokens) + 1)
                       if tokens and l_tokens[i:i + len(tokens)] == tokens]
        blocks = [b for b in equal if b[0] <= start and end <= b[1]]
        if len(occurrences) != 1 or len(blocks) != 1:
            rejected.append({**entity, "reason": "repeated_or_partial_or_absent"})
            continue
        block = blocks[0]
        mapped = block[2] + start - block[0]
        if mapped != occurrences[0]:
            rejected.append({**entity, "reason": "alignment_ambiguity"})
            continue
        accepted.append({**entity, "l_start": mapped, "l_end": mapped + len(tokens),
                         "common_block": common is not None and block == common,
                         "term": " ".join(tokens)})
    return accepted, rejected, (common[2], common[3]) if common else None


def score_spans(reference, prediction, spans):
    """G2: all reference tokens equal, with no insert strictly inside the span."""
    result = jiwer.process_words(reference, prediction)
    chunks = result.alignments[0]
    hits = set()
    insertions = set()
    for c in chunks:
        if c.type == "equal":
            hits.update(range(c.ref_start_idx, c.ref_end_idx))
        if c.type == "insert":
            insertions.add(c.ref_start_idx)
    return [all(i in hits for i in range(s["l_start"], s["l_end"]))
            and not any(s["l_start"] < p < s["l_end"] for p in insertions) for s in spans]


def crop_prediction(reference, prediction, start, end):
    """Project L block to hypothesis using full-sentence alignment; exclude boundary insertions."""
    result = jiwer.process_words(reference, prediction)
    selected = []
    for c in result.alignments[0]:
        if c.type in ("equal", "substitute"):
            for ref_pos in range(max(c.ref_start_idx, start), min(c.ref_end_idx, end)):
                selected.append(c.hyp_start_idx + ref_pos - c.ref_start_idx)
        elif c.type == "insert" and start < c.ref_start_idx < end:
            selected.extend(range(c.hyp_start_idx, c.hyp_end_idx))
    hyp = result.hypotheses[0]
    return " ".join(hyp[min(selected):max(selected) + 1]) if selected else ""


def load_predictions(path):
    result = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in result:
                raise ValueError("Duplicate prediction ID")
            if row["reference_normalized"] != normalize_v02(row["reference"]):
                raise ValueError("Reference v0.2 mismatch")
            if row["prediction_normalized"] != normalize_v02(row["prediction"]):
                raise ValueError("Prediction v0.2 mismatch")
            result[row["id"]] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ner", type=Path, required=True)
    parser.add_argument("--vietmed-test", type=Path, required=True)
    parser.add_argument("--audio-matches", type=Path, required=True)
    parser.add_argument("--correlation-candidates", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, default=ROOT / "results/local/batch4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Output directory already exists")
    if output.is_relative_to(ROOT) and not output.is_relative_to((ROOT / "results/local").resolve()):
        parser.error("Detailed output must be outside the repo or in results/local")

    ner = pq.read_table(args.ner, columns=["text", "words", "labels"]).to_pylist()
    with pa.memory_map(str(args.vietmed_test), "r") as source:
        table = ipc.open_stream(source).read_all()
        lrows = table.select(["utterance_id", "text"]).to_pylist()
    refs = {r["utterance_id"]: r["text"] for r in lrows}
    if len(refs) != len(lrows) or len(refs) != 3437:
        raise ValueError("Unexpected test IDs")
    preds = {m: load_predictions(args.prediction_root / m / "predictions.jsonl") for m in MODELS}
    for m in MODELS:
        if set(preds[m]) != set(refs):
            raise ValueError("Predictions have different IDs")
        for vid, reference in refs.items():
            if preds[m][vid]["reference"] != reference:
                raise ValueError("Prediction reference differs from the dataset")

    candidates = defaultdict(list)
    with args.audio_matches.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["ner_split"] == "test":
                candidates[row["vietmed_id"]].append(int(row["ner_row_index_0based"]))
    correlation = json.loads(args.correlation_candidates.read_text(encoding="utf-8"))
    for vid, entries in correlation.items():
        if vid in candidates:
            raise ValueError("Correlation IDs overlap strict audio IDs")
        candidates[vid] = [entry["ner_index"] for entry in entries]
    if not set(candidates) <= set(refs):
        raise ValueError("Unknown audio-match ID")
    # Do not silently choose one of several audio candidates.
    c_counts = Counter()
    scores = {method: {m: Counter() for m in MODELS} for method in ("common_block", "whole_sentence")}
    per_kind = defaultdict(Counter)
    details = []
    for vid, reference in refs.items():
        indexes = candidates.get(vid, [])
        if len(indexes) != 1:
            c_counts["no_candidate" if not indexes else "multiple_candidates"] += 1
            continue
        index = indexes[0]
        entry = ner[index]
        normalized, reason = normalize_labeled_words(entry["words"], entry["labels"], entry["text"])
        if reason:
            c_counts[reason] += 1
            continue
        ner_tokens, entities = normalized
        l_tokens = normalize_v02(reference or "").split()
        accepted, rejected, block = match_spans(ner_tokens, l_tokens, entities)
        c_counts["valid_unique_sentence_pairs"] += 1
        c_counts["source_medical_spans"] += len(entities)
        c_counts["untransferable_medical_spans"] += len(rejected)
        if not entities:
            c_counts["sentences_without_source_medical_spans"] += 1
        if rejected:
            c_counts["sentences_with_untransferable_spans"] += 1
        methods = {
            "whole_sentence": accepted,
            "common_block": [s for s in accepted if s["common_block"]],
        }
        for method, spans in methods.items():
            if not spans:
                continue
            c_counts[method + "_sentences_scored"] += 1
            c_counts[method + "_spans_scored"] += len(spans)
            for m in MODELS:
                pred = preds[m][vid]["prediction_normalized"]
                if method == "common_block":
                    start, end = block
                    ref_use = " ".join(l_tokens[start:end])
                    pred_use = crop_prediction(" ".join(l_tokens), pred, start, end)
                    relative = [{**s, "l_start": s["l_start"] - start, "l_end": s["l_end"] - start}
                                for s in spans]
                else:
                    ref_use, pred_use, relative = " ".join(l_tokens), pred, spans
                ok = score_spans(ref_use, pred_use, relative)
                for span, correct in zip(spans, ok):
                    scores[method][m]["total"] += 1
                    scores[method][m]["wrong"] += not correct
                    per_kind[(method, m, span["kind"])]["total"] += 1
                    per_kind[(method, m, span["kind"])]["wrong"] += not correct
                    details.append({"method": method, "model": m, "id": vid, "ner_index": index,
                                    "type": span["kind"], "term": span["term"],
                                    "reference": reference, "ner_text": entry["text"],
                                    "prediction": preds[m][vid]["prediction"], "correct": bool(correct),
                                    "l_start": span["l_start"], "l_end": span["l_end"]})
    output.mkdir(parents=True)
    with (output / "span_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    eligible = [d for d in details if d["method"] == "whole_sentence" and d["model"] == "small"]
    sample = random.Random(SAMPLE_SEED).sample(eligible, min(30, len(eligible)))
    with (output / "review_30.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = list(details[0]) + ["human_verdict", "human_notes"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sample)
    metrics = {method: {m: {"wrong": int(v["wrong"]), "total": int(v["total"]),
                              "mter": v["wrong"] / v["total"] if v["total"] else None}
                        for m, v in model.items()} for method, model in scores.items()}
    breakdown = [{"method": method, "model": model, "entity_type": kind,
                  "wrong": int(v["wrong"]), "total": int(v["total"])}
                 for (method, model, kind), v in sorted(per_kind.items())]
    summary = {
        "status": "exploratory; not full-test MTER; no manual validation; missing-label policy undecided",
        "counts": dict(c_counts), "metrics": metrics, "by_entity_type": breakdown,
        "methods": {
            "common_block": "unique longest exact equal NER/L block; project its hypothesis using full alignment, exclude boundary insertions, re-align cropped block; only complete unique spans",
            "whole_sentence": "full L reference/hypothesis alignment; all complete unique spans in equal blocks",
        },
        "scoring": "v0.2; jiwer word alignment; all span tokens equal; no insertion strictly inside span",
        "limitations": ["Audio-correlation candidates are exploratory and were selected after inspecting mismatches.",
                        "Equal-token alignment may not recover gold labels; unmatched and missing annotations are not scored.",
                        "The longest equal block is one explicit crop protocol, not an instructor-approved requirement.",
                        "The cropped hypothesis is projected from full-sentence alignment; boundary insertions are excluded.",
                        "Extra medical terms, region breakdown, confidence intervals and 30-term human review are not complete."],
        "sample_seed": SAMPLE_SEED,
        "input_sha256": {"ner": digest(args.ner), "vietmed_test": digest(args.vietmed_test),
                         "audio_matches": digest(args.audio_matches),
                         "correlation_candidates": digest(args.correlation_candidates),
                         **{m: digest(args.prediction_root / m / "predictions.jsonl") for m in MODELS}},
        "code_sha256": digest(Path(__file__)), "jiwer_version": __import__("importlib.metadata", fromlist=["version"]).version("jiwer"),
        "normalize_v02_sha256": digest(ROOT / "src/thesis_asr/text/normalize_v02.py"),
        "normalize_v01_sha256": digest(ROOT / "src/thesis_asr/text/normalize.py"),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": summary["counts"], "metrics": metrics}, indent=2))
    print("Private output:", output)


if __name__ == "__main__":
    main()
