"""Count-only audits of the existing subset and historical predictions."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from thesis_asr.text.normalize_v02 import normalize_v02


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(args):
    import pyarrow.parquet as pq
    with args.ids.open(encoding='utf-8-sig', newline='') as f:
        selected = {r['id']: r['region'] for r in csv.DictReader(f)}
    valid = set()
    for path in sorted(args.data.glob('valid-*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(columns=['speakerID']):
            valid.update(x for x in batch.column(0).to_pylist() if x)
    if not valid: raise ValueError('Missing valid metadata')
    found = {}
    all_overlap = {r: set() for r in ('North', 'Central', 'South')}
    for path in sorted(args.data.glob('test-*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(columns=['filename', 'region', 'speakerID']):
            for row in batch.to_pylist():
                if row['speakerID'] in valid:
                    all_overlap[row['region']].add(row['speakerID'])
                if row['filename'] in selected:
                    if row['filename'] in found or row['region'] != selected[row['filename']]:
                        raise ValueError('Duplicate or mismatched subset ID')
                    found[row['filename']] = row
    if len(found) != len(selected) or len(selected) != 1116: raise ValueError('Subset size mismatch')
    by_region = {}
    for region in ('North', 'Central', 'South'):
        rows = [r for r in found.values() if r['region'] == region]
        speakers = {r['speakerID'] for r in rows}
        by_region[region] = {'selected_clips': len(rows), 'selected_speakers': len(speakers),
                             'selected_speakers_in_valid': len(speakers & valid),
                             'all_test_speakers_in_valid': len(all_overlap[region])}
    if any(x['selected_clips'] != 372 or x['selected_speakers'] != 372 for x in by_region.values()):
        raise ValueError('Subset is not one clip per speaker and balanced per region')
    return {'selected_manifest_sha256': digest(args.ids), 'by_region': by_region}


def tokens(args):
    from transformers import AutoTokenizer
    mapping = {'small': ('vinai/PhoWhisper-small', 'a86b604c346caf7148c37512eafe783a16420adb'),
               'medium': ('vinai/PhoWhisper-medium', '55a7e3eb6c906de891f8f06a107754427dd3be79')}
    tokenizers = {}
    results = []
    for item in args.item:
        label, model, filename = item.split('=', 2)
        if model not in tokenizers:
            name, revision = mapping[model]
            tokenizers[model] = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
        path = Path(filename)
        rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
        single = [r for r in rows if r.get('segments') == 1]
        nums = [len(tokenizers[model].encode(r['prediction'], add_special_tokens=False)) for r in single]
        results.append({'run': label, 'rows': len(rows), 'single_segment_rows': len(single),
                        'multi_or_unknown_segment_excluded': len(rows) - len(single),
                        'retokenized_at_least_220': sum(x >= 220 for x in nums),
                        'max_retokenized': max(nums, default=0), 'prediction_sha256': digest(path)})
    return {'method': 'Retokenize saved decoded predictions without special tokens; single-segment rows only. '
                      'This is a proxy, not the original generated token IDs or proof of truncation.', 'runs': results}


def pilot(args):
    import jiwer
    old = json.loads(args.pilot.read_text(encoding='utf-8'))
    batch = [json.loads(s) for s in args.batch4.read_text(encoding='utf-8').splitlines() if s.strip()]
    if len(old) != 200 or len(batch) < 200: raise ValueError('Expected 200 pilot rows and at least 200 batch rows')
    first = batch[:200]
    if len({r['id'] for r in old}) != 200 or any((a['id'], a['reference']) != (b['id'], b['reference']) for a, b in zip(old, first)):
        raise ValueError('Pilot and batch references/IDs do not match in order')
    pairs = [(a, b) for a, b in zip(old, first) if b['duration_seconds'] < 30]
    refs = [normalize_v02(a['reference']) for a, _ in pairs]
    ah = [normalize_v02(a['prediction']) for a, _ in pairs]
    bh = [normalize_v02(b['prediction']) for _, b in pairs]
    return {'rows_before_filter': 200, 'duration_filter': 'less than 30 seconds', 'rows_scored': len(pairs),
            'different_raw': sum(a['prediction'] != b['prediction'] for a, b in pairs),
            'different_v02': sum(x != y for x, y in zip(ah, bh)),
            'pilot_wer_v02': jiwer.wer(refs, ah), 'batch4_wer_v02': jiwer.wer(refs, bh),
            'pilot_prediction_sha256': digest(args.pilot), 'batch4_prediction_sha256': digest(args.batch4),
            'caveat': 'Historical runs differ in more than batch size, including generation token limit; '
                      'differences do not prove padding alone caused them. Descriptive only; do not tune on test.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='task', required=True)
    a = sub.add_parser('overlap'); a.add_argument('--data', type=Path, required=True); a.add_argument('--ids', type=Path, required=True)
    b = sub.add_parser('tokens'); b.add_argument('--item', action='append', required=True, help='label=model=prediction JSONL path')
    c = sub.add_parser('pilot'); c.add_argument('--pilot', type=Path, required=True); c.add_argument('--batch4', type=Path, required=True)
    for child in (a, b, c): child.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = {'task': args.task, 'script_sha256': digest(Path(__file__)), 'result': globals()[args.task](args)}
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
