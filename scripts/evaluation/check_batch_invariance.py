"""Compare two dev runs without exposing per-utterance transcripts."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (path / 'predictions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != 200 or len({r['id'] for r in rows}) != 200:
        raise ValueError('Each dev run must have 200 distinct utterances')
    return config, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--one', type=Path, required=True)
    p.add_argument('--sixteen', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    first, a = load(args.one)
    second, b = load(args.sixteen)
    common = ('model', 'model_revision', 'dataset_revision', 'split', 'offset', 'count', 'normalization_version',
              'dtype', 'sample_rate', 'decoding', 'padding', 'git_commit', 'git_status_porcelain', 'script_sha256', 'normalize_sha256')
    if any(first.get(k) != second.get(k) for k in common):
        raise ValueError('Run configurations differ beyond input group size')
    if first.get('split') != 'dev' or first.get('offset') != 0 or first.get('count') != 200:
        raise ValueError('Only the fixed first 200 dev rows are valid')
    if first.get('input_group_size') != 1 or second.get('input_group_size') != 16:
        raise ValueError('Expected input group sizes 1 and 16')
    if first.get('git_status_porcelain') != '' or not first.get('git_commit'):
        raise ValueError('Runs require a clean committed checkout')
    if any((x['id'], x['reference']) != (y['id'], y['reference']) for x, y in zip(a, b)):
        raise ValueError('IDs or references do not match in order')
    raw = sum(x['prediction'] != y['prediction'] for x, y in zip(a, b))
    normalized = sum(x['prediction_normalized'] != y['prediction_normalized'] for x, y in zip(a, b))
    worst = max(raw, normalized)
    ctc = first['batch_size'] == second['batch_size'] == 1
    result = {'model': first['model'], 'rows': len(a), 'input_groups_compared': [1, 16],
              'effective_model_batch_sizes': [first['batch_size'], second['batch_size']],
              'mode': 'individual unpadded full-clip CTC in both runs; native batch 16 not tested' if ctc else 'actual GPU batches 1 and 16',
              'different_raw': raw, 'different_v02': normalized,
              'criterion': '0 differences: pass; 1-3: review; 4 or more: not passed',
              'status': 'pass' if worst == 0 else ('review' if worst <= 3 else 'not_passed'),
              'git_commit': first['git_commit'],
              'prediction_sha256': [hashlib.sha256((p / 'predictions.jsonl').read_bytes()).hexdigest() for p in (args.one, args.sixteen)]}
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
