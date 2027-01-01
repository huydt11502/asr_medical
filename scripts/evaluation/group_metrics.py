"""Summarize saved VietMed groups and ViMD speaker-bootstrap intervals."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from thesis_asr.metrics.analysis import counts, percentile_interval, rate
from thesis_asr.text.normalize_v02 import normalize_v02

MODELS = ('small', 'medium', 'wav2vec2')
VARIANTS = (('raw', 'word'), ('raw', 'character'), ('v0.2', 'word'), ('v0.2', 'character'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_set(root, model, vimd=False):
    name = 'ctc' if vimd and model == 'wav2vec2' else model
    path = root / name / 'predictions.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    fields = ('id', 'speaker', 'reference', 'prediction', 'reference_normalized', 'prediction_normalized', 'region' if vimd else 'accent', 'region' if vimd else 'recording_condition')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate IDs: {path}')
    for r in rows:
        if any(not isinstance(r.get(f), str) or not r[f].strip() for f in fields if f not in ('prediction', 'prediction_normalized')):
            raise ValueError(f'Missing field in {path}')
        if r.get('normalization_version') != 'v0.2' or normalize_v02(r['reference']) != r['reference_normalized'] or normalize_v02(r['prediction']) != r['prediction_normalized']:
            raise ValueError(f'Inconsistent normalization: {path}')
    return rows, path

def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def errors(row, variant, unit):
    ref = row['reference_normalized'] if variant == 'v0.2' else row['reference']
    hyp = row['prediction_normalized'] if variant == 'v0.2' else row['prediction']
    return counts(ref, hyp, unit)

def validate_sets(data, size, fields):
    reference = [tuple(r[f] for f in fields) for r in data[MODELS[0]]]
    if len(reference) != size:
        raise ValueError(f'Expected {size} rows, found {len(reference)}')
    for model in MODELS[1:]:
        if [tuple(r[f] for f in fields) for r in data[model]] != reference:
            raise ValueError(f'{model}: ID, reference, metadata, or ordering differs')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vietmed', type=Path, default=ROOT / 'results/local/batch4')
    p.add_argument('--vimd', type=Path, default=ROOT / 'results/local/E1-vimd-v02-batch4-20261228')
    p.add_argument('--vimd-metrics-root', type=Path, default=ROOT / 'results/runs/E1-vimd-v02-batch4-20261228',
                   help='Directory containing the matching saved ViMD metrics')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=10000)
    p.add_argument('--seed', type=int, default=20261225)
    args = p.parse_args()
    if args.iterations < 1000 or args.output.exists():
        p.error('Use at least 1,000 iterations and a new output directory')
    data, vimd, inputs = {}, {}, {}
    for model in MODELS:
        data[model], path = read_set(args.vietmed, model)
        inputs[f'vietmed_{model}'] = digest(path)
        vimd[model], path = read_set(args.vimd, model, vimd=True)
        inputs[f'vimd_{model}'] = digest(path)
    validate_sets(data, 3437, ('id', 'speaker', 'reference', 'accent', 'recording_condition'))
    validate_sets(vimd, 1116, ('id', 'speaker', 'reference', 'region'))
    ids_path = ROOT / 'results/tables/vimd_test_balanced_ids.csv'
    with ids_path.open(encoding='utf-8-sig', newline='') as f:
        expected = {r['id']: r['region'] for r in csv.DictReader(f)}
    if {r['id']: r['region'] for r in vimd['small']} != expected or len({r['speaker'] for r in vimd['small']}) != 1116:
        raise ValueError('ViMD subset IDs, regions, or unique-speaker count differ')

    group_rows = []
    for model, rows in data.items():
        groups = defaultdict(list)
        for r in rows:
            for kind, field in (('accent', 'accent'), ('recording_condition', 'recording_condition')):
                groups[(kind, r[field])].append(r)
        for (kind, label), group in sorted(groups.items()):
            record = {'model': model, 'group_type': kind, 'group': label, 'utterances': len(group), 'speakers': len({r['speaker'] for r in group})}
            for variant, unit in VARIANTS:
                total = Counter()
                for r in group:
                    total.update(errors(r, variant, unit))
                record[f'{unit}_{variant}_rate'] = rate(total)
                record[f'{unit}_{variant}_reference_units'] = total['reference_units']
            group_rows.append(record)
        print('VietMed groups:', model, flush=True)

    # Generate the same resamples for all models and metrics within each scope.
    bootstrap_rows = []
    scopes = ('overall', 'North', 'Central', 'South')
    for scope in scopes:
        ids = sorted(r['speaker'] for r in vimd['small'] if scope == 'overall' or r['region'] == scope)
        rng = np.random.default_rng(args.seed)
        # A fixed index matrix ensures paired resamples across the three models.
        indices = rng.integers(0, len(ids), size=(args.iterations, len(ids)), dtype=np.int32)
        for model, rows in vimd.items():
            by_speaker = {r['speaker']: r for r in rows if scope == 'overall' or r['region'] == scope}
            metric_path = args.vimd_metrics_root / ('ctc' if model == 'wav2vec2' else model) / 'metrics.json'
            metrics = json.loads(metric_path.read_text(encoding='utf-8'))
            saved = metrics['overall'] if scope == 'overall' else metrics['by_region'][scope]
            for variant, unit in VARIANTS:
                matrix = []
                for speaker in ids:
                    e = errors(by_speaker[speaker], variant, unit)
                    matrix.append((e['substitutions'] + e['deletions'] + e['insertions'], e['reference_units']))
                arr = np.asarray(matrix, dtype=np.int64)
                point = float(arr[:, 0].sum() / arr[:, 1].sum())
                key = ('wer' if unit == 'word' else 'cer') + ('_raw' if variant == 'raw' else '_v02')
                if abs(point - saved[key]) > 1e-12:
                    raise ValueError(f'Saved ViMD {model} {scope} {key} differs')
                samples = np.empty(args.iterations)
                for start in range(0, args.iterations, 200):
                    sums = arr[indices[start:start + 200]].sum(axis=1)
                    if np.any(sums[:, 1] == 0):
                        raise ValueError('Bootstrap sample has no reference units')
                    samples[start:start + 200] = sums[:, 0] / sums[:, 1]
                low, high = percentile_interval(samples)
                bootstrap_rows.append({'model': model, 'scope': scope, 'normalization': variant, 'unit': unit,
                                       'point_estimate': point, 'ci95_lower': low, 'ci95_upper': high,
                                       'speakers': len(ids), 'utterances': len(ids), 'reference_units': int(arr[:, 1].sum())})
        print('ViMD bootstrap:', scope, flush=True)

    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / 'vietmed_by_group.csv', group_rows)
    write_table(args.output / 'vimd_confidence_intervals.csv', bootstrap_rows)
    metadata = {'bootstrap_unit': 'speaker ID sampled with replacement within scope', 'iterations': args.iterations,
                'seed': args.seed, 'interval': '95% percentile', 'paired_resamples_across_models': True,
                'vimd_selection_sha256': digest(ids_path), 'input_prediction_sha256': inputs,
                'source_sha256': digest(Path(__file__)), 'normalizer_sha256': digest(ROOT / 'src/thesis_asr/text/normalize_v02.py'),
                'counts_module_sha256': digest(ROOT / 'src/thesis_asr/metrics/analysis.py'),
                'versions': {'python': sys.version.split()[0], 'jiwer': version('jiwer'), 'numpy': np.__version__},
                'limitations': ['Groups with one speaker are descriptive only; accent and recording condition can be confounded.',
                                'ViMD subset is balanced by utterances and speakers, not necessarily duration or provinces.',
                                'The VietMed batch-4 medium inference RTF is unavailable from the interrupted run.']}
    (args.output / 'analysis.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

if __name__ == '__main__':
    main()
