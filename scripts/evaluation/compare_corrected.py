"""Compare frozen pre-fix and corrected predictions without exporting transcripts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import jiwer


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def load(directory):
    path = directory / 'predictions.jsonl'
    rows = [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
    result = {r['id']: r for r in rows}
    if len(result) != len(rows): raise ValueError(f'Duplicate IDs: {directory}')
    return result, path


def calculate(rows):
    raw_ref = [r['reference'] for r in rows]
    raw_hyp = [r['prediction'] for r in rows]
    ref = [r['reference_normalized'] for r in rows]
    hyp = [r['prediction_normalized'] for r in rows]
    return {'wer_raw': jiwer.wer(raw_ref, raw_hyp), 'cer_raw': jiwer.cer(raw_ref, raw_hyp),
            'wer_v02': jiwer.wer(ref, hyp), 'cer_v02': jiwer.cer(ref, hyp)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['vietmed', 'vimd'], required=True)
    for model in ('small', 'medium', 'ctc'):
        p.add_argument(f'--old-{model}', type=Path, required=True)
        p.add_argument(f'--new-{model}', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    expected = 3437 if args.dataset == 'vietmed' else 1116
    output = []
    for model in ('small', 'medium', 'ctc'):
        old_dir, new_dir = getattr(args, f'old_{model}'), getattr(args, f'new_{model}')
        old, old_path = load(old_dir)
        new, new_path = load(new_dir)
        if len(old) != expected or set(old) != set(new): raise ValueError(f'ID coverage mismatch: {model}')
        keys = sorted(old)
        if any((old[k]['reference'], old[k]['reference_normalized']) !=
               (new[k]['reference'], new[k]['reference_normalized']) for k in keys):
            raise ValueError(f'Reference mismatch: {model}')
        old_rows, new_rows = [old[k] for k in keys], [new[k] for k in keys]
        old_rates, new_rates = calculate(old_rows), calculate(new_rows)
        old_metrics = json.loads((old_dir / 'metrics.json').read_text(encoding='utf8'))
        new_metrics = json.loads((new_dir / 'metrics.json').read_text(encoding='utf8'))
        old_config = json.loads((old_dir / 'config.json').read_text(encoding='utf8'))
        config = json.loads((new_dir / 'config.json').read_text(encoding='utf8'))
        parts = old_config.get('part_configs', [old_config])
        for part in parts:
            for key in ('model', 'model_revision', 'dataset_revision', 'normalization_version'):
                if part.get(key) != config.get(key):
                    raise ValueError(f'Historical and corrected {key} differ: {model}')
        old_saved = old_metrics.get('overall', old_metrics)
        new_saved = new_metrics.get('overall', new_metrics)
        for key in old_rates:
            if abs(old_rates[key] - old_saved[key]) > 1e-12 or abs(new_rates[key] - new_saved[key]) > 1e-12:
                raise ValueError(f'Calculated {key} does not match saved metrics: {model}')
        old_hash, new_hash = digest(old_path), digest(new_path)
        if new_metrics.get('predictions_sha256') != new_hash:
            raise ValueError(f'New prediction hash mismatch: {model}')
        if not config.get('git_commit') or config.get('git_status_porcelain') != '':
            raise ValueError(f'New run lacks clean Git provenance: {model}')
        row = {'dataset': args.dataset, 'model': model, 'rows': len(keys),
               'different_raw': sum(old[k]['prediction'] != new[k]['prediction'] for k in keys),
               'different_v02': sum(old[k]['prediction_normalized'] != new[k]['prediction_normalized'] for k in keys)}
        for key in old_rates:
            row['old_' + key] = old_rates[key]; row['new_' + key] = new_rates[key]
            row['delta_' + key + '_percentage_points'] = 100 * (new_rates[key] - old_rates[key])
        row.update({'old_rtf_inference': old_metrics.get('rtf_inference'),
                    'new_rtf_inference': new_metrics['rtf_inference'],
                    'new_rtf_pipeline': new_metrics['rtf_pipeline'],
                    'new_elapsed_seconds': new_metrics['elapsed_seconds'],
                    'new_effective_batch_size': config['batch_size'], 'new_git_commit': config['git_commit'],
                    'old_predictions_sha256': old_hash, 'new_predictions_sha256': new_hash})
        output.append(row)
    with args.output.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0])); writer.writeheader(); writer.writerows(output)
    print(f'Validated and compared {args.dataset}: {expected} IDs per model', flush=True)

if __name__ == '__main__':
    main()
