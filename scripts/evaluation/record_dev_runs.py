"""Append aggregate dev-run provenance to experiments.csv without transcripts."""
import argparse
import csv
from datetime import date
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True, help='Directory with model/group config and metrics')
    p.add_argument('--csv', type=Path, default=ROOT / 'results/experiments.csv')
    args = p.parse_args()
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        existing = list(reader)
    existing_ids = {r['run_id'] for r in existing}
    additions = []
    for model in ('small', 'medium', 'ctc'):
        for group in (1, 16):
            name = f'{model}-input{group}'
            folder = args.runs / name
            config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
            metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
            if config['split'] != 'dev' or config['count'] != 200 or config['input_group_size'] != group:
                raise ValueError(f'Unexpected run configuration: {name}')
            run_id = f'E1-dev200-{name}-{date.today():%Y%m%d}'
            if run_id in existing_ids: raise ValueError(f'Duplicate run ID: {run_id}')
            try: config_path = (folder / 'config.json').resolve().relative_to(ROOT).as_posix()
            except ValueError: config_path = str(folder / 'config.json')
            values = ' '.join(f'{key} {metrics[key]:.10f}' for key in ('wer_raw', 'cer_raw', 'wer_v02', 'cer_v02'))
            additions.append({'run_id': run_id, 'date': date.today().isoformat(), 'commit': config['git_commit'],
                              'exp': 'E1-dev-check', 'config': config_path, 'data': 'VietMed-dev first 200',
                              'seed': '', 'normalize_version': config['normalization_version'],
                              'dev_result': values, 'test_result': '',
                              'notes': f'model={model}; input_group_size={group}; effective_model_batch={config["batch_size"]}; '
                                       f'rtf_inference={metrics["rtf_inference"]:.8f}; predictions_sha256={metrics["predictions_sha256"]}; '
                                       'predictions outside repo'})
    with args.csv.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(existing); writer.writerows(additions)
    print(f'Added {len(additions)} dev rows to {args.csv}')

if __name__ == '__main__':
    main()
