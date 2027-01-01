"""Record six completed corrected E1 runs using only configs and aggregate metrics."""
import argparse
import csv
from datetime import date
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--csv', type=Path, default=ROOT / 'results/experiments.csv')
    p.add_argument('--run-date', required=True, help='Actual start date, YYYY-MM-DD')
    p.add_argument('--config-prefix', type=Path, help='Repo-relative destination for the copied safe configs')
    args = p.parse_args()
    date.fromisoformat(args.run_date)
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f); fields = reader.fieldnames; existing = list(reader)
    known = {row['run_id'] for row in existing}
    entries = []
    for dataset in ('vietmed', 'vimd'):
        for model in ('small', 'medium', 'ctc'):
            folder_name = 'wav2vec2' if dataset == 'vietmed' and model == 'ctc' else model
            folder = args.runs / dataset / folder_name
            config = json.loads((folder / 'config.json').read_text(encoding='utf8'))
            metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf8'))
            values = metrics.get('overall', metrics)
            expected = 3437 if dataset == 'vietmed' else 1116
            batch = 1 if model == 'ctc' else 4
            if config.get('split') != 'test' or config.get('count') != expected or config.get('batch_size') != batch:
                raise ValueError(f'Unexpected {dataset} {model} configuration')
            if not config.get('git_commit') or config.get('git_status_porcelain') != '':
                raise ValueError(f'Unclean or missing provenance: {dataset} {model}')
            run_id = f'E1-corrected-{dataset}-{model}-{args.run_date.replace("-", "")}'
            if run_id in known: raise ValueError(f'Duplicate run ID: {run_id}')
            if args.config_prefix:
                if args.config_prefix.is_absolute() or '..' in args.config_prefix.parts:
                    raise ValueError('config-prefix must be a repository-relative path')
                config_path = (args.config_prefix / dataset / folder_name / 'config.json').as_posix()
            else:
                try: config_path = (folder / 'config.json').resolve().relative_to(ROOT).as_posix()
                except ValueError: config_path = str(folder / 'config.json')
            metric_text = ' '.join(f'{key} {values[key]:.10f}' for key in ('wer_raw', 'cer_raw', 'wer_v02', 'cer_v02'))
            notes = (f'model={model}; batch={batch}; rtf_inference={metrics["rtf_inference"]:.8f}; '
                     f'rtf_pipeline={metrics["rtf_pipeline"]:.8f}; '
                     f'predictions_sha256={metrics["predictions_sha256"]}; predictions outside repo')
            entries.append({'run_id': run_id, 'date': args.run_date, 'commit': config['git_commit'], 'exp': 'E1',
                            'config': config_path, 'data': f'{dataset} test {expected}', 'seed': '',
                            'normalize_version': config['normalization_version'], 'dev_result': '',
                            'test_result': metric_text, 'notes': notes})
    with args.csv.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(existing); writer.writerows(entries)
    print(f'Added {len(entries)} corrected E1 run records')

if __name__ == '__main__':
    main()
