"""Import validated aggregate-only E1 output without overwriting user files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
RUN = Path('results/runs/E1-corrected-20270101')
MODELS = ('small', 'medium', 'ctc')


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_files():
    files = {Path('ctc_memory_50s.json')}
    for dataset in ('vietmed', 'vimd'):
        for model in MODELS:
            name = 'wav2vec2' if dataset == 'vietmed' and model == 'ctc' else model
            files.update(Path(dataset) / name / f for f in ('config.json', 'metrics.json'))
    names = ['completion.json', 'vietmed_before_after.csv', 'vimd_before_after.csv',
             'vietmed_summary/tables/confidence_intervals.csv', 'vietmed_summary/tables/paired_small_medium.csv',
             'vietmed_summary/tables/edit_counts.csv', 'vietmed_summary/tables/screening_counts.csv',
             'vietmed_summary/metadata/analysis.json', 'group_summary/vietmed_by_group.csv',
             'group_summary/vimd_confidence_intervals.csv', 'group_summary/analysis.json']
    files.update(Path('analysis') / name for name in names)
    return files


def read_csv(path):
    with path.open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def validate_export(export):
    if not (export / 'EXPORT_COMPLETE').is_file(): raise ValueError('Export is not complete')
    source = export / RUN
    actual = {p.relative_to(source) for p in source.rglob('*') if p.is_file()}
    if actual != expected_files():
        raise ValueError(f'Unexpected or missing export files: {sorted(map(str, actual ^ expected_files()))}')
    completion = json.loads((source / 'analysis/completion.json').read_text(encoding='utf8'))
    preflight = json.loads((source / 'ctc_memory_50s.json').read_text(encoding='utf8'))
    if completion.get('status') != 'complete' or preflight.get('status') != 'completed' or preflight.get('duration_seconds') != 50:
        raise ValueError('Missing successful preflight or complete analysis')
    if preflight.get('git_commit') != completion.get('run_commit'):
        raise ValueError('Preflight and inference used different commits')
    for dataset in ('vietmed', 'vimd'):
        for model in MODELS:
            name = 'wav2vec2' if dataset == 'vietmed' and model == 'ctc' else model
            folder = source / dataset / name
            config = json.loads((folder / 'config.json').read_text(encoding='utf8'))
            metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf8'))
            expected = 3437 if dataset == 'vietmed' else 1116
            if config.get('count') != expected or config.get('git_commit') != completion.get('run_commit') or config.get('git_status_porcelain') != '':
                raise ValueError(f'Invalid run configuration: {dataset} {model}')
            if config.get('batch_size') != (1 if model == 'ctc' else 4) or not metrics.get('predictions_sha256'):
                raise ValueError(f'Invalid batch or missing prediction hash: {dataset} {model}')
        _, comparison = read_csv(source / 'analysis' / f'{dataset}_before_after.csv')
        if len(comparison) != 3 or {r['model'] for r in comparison} != set(MODELS):
            raise ValueError(f'Invalid comparison table: {dataset}')
        for row in comparison:
            if int(row['rows']) != (3437 if dataset == 'vietmed' else 1116):
                raise ValueError(f'Incomplete comparison: {dataset}')
    _, vc = read_csv(source / 'analysis/vietmed_summary/tables/confidence_intervals.csv')
    _, ic = read_csv(source / 'analysis/group_summary/vimd_confidence_intervals.csv')
    for model in ('small', 'medium', 'wav2vec2'):
        for unit in ('word', 'character'):
            if not any(r['model'] == model and r['unit'] == unit and r['normalization'] == 'v0.2' for r in vc):
                raise ValueError('Missing VietMed confidence interval')
            if not any(r['model'] == model and r['scope'] == 'overall' and r['unit'] == unit and r['normalization'] == 'v0.2' for r in ic):
                raise ValueError('Missing ViMD confidence interval')
    return source, completion


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', type=Path, required=True, help='Local copy of aggregate-only server export')
    args = p.parse_args()
    source, completion = validate_export(args.export)
    dest = ROOT / RUN
    # Check every destination before writing; an existing preflight must be byte-identical.
    for relative in expected_files():
        old = dest / relative
        if old.exists() and sha(old) != sha(source / relative):
            raise FileExistsError(f'Existing result differs: {old}')
    local_journal = ROOT / 'results/experiments.csv'
    fields, existing = read_csv(local_journal)
    imported_fields, incoming = read_csv(args.export / 'results/experiments.csv')
    if fields != imported_fields: raise ValueError('Experiment journal columns differ')
    new_rows = [r for r in incoming if r['run_id'].startswith('E1-corrected-')]
    if len(new_rows) != 6: raise ValueError('Expected six corrected run records')
    existing_map = {r['run_id']: r for r in existing}
    for row in new_rows:
        if row['run_id'] in existing_map and existing_map[row['run_id']] != row:
            raise ValueError(f'Existing experiment record differs: {row["run_id"]}')
    for relative in expected_files():
        target = dest / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target)
    additions = [r for r in new_rows if r['run_id'] not in existing_map]
    if additions:
        with local_journal.open('a', encoding='utf8', newline='') as f:
            csv.DictWriter(f, fieldnames=fields).writerows(additions)
    print(f'Imported aggregate files; added {len(additions)} experiment rows; run commit {completion["run_commit"]}')

if __name__ == '__main__':
    main()
