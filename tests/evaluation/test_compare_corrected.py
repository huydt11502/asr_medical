import json
import csv
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.evaluation.compare_corrected import calculate, load
from scripts.evaluation.analyze_vietmed import validate_config
from scripts.evaluation.import_corrected import expected_files, validate_export


def test_calculate_uses_corpus_error_counts():
    rows = [
        {'reference': 'one two', 'prediction': 'one three', 'reference_normalized': 'one two', 'prediction_normalized': 'one three'},
        {'reference': 'a', 'prediction': 'a', 'reference_normalized': 'a', 'prediction_normalized': 'a'},
    ]
    scores = calculate(rows)
    assert scores['wer_v02'] == pytest.approx(1 / 3)
    assert scores['wer_raw'] == pytest.approx(1 / 3)


def test_load_rejects_duplicate_ids(tmp_path):
    row = json.dumps({'id': 'same'})
    (tmp_path / 'predictions.jsonl').write_text(row + '\n' + row + '\n', encoding='utf8')
    with pytest.raises(ValueError, match='Duplicate'):
        load(tmp_path)


def test_corrected_ctc_config_requires_effective_batch_one(tmp_path):
    config = {'model': 'nguyenvulebinh/wav2vec2-base-vi-vlsp2020',
              'dataset_revision': '3cec171fa8653db0549783a47268f8680014df84',
              'split': 'test', 'batch_size': 1, 'normalization_version': 'v0.2'}
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config), encoding='utf8')
    validate_config(path, 'wav2vec2', ctc_batch_size=1)
    with pytest.raises(ValueError):
        validate_config(path, 'wav2vec2')


def test_record_full_runs_requires_six_clean_configs_and_rejects_duplicates(tmp_path):
    runs = tmp_path / 'runs'
    journal = tmp_path / 'experiments.csv'
    fields = ['run_id', 'date', 'commit', 'exp', 'config', 'data', 'seed', 'normalize_version', 'dev_result', 'test_result', 'notes']
    with journal.open('w', newline='', encoding='utf8') as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
    for dataset in ('vietmed', 'vimd'):
        for model in ('small', 'medium', 'ctc'):
            name = 'wav2vec2' if dataset == 'vietmed' and model == 'ctc' else model
            path = runs / dataset / name
            path.mkdir(parents=True)
            config = {'split': 'test', 'count': 3437 if dataset == 'vietmed' else 1116,
                      'batch_size': 1 if model == 'ctc' else 4, 'git_commit': 'abc',
                      'git_status_porcelain': '', 'normalization_version': 'v0.2'}
            metric = {'wer_raw': 0.2, 'cer_raw': 0.1, 'wer_v02': 0.15, 'cer_v02': 0.08}
            value = {'rtf_inference': 0.02, 'rtf_pipeline': 0.03, 'predictions_sha256': 'hash'}
            value.update({'overall': metric} if dataset == 'vimd' else metric)
            (path / 'config.json').write_text(json.dumps(config), encoding='utf8')
            (path / 'metrics.json').write_text(json.dumps(value), encoding='utf8')
    script = Path(__file__).resolve().parents[2] / 'scripts/evaluation/record_full_runs.py'
    cmd = [sys.executable, str(script), '--runs', str(runs), '--csv', str(journal), '--run-date', '2027-01-01',
           '--config-prefix', 'results/runs/E1-corrected-20270101']
    subprocess.run(cmd, check=True, capture_output=True)
    with journal.open(encoding='utf8', newline='') as f: rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert all(r['commit'] == 'abc' and r['config'].startswith('results/runs/') for r in rows)
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_export_allowlist_has_no_audio_or_per_utterance_files(tmp_path):
    paths = expected_files()
    assert len(paths) == 24
    assert all(p.suffix in ('.json', '.csv') for p in paths)
    assert all('prediction' not in p.name and 'audio' not in p.name for p in paths)
    with pytest.raises(ValueError, match='not complete'):
        validate_export(tmp_path)


def test_export_and_validate_completed_aggregate_results(tmp_path):
    runs, analysis = tmp_path / 'runs', tmp_path / 'analysis'
    analysis.mkdir()
    commit = 'synthetic-commit'
    (analysis / 'completion.json').write_text(json.dumps({'status': 'complete', 'run_commit': commit}), encoding='utf8')
    preflight = tmp_path / 'preflight.json'
    preflight.write_text(json.dumps({'status': 'completed', 'duration_seconds': 50.0, 'git_commit': commit}), encoding='utf8')
    for dataset in ('vietmed', 'vimd'):
        for model in ('small', 'medium', 'ctc'):
            name = 'wav2vec2' if dataset == 'vietmed' and model == 'ctc' else model
            folder = runs / dataset / name; folder.mkdir(parents=True)
            config = {'split': 'test', 'count': 3437 if dataset == 'vietmed' else 1116,
                      'batch_size': 1 if model == 'ctc' else 4, 'git_commit': commit,
                      'git_status_porcelain': '', 'normalization_version': 'v0.2'}
            score = {'wer_raw': 0.2, 'cer_raw': 0.1, 'wer_v02': 0.15, 'cer_v02': 0.08}
            metrics = {'rtf_inference': 0.02, 'rtf_pipeline': 0.03, 'predictions_sha256': 'hash'}
            metrics.update({'overall': score} if dataset == 'vimd' else score)
            (folder / 'config.json').write_text(json.dumps(config), encoding='utf8')
            (folder / 'metrics.json').write_text(json.dumps(metrics), encoding='utf8')
        with (analysis / f'{dataset}_before_after.csv').open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model', 'rows']); writer.writeheader()
            writer.writerows({'model': model, 'rows': 3437 if dataset == 'vietmed' else 1116} for model in ('small', 'medium', 'ctc'))
    for relative in ('vietmed_summary/tables/paired_small_medium.csv', 'vietmed_summary/tables/edit_counts.csv',
                     'vietmed_summary/tables/screening_counts.csv', 'group_summary/vietmed_by_group.csv'):
        path = analysis / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('field\n0\n', encoding='utf8')
    for relative in ('vietmed_summary/metadata/analysis.json', 'group_summary/analysis.json'):
        path = analysis / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('{}', encoding='utf8')
    for relative, vimd in [('vietmed_summary/tables/confidence_intervals.csv', False), ('group_summary/vimd_confidence_intervals.csv', True)]:
        path = analysis / relative; path.parent.mkdir(parents=True, exist_ok=True)
        fields = ['model', 'normalization', 'unit'] + (['scope'] if vimd else [])
        with path.open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for model in ('small', 'medium', 'wav2vec2'):
                for unit in ('word', 'character'):
                    row = {'model': model, 'normalization': 'v0.2', 'unit': unit}
                    if vimd: row['scope'] = 'overall'
                    writer.writerow(row)
    output = tmp_path / 'export'
    journal = tmp_path / 'experiments.csv'
    fields = ['run_id', 'date', 'commit', 'exp', 'config', 'data', 'seed', 'normalize_version', 'dev_result', 'test_result', 'notes']
    with journal.open('w', encoding='utf8', newline='') as f: csv.DictWriter(f, fieldnames=fields).writeheader()
    script = Path(__file__).resolve().parents[2] / 'scripts/evaluation/export_corrected.py'
    subprocess.run([sys.executable, str(script), '--runs', str(runs), '--analysis', str(analysis), '--preflight', str(preflight),
                    '--output', str(output), '--run-date', '2027-01-01', '--journal-source', str(journal)], check=True, capture_output=True)
    validated, metadata = validate_export(output)
    assert metadata['run_commit'] == commit
    assert len(list(validated.rglob('*.json'))) + len(list(validated.rglob('*.csv'))) == 24


def test_comparison_checks_frozen_ids_references_and_rates(tmp_path):
    predictions = []
    for index in range(3437):
        predictions.append({'id': str(index), 'reference': 'one two', 'prediction': 'one three',
                            'reference_normalized': 'one two', 'prediction_normalized': 'one three'})
    content = ''.join(json.dumps(r) + '\n' for r in predictions).encode('utf8')
    import hashlib
    digest = hashlib.sha256(content).hexdigest()
    script = Path(__file__).resolve().parents[2] / 'scripts/evaluation/compare_corrected.py'
    output = tmp_path / 'comparison.csv'
    cmd = [sys.executable, str(script), '--dataset', 'vietmed', '--output', str(output)]
    for model in ('small', 'medium', 'ctc'):
        for side in ('old', 'new'):
            folder = tmp_path / side / model; folder.mkdir(parents=True)
            (folder / 'predictions.jsonl').write_bytes(content)
            config = {'model': model, 'model_revision': 'pinned-model', 'dataset_revision': 'pinned-data',
                      'normalization_version': 'v0.2', 'git_commit': 'commit', 'git_status_porcelain': '', 'batch_size': 1}
            (folder / 'config.json').write_text(json.dumps(config), encoding='utf8')
            metrics = {'wer_raw': .5, 'wer_v02': .5, 'cer_raw': 4 / 7, 'cer_v02': 4 / 7,
                       'rtf_inference': .02, 'rtf_pipeline': .03, 'elapsed_seconds': 1, 'predictions_sha256': digest}
            (folder / 'metrics.json').write_text(json.dumps(metrics), encoding='utf8')
            cmd += [f'--{side}-{model}', str(folder)]
    subprocess.run(cmd, check=True, capture_output=True)
    with output.open(encoding='utf8', newline='') as f: rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert all(int(r['different_v02']) == 0 and float(r['delta_wer_v02_percentage_points']) == 0 for r in rows)
