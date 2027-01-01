"""Export only aggregate corrected E1 results and a completed experiment log."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--analysis', type=Path, required=True)
    p.add_argument('--preflight', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run-date', required=True)
    p.add_argument('--journal-source', type=Path, default=ROOT / 'results/experiments.csv')
    args = p.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(ROOT):
        p.error('Use a new output directory outside the repository')
    completion = json.loads((args.analysis / 'completion.json').read_text(encoding='utf8'))
    memory = json.loads(args.preflight.read_text(encoding='utf8'))
    if completion.get('status') != 'complete' or memory.get('status') != 'completed' or memory.get('duration_seconds') != 50.0:
        raise ValueError('Analysis or 50-second dev preflight is incomplete')
    if memory.get('git_commit') != completion.get('run_commit'):
        raise ValueError('Preflight and inference used different commits')
    output_runs = args.output / 'results/runs/E1-corrected-20270101'
    for dataset in ('vietmed', 'vimd'):
        for model in ('small', 'medium', 'ctc'):
            name = 'wav2vec2' if dataset == 'vietmed' and model == 'ctc' else model
            for filename in ('config.json', 'metrics.json'):
                source = args.runs / dataset / name / filename
                target = output_runs / dataset / name / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
    files = ['completion.json', 'vietmed_before_after.csv', 'vimd_before_after.csv',
             'vietmed_summary/tables/confidence_intervals.csv',
             'vietmed_summary/tables/paired_small_medium.csv',
             'vietmed_summary/tables/edit_counts.csv',
             'vietmed_summary/tables/screening_counts.csv',
             'vietmed_summary/metadata/analysis.json',
             'group_summary/vietmed_by_group.csv',
             'group_summary/vimd_confidence_intervals.csv',
             'group_summary/analysis.json']
    for name in files:
        target = output_runs / 'analysis' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.analysis / name, target)
    shutil.copyfile(args.preflight, output_runs / 'ctc_memory_50s.json')
    journal = args.output / 'results/experiments.csv'
    journal.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.journal_source, journal)
    subprocess.run([sys.executable, str(ROOT / 'scripts/evaluation/record_full_runs.py'),
                    '--runs', str(output_runs), '--csv', str(journal), '--run-date', args.run_date,
                    '--config-prefix', 'results/runs/E1-corrected-20270101'], cwd=ROOT, check=True)
    (args.output / 'EXPORT_COMPLETE').write_text('aggregate files only; no predictions or audio\n', encoding='utf8')
    print(f'Aggregate-only export ready: {args.output}', flush=True)

if __name__ == '__main__':
    main()
