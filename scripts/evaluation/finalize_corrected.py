"""Calculate corrected E1 intervals and before/after tables after six completed runs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / 'scripts/evaluation'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True, help='Corrected run root with vietmed and vimd directories')
    p.add_argument('--old-vietmed', type=Path, required=True, help='Directory containing historical VietMed runs')
    p.add_argument('--old-vimd', type=Path, required=True, help='Directory containing historical ViMD model outputs')
    p.add_argument('--output', type=Path, required=True, help='New output directory outside the repository')
    args = p.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(ROOT):
        p.error('Use a new output directory outside the repository')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    if status: raise RuntimeError('Analysis must start from a clean committed checkout')
    expected_git = None
    for dataset in ('vietmed', 'vimd'):
        for model in ('small', 'medium', 'ctc'):
            name = 'wav2vec2' if dataset == 'vietmed' and model == 'ctc' else model
            folder = args.runs / dataset / name
            config = json.loads((folder / 'config.json').read_text(encoding='utf8'))
            metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf8'))
            count = 3437 if dataset == 'vietmed' else 1116
            if config.get('count') != count or config.get('split') != 'test' or config.get('git_status_porcelain') != '':
                raise ValueError(f'Incomplete or unclean run: {dataset} {model}')
            if config.get('batch_size') != (1 if model == 'ctc' else 4):
                raise ValueError(f'Unexpected effective batch size: {dataset} {model}')
            if expected_git is None: expected_git = config.get('git_commit')
            if not expected_git or config.get('git_commit') != expected_git:
                raise ValueError('Run commits do not match')
            if hashlib.sha256((folder / 'predictions.jsonl').read_bytes()).hexdigest() != metrics.get('predictions_sha256'):
                raise ValueError(f'Prediction hash mismatch: {dataset} {model}')
    args.output.mkdir(parents=True, exist_ok=False)
    py = sys.executable
    def run(name, *values):
        print('RUN', name, flush=True)
        subprocess.run([py, str(EVAL / name), *map(str, values)], cwd=ROOT, check=True)
    run('analyze_vietmed.py', '--input-root', args.runs / 'vietmed', '--ctc-batch-size', 1,
        '--summary-dir', args.output / 'vietmed_summary', '--private-dir', args.output / 'private_vietmed')
    run('group_metrics.py', '--vietmed', args.runs / 'vietmed', '--vimd', args.runs / 'vimd',
        '--vimd-metrics-root', args.runs / 'vimd', '--output', args.output / 'group_summary')
    for dataset in ('vietmed', 'vimd'):
        old = ({'small': args.old_vietmed / 'r2_v02_full_vietmed_small_01',
                'medium': args.old_vietmed / 'r2_v02_full_vietmed_medium_merged',
                'ctc': args.old_vietmed / 'r2_v02_full_vietmed_ctc_01'} if dataset == 'vietmed' else
               {model: args.old_vimd / model for model in ('small', 'medium', 'ctc')})
        new = {model: args.runs / dataset / ('wav2vec2' if dataset == 'vietmed' and model == 'ctc' else model)
               for model in ('small', 'medium', 'ctc')}
        cmd = ['--dataset', dataset, '--output', args.output / f'{dataset}_before_after.csv']
        for model in ('small', 'medium', 'ctc'): cmd += [f'--old-{model}', old[model], f'--new-{model}', new[model]]
        run('compare_corrected.py', *cmd)
    meta = {'status': 'complete', 'run_commit': expected_git, 'analysis_commit': commit,
            'analysis_git_status_porcelain': status, 'seed': 20261225, 'iterations': 10000,
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'private_review_files': 'private_vietmed/ contains transcripts and must not be added to Git'}
    (args.output / 'completion.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf8')
    print('ALL CORRECTED ANALYSES COMPLETE', flush=True)

if __name__ == '__main__':
    main()
