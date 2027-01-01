"""Write a compact report from already validated aggregate E1 outputs."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results/runs/E1-corrected-20270101'


def csv_rows(path):
    with path.open(encoding='utf8', newline='') as f: return list(csv.DictReader(f))


def pct(value): return f'{100 * float(value):.2f}%'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'docs/week_3/e1_corrected.md')
    args = p.parse_args()
    if args.output.exists(): p.error('Output already exists')
    completion = json.loads((RUN / 'analysis/completion.json').read_text(encoding='utf8'))
    memory = json.loads((RUN / 'ctc_memory_50s.json').read_text(encoding='utf8'))
    if completion.get('status') != 'complete' or memory.get('git_commit') != completion.get('run_commit'):
        raise ValueError('Missing verified analysis or mismatched preflight')
    ci_vietmed = csv_rows(RUN / 'analysis/vietmed_summary/tables/confidence_intervals.csv')
    ci_vimd = csv_rows(RUN / 'analysis/group_summary/vimd_confidence_intervals.csv')
    labels = {'small': 'PhoWhisper-small', 'medium': 'PhoWhisper-medium', 'ctc': 'wav2vec2'}
    lines = ['# Corrected E1 baseline', '',
             f"Run commit: `{completion['run_commit']}`; analysis commit: `{completion['analysis_commit']}`. "
             'The 50-second CTC preflight used concatenated dev audio, FP32, batch 1 and one unchunked segment; '
             f"peak GPU memory reserved: {memory['peak_reserved_bytes'] / 1024**3:.2f} GiB.", '',
             'Both datasets use the same IDs and references before and after; WER/CER below use v0.2. '
             'The corrected procedure changes padding, the Whisper token limit and CTC chunking, so differences cannot be attributed to padding alone.', '']
    for dataset, title in [('vietmed', 'VietMed-test'), ('vimd', 'Balanced ViMD-test subset')]:
        rows = csv_rows(RUN / 'analysis' / f'{dataset}_before_after.csv')
        if len(rows) != 3: raise ValueError(f'Expected three comparison rows: {dataset}')
        lines += [f'## {title}', '', '| Model | Before WER / CER | After WER / CER | After WER 95% CI | RTF inference |',
                  '| --- | --- | --- | --- | ---: |']
        for model in ('small', 'medium', 'ctc'):
            r = next(x for x in rows if x['model'] == model)
            key = 'wav2vec2' if model == 'ctc' else model
            cis = ci_vietmed if dataset == 'vietmed' else ci_vimd
            ci = next(x for x in cis if x['model'] == key and x['normalization'] == 'v0.2' and x['unit'] == 'word'
                      and (dataset == 'vietmed' or x['scope'] == 'overall'))
            lines.append(f"| {labels[model]} | {pct(r['old_wer_v02'])} / {pct(r['old_cer_v02'])} | "
                         f"{pct(r['new_wer_v02'])} / {pct(r['new_cer_v02'])} | "
                         f"{pct(ci['ci95_lower'])}–{pct(ci['ci95_upper'])} | {float(r['new_rtf_inference']):.4f} |")
        lines += ['', 'Before = historical pre-fix results; after = corrected runs. '
                  'RTF inference excludes data loading and feature preparation; pipeline RTF is saved separately.', '']
    lines += ['Confidence intervals use 10,000 speaker-cluster bootstrap samples (seed 20261225). '
              'ViMD intervals describe the frozen balanced subset, not the entire dataset. '
              'Full raw/v0.2 WER/CER intervals, region results, configs, hashes and counts are in '
              '[the aggregate result directory](../../results/runs/E1-corrected-20270101/).', '',
              'Per-utterance predictions and audio are not in Git. No model was fine-tuned; v0.3 and official MTER remain separate work.', '']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines), encoding='utf8')
    print(f'Wrote {args.output}')

if __name__ == '__main__':
    main()
