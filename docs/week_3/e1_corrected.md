# Corrected E1 baseline

Run commit: `e2cb928576e0f32cbc686bfe9cb1cd41c4723266`; analysis commit: `1adbb68c02a54f72159e236f29dfe869b9576d67`. The 50-second CTC preflight used concatenated dev audio, FP32, batch 1 and one unchunked segment; peak GPU memory reserved: 1.03 GiB.

Both datasets use the same IDs and references before and after; WER/CER below use v0.2. The corrected procedure changes padding, the Whisper token limit and CTC chunking, so differences cannot be attributed to padding alone.

## VietMed-test

| Model | Before WER / CER | After WER / CER | After WER 95% CI | RTF inference |
| --- | --- | --- | --- | ---: |
| PhoWhisper-small | 18.69% / 13.71% | 18.70% / 13.66% | 14.98%–22.42% | 0.0504 |
| PhoWhisper-medium | 17.77% / 13.86% | 17.53% / 13.60% | 14.42%–20.67% | 0.0995 |
| wav2vec2 | 20.42% / 12.44% | 20.38% / 12.42% | 16.46%–24.02% | 0.0038 |

Before = historical pre-fix results; after = corrected runs. RTF inference excludes data loading and feature preparation; pipeline RTF is saved separately.

## Balanced ViMD-test subset

| Model | Before WER / CER | After WER / CER | After WER 95% CI | RTF inference |
| --- | --- | --- | --- | ---: |
| PhoWhisper-small | 14.71% / 9.81% | 14.45% / 9.51% | 13.82%–15.10% | 0.0484 |
| PhoWhisper-medium | 11.45% / 7.96% | 11.31% / 7.80% | 10.79%–11.86% | 0.0893 |
| wav2vec2 | 17.08% / 9.79% | 15.95% / 9.07% | 15.33%–16.59% | 0.0033 |

Before = historical pre-fix results; after = corrected runs. RTF inference excludes data loading and feature preparation; pipeline RTF is saved separately.

Confidence intervals use 10,000 speaker-cluster bootstrap samples (seed 20261225). ViMD intervals describe the frozen balanced subset, not the entire dataset. Full raw/v0.2 WER/CER intervals, region results, configs, hashes and counts are in [the aggregate result directory](../../results/runs/E1-corrected-20270101/).

Per-utterance predictions and audio are not in Git. No model was fine-tuned; v0.3 and official MTER remain separate work.
