# Experiment Overview

## Current results

The current corrected E1 results are in [E1-corrected-20270101](../results/runs/E1-corrected-20270101/). The historical E1-v02 and batch16 results predate the padding fix and are retained for comparison.

This page summarizes the completed inference runs, their GPU, timing, results and source-code provenance. No model training or LoRA fine-tuning was performed in these runs.

## Historical completed runs

All runs below used a Tesla P40. Week 1 used the first 200 utterances in dataset order; the VietMed week 2 baseline used all 3,437 VietMed-test utterances. WER/CER values are percentages, calculated over the set in each row.

| Run | Dataset | Raw WER / CER | Normalized WER / CER | GPU | Elapsed time | Source code |
| --- | --- | --- | --- | --- | --- | --- |
| PhoWhisper-small pilot | VietMed-dev, first 200 | 20.16 / 12.16 | 16.79 / 11.32 (v0.1) | Tesla P40 | 3 min 17 s | [`pilot_vietmed_dev.py`](../scripts/pilot_vietmed_dev.py); historical `a07033e` |
| PhoWhisper-small pilot | VietMed-test, first 200 | 15.06 / 8.38 | 11.91 / 7.55 (v0.1) | Tesla P40 | 4 min 14 s | [`pilot_vietmed_test.py`](../scripts/pilot_vietmed_test.py); historical `a07033e` |
| PhoWhisper-small baseline | VietMed-test, 3,437 | 22.01 / 14.58 | 18.69 / 13.71 (v0.2) | Tesla P40 | 18 min 39 s | [`baseline_vietmed.py`](../scripts/baseline_vietmed.py); `085b82f` |
| wav2vec2-base baseline | VietMed-test, 3,437 | 20.60 / 12.62 | 20.42 / 12.44 (v0.2) | Tesla P40 | 1 min 39 s | [`baseline_vietmed.py`](../scripts/baseline_vietmed.py); `085b82f` |
| PhoWhisper-medium baseline | VietMed-test, 3,437 | 21.21 / 14.71 | 17.77 / 13.86 (v0.2) | Tesla P40 | Full-run time unavailable; resumed part: 21 min 23 s | [`baseline_vietmed.py`](../scripts/baseline_vietmed.py); `085b82f` |
| PhoWhisper-small baseline | Balanced ViMD-test subset, 1,116 | 23.93 / 11.92 | 14.71 / 9.81 (v0.2) | Tesla P40 | 21 min 28 s | [`baseline_vimd.py`](../scripts/baseline_vimd.py); source hashes in config |
| PhoWhisper-medium baseline | Balanced ViMD-test subset, 1,116 | 21.04 / 10.15 | 11.45 / 7.96 (v0.2) | Tesla P40 | 36 min 32 s | [`baseline_vimd.py`](../scripts/baseline_vimd.py); source hashes in config |
| wav2vec2-base baseline | Balanced ViMD-test subset, 1,116 | 26.91 / 12.27 | 17.08 / 9.79 (v0.2) | Tesla P40 | 5 min 05 s | [`baseline_vimd.py`](../scripts/baseline_vimd.py); source hashes in config |

The 200-utterance pilot is exploratory and must not be compared as if it covered the full test set. v0.2 is a documented, limited normalization convention; see [normalization rules](normalization_rules.md).

## Timing and hardware

Elapsed time covers setup, model loading, processing and metric calculation for that run; it is not pure model inference time. The two full uninterrupted week 2 runs also record inference-only time and real-time factor (RTF):

| Model | Inference time | Audio duration | Inference RTF |
| --- | --- | --- | --- |
| PhoWhisper-small | 1,087.52 s | 21,680 s | 0.0502 |
| wav2vec2-base | 73.52 s | 21,680 s | 0.00339 |

Medium stopped after 1,620 utterances before saving timing; a second run processed the remaining 1,817 utterances in 1,282.85 s including setup. The two parts were verified and merged for metrics. **The whole-run elapsed time and RTF are not available.**

All week 2 runs used FP32, batch size 4 and 16 kHz audio. Peak GPU VRAM and RAM were not logged, so they cannot be reported per model. Long audio was split into non-overlapping chunks; see [week 2 results](week_2/results.md) for decoding details and limitations.

## Where to inspect the evidence

| Evidence | Location |
| --- | --- |
| All recorded runs | [Experiment log](../results/experiments.csv) |
| Week 1 test pilot configuration, metrics and log | [E1 test pilot](../results/runs/E1-test-200-20261220/) |
| Week 1 dev pilot configuration and metrics | [E1 dev pilot](../results/runs/E1-dev-200-20261217/) |
| Week 2 configurations, metrics and summarized run log | [E1 v0.2 results](../results/runs/E1-v02-20261223/) |
| ViMD subset configurations and metrics | [ViMD E1 v0.2 results](../results/runs/E1-vimd-v02-batch4-20261228/) |
| Inspect week 1 tables and results | [Dataset notebook](../notebooks/01_dataset_overview.ipynb), [pilot notebook](../notebooks/02_pilot_200.ipynb) |
| Week 1 / week 2 context | [Week 1](week_1/results.md), [week 2](week_2/results.md) |

The original pilot configurations contain `git_commit: null`: the runs took place before Git was initialized. The script and normalizer hashes recorded there match their historical code in `a07033e`. Week 2 configurations contain `git_commit: null` and `source_commit_declared: 085b82f...`: the server directory was a copy without `.git`. Recorded hashes match the source files in `085b82f`. Results were added to Git in `f1bdf35`; the model and normalization code were committed earlier.

To inspect the exact recorded historical code, including the original file bytes:

```bash
git show a07033e:scripts/pilot_vietmed_test.py
git show a07033e:src/thesis_asr/text/normalize.py
git show 085b82f:scripts/baseline_vietmed.py
git show 085b82f:src/thesis_asr/text/normalize_v02.py
```

The current v0.1 normalizer has an English docstring, so its file hash differs from the historical run although the normalization logic was not changed. The default model revisions can change: compare recorded `model_revision` and code hashes before claiming an identical rerun.

Per-utterance predictions contain transcripts and remain outside Git on the server and in the ignored local results directory. G1/G2 are private local references and are not committed. The [week 2 results](week_2/results.md) include VietMed rates by accent and recording condition and ViMD speaker-bootstrap intervals. Official MTER remains incomplete.
