# Week 2 — G2 baseline

The instructor's G2 document is maintained separately and is not committed to this repository. Unlike the 200-utterance week 1 pilot, week 2 evaluated **three models on all 3,437 VietMed-test utterances** using v0.2 normalization.

| Model | Raw WER | Raw CER | WER v0.2 | CER v0.2 |
| --- | ---: | ---: | ---: | ---: |
| PhoWhisper-small | 22.01% | 14.58% | 18.69% | 13.71% |
| wav2vec2-base-vi-vlsp2020 | 20.60% | 12.62% | 20.42% | 12.44% |
| PhoWhisper-medium | 21.21% | 14.71% | 17.77% | 13.86% |

These are corpus-level rates under the documented [v0.2 rules](../normalization_rules.md). Confidence intervals, MTER and ViMD baseline results are not yet available. Test results must not be used to choose normalization rules or tune the models.

## Supplementary batch-size comparison

The batch-4 results above remain the primary baseline. A separate batch-16 run used the original test order, without sorting by duration, and the same normalization and recorded model, data, decoding and code revisions. Each run contains 3,437 matching IDs and references. Recalculating WER and CER from the saved predictions matched the stored metrics for all six runs.

| Model | Batch 4 WER / CER v0.2 | Batch 16 WER / CER v0.2 | Different normalized predictions |
| --- | --- | --- | ---: |
| PhoWhisper-small | 18.69% / 13.71% | 18.68% / 13.70% | 487 / 3,437 |
| wav2vec2 | 20.42% / 12.44% | 20.47% / 12.49% | 665 / 3,437 |
| PhoWhisper-medium | 17.77% / 13.86% | 17.58% / 13.66% | 420 / 3,437 |

Different predictions need investigation; the cause has not been established. Batch-16 elapsed times were 715.72 s, 108.39 s and 1,653.32 s respectively. Inference-only RTF was 0.03152, 0.00361 and 0.07445 respectively. The interrupted batch-4 medium run lacks a complete RTF, so a full-run timing comparison is unavailable. The [batch-16 configurations, metrics and comparison](../../results/runs/E1-v02-batch16-20261224/) exclude transcripts. Full predictions are stored separately outside Git on the server at `/home/ubuntu/vietmed-asr/runs/r2_v02_full_batch16_20261224_02/`; transcripts must not be committed.

**Code:** [baseline_vietmed.py](../../scripts/baseline_vietmed.py), source commit `085b82f`. Runs used a Tesla P40, FP32 and batch size 4. Whisper used Vietnamese transcribe, `num_beams=1` and at most 225 new tokens; wav2vec2 used greedy CTC without a language model. Audio was converted to mono 16 kHz. Long audio was split into non-overlapping segments of at most 30 seconds for Whisper or 15 seconds for CTC and the text joined; boundary errors are possible.

**Records:** [configurations, metrics and run log](../../results/runs/E1-v02-20261223/) and [experiment log](../../results/experiments.csv). Per-utterance predictions remain outside Git on the server in `/home/ubuntu/vietmed-asr/runs/`: `r2_v02_full_vietmed_small_01`, `r2_v02_full_vietmed_ctc_01` and `r2_v02_full_vietmed_medium_merged`. Server configurations record a declared source commit and file hashes; the server directory did not have `.git`.

Medium stopped after 1,620 utterances; the remaining 1,817 were run separately. [Merge code](../../scripts/merge_vietmed_parts.py) verifies configurations, IDs and references before recalculating on all 3,437 rows. Whole-run medium RTF is unavailable because the first part stopped before timing was saved.

## Reference alignment review

The following VietMed-test records are flagged for discussion with the instructor. Word counts are whitespace-separated and are screening indicators, not proof of a transcription error.

| Utterance ID | Audio duration | Reference words | Prediction words: small / medium / wav2vec2 | Status |
| --- | ---: | ---: | ---: | --- |
| `utt_id_test_000865` | 49 s | 24 | 211 / 208 / 227 | The saved reference matches the dataset text, but the user's listening review found that the reference omits audio content. Exact alignment has not been documented. |
| `utt_id_test_002655` | 12 s | 16 | 19 / 24 / 25 | The user's listening review found pauses, noise and terminology; no reference omission was identified. |
| `utt_id_test_000994` | 11 s | 16 | 21 / 26 / 22 | The user's listening review found pauses, noise and terminology; no reference omission was identified. |

The 49-second audio was split into two segments for Whisper and four for wav2vec2. The baseline scores above retain all test records and use the original references. Do not modify references, exclude records, or revise evaluation rules based on this review without a documented protocol and instructor guidance.

To rerun on Linux, use `small`, `ctc` or `medium`; each run requires a new output directory outside the repository. Example:

```bash
python scripts/baseline_vietmed.py --model small --split test --batch-size 4 \
  --cache "$HOME/asr_data/vietmed" --output "$HOME/asr_runs/vietmed_small"
```

The model is loaded from the default Hugging Face revision; compare `model_revision` and code hashes with the recorded run before claiming identical settings. Obtain access for each PhoWhisper model. Use dev for experiments and setup, not test.

**Outstanding for G2:** balanced ViMD subset and baseline; dataset cross-tabulations and confidence intervals; VietMed-NER alignment and MTER.
