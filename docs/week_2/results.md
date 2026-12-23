# Week 2 — G2 baseline

The instructor's G2 document is maintained separately and is not committed to this repository. Unlike the 200-utterance week 1 pilot, week 2 evaluated **three models on all 3,437 VietMed-test utterances** using v0.2 normalization.

| Model | Raw WER | Raw CER | WER v0.2 | CER v0.2 |
| --- | ---: | ---: | ---: | ---: |
| PhoWhisper-small | 22.01% | 14.58% | 18.69% | 13.71% |
| wav2vec2-base-vi-vlsp2020 | 20.60% | 12.62% | 20.42% | 12.44% |
| PhoWhisper-medium | 21.21% | 14.71% | 17.77% | 13.86% |

These are corpus-level rates under the documented [v0.2 rules](../normalization_rules.md). Confidence intervals, MTER and ViMD baseline results are not yet available. Test results must not be used to choose normalization rules or tune the models.

**Code:** [baseline_vietmed.py](../../scripts/baseline_vietmed.py), source commit `085b82f`. Runs used a Tesla P40, FP32 and batch size 4. Whisper used Vietnamese transcribe, `num_beams=1` and at most 225 new tokens; wav2vec2 used greedy CTC without a language model. Audio was converted to mono 16 kHz. Long audio was split into non-overlapping segments of at most 30 seconds for Whisper or 15 seconds for CTC and the text joined; boundary errors are possible.

**Records:** [configurations, metrics and run log](../../results/runs/E1-v02-20261223/) and [experiment log](../../results/experiments.csv). Per-utterance predictions remain outside Git on the server in `/home/ubuntu/vietmed-asr/runs/`: `r2_v02_full_vietmed_small_01`, `r2_v02_full_vietmed_ctc_01` and `r2_v02_full_vietmed_medium_merged`. Server configurations record a declared source commit and file hashes; the server directory did not have `.git`.

Medium stopped after 1,620 utterances; the remaining 1,817 were run separately. [Merge code](../../scripts/merge_vietmed_parts.py) verifies configurations, IDs and references before recalculating on all 3,437 rows. Whole-run medium RTF is unavailable because the first part stopped before timing was saved.

To rerun on Linux, use `small`, `ctc` or `medium`; each run requires a new output directory outside the repository. Example:

```bash
python scripts/baseline_vietmed.py --model small --split test --batch-size 4 \
  --cache "$HOME/asr_data/vietmed" --output "$HOME/asr_runs/vietmed_small"
```

The model is loaded from the default Hugging Face revision; compare `model_revision` and code hashes with the recorded run before claiming identical settings. Obtain access for each PhoWhisper model. Use dev for experiments and setup, not test.

**Outstanding for G2:** balanced ViMD subset and baseline; dataset cross-tabulations and confidence intervals; VietMed-NER alignment and MTER.
