# Week 2 — G2 baseline

> **Historical, provisional results before the padding correction.** G3 identified a batch-padding issue; the old VietMed and ViMD E1 scores below must not be treated as the final baseline. See the [dev checks](../week_3/priority0.md). Full E1 reruns remain pending.

The instructor's G2 document is maintained separately and is not committed to this repository. Unlike the 200-utterance week 1 pilot, week 2 evaluated **three models on all 3,437 VietMed-test utterances** using v0.2 normalization.

| Model | Raw WER | Raw CER | WER v0.2 | CER v0.2 |
| --- | ---: | ---: | ---: | ---: |
| PhoWhisper-small | 22.01% | 14.58% | 18.69% | 13.71% |
| wav2vec2-base-vi-vlsp2020 | 20.60% | 12.62% | 20.42% | 12.44% |
| PhoWhisper-medium | 21.21% | 14.71% | 17.77% | 13.86% |

These are corpus-level rates under the documented [v0.2 rules](../normalization_rules.md). Confidence intervals and full-test error screening are documented below. Exploratory MTER and the ViMD subset baseline are documented separately below. Test results must not be used to choose normalization rules or tune the models.

## ViMD balanced test subset baseline

On 28 December 2026, the three models were evaluated on the frozen [balanced subset](../../results/tables/vimd_test_balanced_manifest.json): 1,116 test clips, 372 distinct speakers and clips per region. This is a subset, not the full ViMD test set. All runs used Tesla P40, FP32, batch 4, 16 kHz audio, v0.2 normalization and the same decoding and chunking rules as the VietMed baseline. No fine-tuning was performed.

| Model | Raw WER / CER | v0.2 WER / CER | North WER / CER v0.2 | Central WER / CER v0.2 | South WER / CER v0.2 | Inference RTF |
| --- | --- | --- | --- | --- | --- | ---: |
| PhoWhisper-small | 23.93% / 11.92% | 14.71% / 9.81% | 12.50% / 8.71% | 18.55% / 12.21% | 13.23% / 8.59% | 0.04787 |
| PhoWhisper-medium | 21.04% / 10.15% | 11.45% / 7.96% | 10.12% / 7.40% | 14.14% / 9.70% | 10.19% / 6.84% | 0.08727 |
| wav2vec2 | 26.91% / 12.27% | 17.08% / 9.79% | 15.18% / 9.03% | 20.61% / 11.66% | 15.56% / 8.74% | 0.00408 |

Each region includes 372 utterances. The overall rates pool the words or characters rather than average the regional percentages. These are descriptive results: the subset is balanced by speaker and clip counts, not necessarily duration or provinces. The wav2vec2 implementation has not yet been numerically compared with the author's original code. Data and model revisions, settings, hashes and timing are in the [saved configurations and metrics](../../results/runs/E1-vimd-v02-batch4-20261228/). Predictions contain transcripts and are kept outside Git, on the server and in `results/local/E1-vimd-v02-batch4-20261228/`.

### ViMD confidence intervals

Each selected clip has a distinct speaker ID. For each scope, 10,000 speaker IDs are sampled with replacement (seed `20261225`), with the same resamples used across models; errors and reference units are pooled within each sample. The 2.5th and 97.5th percentiles give the 95% interval. Overall resampling covers all 1,116 speakers; regional intervals resample the 372 speakers in that region. The intervals describe sampling variation under the speaker-independence assumption for this selected subset, not uncertainty about the entire ViMD population or the selection procedure.

| Model | Overall WER v0.2 (95% CI) | Overall CER v0.2 (95% CI) |
| --- | --- | --- |
| PhoWhisper-small | 14.71% (14.04–15.46%) | 9.81% (9.31–10.39%) |
| PhoWhisper-medium | 11.45% (10.93–12.00%) | 7.96% (7.59–8.36%) |
| wav2vec2 | 17.08% (16.46–17.72%) | 9.79% (9.41–10.19%) |

| Model | North WER v0.2 (95% CI) | Central WER v0.2 (95% CI) | South WER v0.2 (95% CI) |
| --- | --- | --- | --- |
| PhoWhisper-small | 12.50% (11.49–13.56%) | 18.55% (17.00–20.33%) | 13.23% (12.33–14.14%) |
| PhoWhisper-medium | 10.12% (9.26–10.98%) | 14.14% (13.07–15.27%) | 10.19% (9.40–10.99%) |
| wav2vec2 | 15.18% (14.19–16.18%) | 20.61% (19.35–21.91%) | 15.56% (14.64–16.49%) |

Raw and v0.2 WER/CER intervals, including regional CER, are in the [complete table](../../results/runs/E1-v02-group-analysis-20261228/vimd_confidence_intervals.csv); the [analysis metadata](../../results/runs/E1-v02-group-analysis-20261228/analysis.json) records hashes and settings. These are not confidence intervals for differences between regions or models.

The run copied the source files to a server directory without `.git`; hashes in the configurations record the exact files used, rather than a server commit. To rerun after installing the project's dependencies, obtain the pinned model revisions in the Hugging Face cache, place the ViMD test Parquet shards from the pinned dataset revision in a local directory, and use an output path outside the repository:

```bash
python scripts/baseline_vimd.py --model small --data /path/to/vimd/test-shards \
  --ids results/tables/vimd_test_balanced_ids.csv --output /path/outside/repo/vimd-small
```

Repeat with `--model medium` and `--model ctc`, each with a new output directory. The runner loads models from the local cache (`local_files_only=True`); access to both gated PhoWhisper models is required when downloading them. Compare the input and code hashes before claiming a reproduced run; line-ending changes can affect file hashes.

## Speaker-bootstrap confidence intervals and error analysis

The batch-4 predictions contain 3,437 utterances and 27 distinct speaker IDs. We resampled speaker IDs with replacement 10,000 times (NumPy seed `20261225`) and pooled edit counts and reference units within each resample; the 2.5th and 97.5th percentiles form the 95% interval. The same speaker resamples were used across models. These intervals reflect the available speaker IDs and depend on treating them as independent clusters; accent, recording condition and speaker can be confounded. The known 49-second reference mismatch remains included, as in the original baseline.

| Model | WER v0.2 (95% CI) | CER v0.2 (95% CI) | Substitutions / deletions / insertions, v0.2 words |
| --- | --- | --- | --- |
| PhoWhisper-small | 18.69% (14.98–22.32%) | 13.71% (10.74–16.70%) | 6,719 / 3,177 / 4,590 |
| wav2vec2 | 20.42% (16.51–24.07%) | 12.44% (9.61–15.30%) | 8,171 / 2,486 / 5,167 |
| PhoWhisper-medium | 17.77% (14.36–21.05%) | 13.86% (11.13–16.54%) | 5,139 / 3,976 / 4,654 |

Paired speaker bootstrap for medium minus small gives a v0.2 WER difference of −0.93 percentage points (95% CI −1.89 to +0.27 percentage points); this interval includes zero and does not establish a difference under this analysis. The [full intervals](../../results/runs/E1-v02-batch4-analysis-20261225/tables/confidence_intervals.csv) include raw and normalized WER/CER; [paired differences](../../results/runs/E1-v02-batch4-analysis-20261225/tables/paired_small_medium.csv), [edit counts](../../results/runs/E1-v02-batch4-analysis-20261225/tables/edit_counts.csv), [screening counts](../../results/runs/E1-v02-batch4-analysis-20261225/tables/screening_counts.csv) and [method and hashes](../../results/runs/E1-v02-batch4-analysis-20261225/metadata/analysis.json) are recorded separately. WER uses whitespace-separated units; CER includes spaces, following the saved jiwer calculation.

### VietMed-test by accent and recording condition

The following corpus-level v0.2 rates are recalculated from the saved batch-4 predictions. Each cell is WER / CER; group sizes are the number of test utterances / distinct speaker IDs. The five accent and seven recording-condition groups each cover all 3,437 test utterances; categories absent from test are not scored.

| Accent | Utterances / speakers | Small | Medium | wav2vec2 |
| --- | ---: | --- | --- | --- |
| North | 693 / 6 | 13.20% / 8.94% | 11.66% / 8.40% | 15.72% / 8.78% |
| North Central Coast | 21 / 1 | 40.00% / 32.64% | 43.66% / 37.21% | 42.82% / 30.48% |
| South Central Coast | 809 / 2 | 24.85% / 16.67% | 23.65% / 16.99% | 28.04% / 15.39% |
| South East | 750 / 6 | 12.37% / 8.68% | 13.42% / 10.82% | 13.51% / 6.98% |
| South West | 1,164 / 12 | 21.12% / 17.31% | 19.46% / 16.41% | 21.71% / 15.68% |

| Recording condition | Utterances / speakers | Small | Medium | wav2vec2 |
| --- | ---: | --- | --- | --- |
| Consultation | 446 / 1 | 21.09% / 13.88% | 20.87% / 14.89% | 26.28% / 14.27% |
| Diagnosis | 192 / 2 | 11.95% / 7.46% | 10.89% / 7.16% | 14.32% / 7.44% |
| Lectures | 384 / 2 | 30.44% / 21.00% | 28.16% / 20.59% | 31.00% / 17.51% |
| News | 312 / 5 | 14.48% / 10.51% | 13.10% / 10.37% | 14.89% / 9.73% |
| Podcast | 766 / 2 | 14.58% / 12.07% | 14.91% / 13.17% | 14.12% / 8.39% |
| Talkshow | 730 / 10 | 22.46% / 17.89% | 21.54% / 17.81% | 24.06% / 17.25% |
| Tel | 607 / 5 | 13.44% / 9.11% | 11.67% / 8.41% | 16.27% / 9.05% |

North Central Coast and Consultation each have only one speaker; other groups have as few as two. Accent, speaker, recording condition and content may be confounded, so these rates are descriptive and do not isolate a cause or represent an entire accent population. The original 49-second reference mismatch remains included. See the [machine-readable group table](../../results/runs/E1-v02-group-analysis-20261228/vietmed_by_group.csv) for full-precision raw and v0.2 rates and denominators.

To reproduce both group tables and ViMD intervals from the private saved predictions, install the project dependencies and run `python scripts/evaluation/group_metrics.py --output results/runs/E1-v02-group-analysis-reproduction` from the repository root. The input locations and pinned selection default to those documented above; the output directory must not already exist. The [script](../../scripts/evaluation/group_metrics.py) does not run the models or write transcripts.

For v0.2 word-level analysis, the screening rules flag output at least twice the reference length or an immediately repeated three-word sequence. The union contains 13, 20 and 10 sentences for small, medium and wav2vec2 respectively. These are **candidates**, not confirmed hallucinations; 25 distinct IDs appear across models, including the 49-second reference mismatch.

### Provisional error review

An AI-assisted, rule-based draft classifies individual occurrences of the 30 most frequent substitution pairs per model. The first 50-event sample (seed `20261227`) was reviewed by a second AI, not by a human, and informed revised conservative rules. Of 26 initially assigned labels, the second AI agreed with 24 and proposed changing two; it also proposed labels for 24 previously uncertain rows. The [50-row QC label summary](../../results/runs/E1-v02-batch4-analysis-20261225/tables/qc50_labels_only.csv) contains no transcript or dataset ID. This is AI-to-AI agreement, not human-validated accuracy. For example, the alignments for `canxi → can xi` and `vitamin d → vi ta min đê` include insertions as well as substitutions; they do not prove that the audio was recognized correctly. `implant → im lan` remains uncertain. Medical labels have not been verified against VietMed-NER.

| Draft category within top 30 substitution pairs | Small | Medium | wav2vec2 |
| --- | ---: | ---: | ---: |
| General word | 227 | 201 | 191 |
| Medical term | 111 | 93 | 190 |
| Different written form | 69 | 98 | 174 |
| Filler | 0 | 0 | 20 |
| Uncertain | 134 | 132 | 230 |
| **Total** | **541** | **524** | **805** |

These [draft counts](../../results/runs/E1-v02-batch4-analysis-20261225/tables/draft_top30_category_counts_qc_v2.csv) cover 8.05%, 10.20% and 9.85% of substitution events for small, medium and wav2vec2 respectively; they are not counts for all errors. Human review remains outstanding. The original 50 events informed the rules, so a separate, non-overlapping 50-event sample (seed `20261228`) is available for review. The Git-ignored `results/local/error_analysis/review/` contains the current drafts, both QC comparison and holdout, and the listening queue. `results/local/error_analysis/sources/` retains the original AI QC and intermediate inputs for reproducibility.

In the 3,437 batch-4 predictions, normalized `unk` appears in 298 small, 295 medium and 89 wav2vec2 sentences ([counts](../../results/runs/E1-v02-batch4-analysis-20261225/tables/unk_counts_batch4.csv)). Small and medium contain literal `unk` in raw text; wav2vec2 contains `<unk>`, which punctuation normalization turns into `unk`. The wav2vec2 decoder retains special tokens by default; the origin of individual occurrences, especially Whisper's literal `unk`, remains unverified. Do not remove the marker or alter reported scores based on test observations. The [review script](../../scripts/evaluation/review.py), [review rules](../../src/thesis_asr/metrics/review_rules.py) and [manifest](../../results/runs/E1-v02-batch4-analysis-20261225/metadata/review.json) document the review.

The original [metadata](../../results/runs/E1-v02-batch4-analysis-20261225/metadata/) records the hashes of code in commit `6130064`. Reorganized scripts record new hashes on a rerun. Results and labels were verified unchanged after reorganization.

To reproduce, install the project dependencies and provide the same predictions in `results/local/batch4/` and the original AI QC file at `results/local/error_analysis/sources/qc50_claude.csv`. These inputs contain transcripts and are not committed. Run the commands below from the repository root; output directories must not already exist. The defaults preserve the recorded random seeds and no model inference is run.

```bash
python scripts/evaluation/analyze_vietmed.py --input-root results/local/batch4 --summary-dir results/runs/E1-analysis-reproduction --private-dir results/local/reproduction/analysis
python scripts/evaluation/review.py prepare --analysis-root results/local/reproduction/analysis --manifest results/runs/E1-analysis-reproduction/metadata/analysis.json --output-dir results/local/reproduction/draft
python scripts/evaluation/review.py apply-qc --draft-dir results/local/reproduction/draft --edit-counts results/runs/E1-analysis-reproduction/tables/edit_counts.csv --output-dir results/local/reproduction/review
```

The code validates IDs, references and normalization, records input hashes, and refuses to overwrite output directories. The historical metadata records library versions; results may depend on their versions.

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

## VietMed-NER and MTER

See the separate [VietMed-NER and MTER note](vietmed_ner_mter.md) for candidate alignment, licensing, limitations and exploratory MTER. Official full-test MTER has not yet been calculated.

## Dataset profile

The [dataset profile](dataset_profile.md) contains cross-tabulations, speaker-ID overlap, duration, licenses and the balanced ViMD-test subset. ViMD min/mean/max reuse the earlier audio-header scan; the count of clips above 30 seconds is independently audited there.

**Outstanding for G2:** the original VietMed batch-4 medium run lacks a complete inference RTF; document the confirmed sample review, resolve the protein alignment and VietMed-NER coverage, and calculate official MTER.

**Optional later cleanup:** group the older root scripts by data statistics, pilot and baseline. Before moving them, update notebook/documentation paths and verify historical run provenance. They remain unchanged for now.
