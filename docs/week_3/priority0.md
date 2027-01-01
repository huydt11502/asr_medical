# Priority 0: dev checks before rerunning E1

The three baseline models were checked on the **first 200 VietMed-dev utterances**, using clean server checkout `b521add42a8841654983c2de83ba8a7f4be2f622`, Tesla P40, FP32 and v0.2. The full VietMed-test and ViMD subset have **not** been rerun with the corrected pipeline. Earlier E1 scores remain provisional, before the padding fix.

| Model | Raw predictions changed | v0.2 predictions changed | Actual model batches | Conclusion |
| --- | ---: | ---: | --- | --- |
| PhoWhisper-small | 0 / 200 | 0 / 200 | 1 vs 16 | Pass on this dev sample |
| PhoWhisper-medium | 0 / 200 | 0 / 200 | 1 vs 16 | Pass on this dev sample |
| wav2vec2 | 0 / 200 | 0 / 200 | 1 vs 1 | Input grouping check only; **not** a true GPU batch-16 test |

The recorded decision rule is 0 changed predictions = pass; 1–3 = review; 4 or more = not passed. This is an explicit operational rule for these checks, not a threshold prescribed by G3. For wav2vec2, both runs always process one unpadded, unsplit clip at a time; changing the input group from 1 to 16 must not be presented as a native batch-16 test.

The 200 dev utterances are at most 9 seconds long. These checks do **not** establish that unchunked wav2vec2 fits GPU memory or performs correctly on the 35–49-second test clips; that remains to be checked separately before a full run, without using test outcomes to tune settings.

Dev inference-only RTF for input group 1 was 0.1371 (small), 0.2557 (medium), and 0.0074 (wav2vec2). These are **dev** timings, not RTF for the future full test runs. Each run also records pipeline time, elapsed time, the actual Git commit, clean porcelain status, settings and prediction hash. See the [six configurations and metrics](../../results/runs/E0-priority0-dev200-20270101/) and [experiment log](../../results/experiments.csv). Predictions remain outside Git on the server at `/home/ubuntu/vietmed-asr/priority0_20270101/dev200/`.

## ViMD overlap

The frozen subset has 372 distinct speakers per region. Comparing speaker IDs with valid found **0 overlapping selected speakers in North, 0 in Central, and 0 in South**. The full test split has two valid-overlap speakers in Central; neither is selected. South retains 372/372 selected speakers. See the [count-only audit](../../results/runs/E0-priority0-dev200-20270101/audits/vimd_overlap.json). The new ViMD runner also checks train/valid speaker overlap before inference.

## Historical run checks

Re-tokenizing saved decoded Whisper predictions without special tokens gave the following counts of single-segment predictions with at least 220 tokens:

| Dataset | Small | Medium | Single-segment rows checked | Multi-segment rows excluded |
| --- | ---: | ---: | ---: | ---: |
| VietMed-test | 1 | 4 | 3,436 | 1 |
| ViMD subset | 14 | 10 | 1,074 | 42 |

These are counts after re-tokenizing saved text, **not** original generated token IDs and not proof of truncation. The old files do not preserve per-segment token IDs. Details and hashes: [token audit](../../results/runs/E0-priority0-dev200-20270101/audits/old_token_counts.json).

The 200 R1 pilot test utterances were all under 30 seconds. Against the same 200 old batch-4 rows, 70/200 predictions differ after v0.2; pilot WER v0.2 was 11.66% and old batch-4 WER v0.2 was 11.53%. Historical generation settings were not identical, so this describes a difference between runs and does **not** isolate padding as the sole cause. This test-set comparison is descriptive, not used to tune the correction. See [pilot audit](../../results/runs/E0-priority0-dev200-20270101/audits/pilot_vs_batch4.json).

The `.gitignore` now excludes future G files and `_Reports/`; previously tracked R2 files remain in Git history. v0.3 was not implemented. The code was committed before the dev runs; no full-test inference was launched in this step.
