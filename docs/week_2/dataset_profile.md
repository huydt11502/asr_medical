# Dataset profile — VietMed-L and ViMD

Each cross-tab cell is **distinct speaker IDs / utterances / hours**. A zero cell means no rows in that group/split. Hours are rounded independently; speaker IDs can occur in multiple groups, so do not add group speaker counts. An asterisk means some row durations are missing. IDs are not confirmed individual identities.

Source: [VietMed card](https://huggingface.co/datasets/leduckhai/VietMed) and [ViMD card](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset). Aggregate inputs: [VietMed](../../results/tables/dataset_crosstabs_vietmed.json), [ViMD](../../results/tables/dataset_crosstabs_vimd.json); code: [dataset_crosstabs.py](../../scripts/dataset_crosstabs.py).

Data versions: VietMed 3cec171fa8653db0549783a47268f8680014df84; ViMD 3a5b30157034e7eadd5c75fae1a820c6f9383398. VietMed uses its duration column; ViMD duration comes from audio header frames / sample rate.

## VietMed-L: accent × split (six original labels)

| Group | train | dev | test | total |
| --- | --- | --- | --- | --- |
| Central Highland | 1 / 121 / 0.21 | 1 / 116 / 0.20 | 0 / 0 / 0.00 | 2 / 237 / 0.41 |
| North | 5 / 1,246 / 2.12 | 7 / 1,323 / 2.30 | 6 / 693 / 1.24 | 18 / 3,262 / 5.66 |
| North Central Coast | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 1 / 21 / 0.04 | 1 / 21 / 0.04 |
| South Central Coast | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 2 / 809 / 1.42 | 2 / 809 / 1.42 |
| South East | 7 / 1,406 / 2.47 | 7 / 1,133 / 1.88 | 6 / 750 / 1.28 | 20 / 3,289 / 5.63 |
| South West | 0 / 0 / 0.00 | 6 / 340 / 0.58 | 12 / 1,164 / 2.04 | 18 / 1,504 / 2.61 |
| **Total** | 13 / 2,773 / 4.80 | 21 / 2,912 / 4.96 | 27 / 3,437 / 6.02 | 61 / 9,122 / 15.78 |

## VietMed-L: recording condition × split (eight original labels)

| Group | train | dev | test | total |
| --- | --- | --- | --- | --- |
| Book | 0 / 0 / 0.00 | 2 / 832 / 1.47 | 0 / 0 / 0.00 | 2 / 832 / 1.47 |
| Consultation | 7 / 1,585 / 2.78 | 3 / 458 / 0.79 | 1 / 446 / 0.78 | 11 / 2,489 / 4.34 |
| Diagnosis | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 2 / 192 / 0.33 | 2 / 192 / 0.33 |
| Lectures | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 2 / 384 / 0.69 | 2 / 384 / 0.69 |
| News | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 5 / 312 / 0.54 | 5 / 312 / 0.54 |
| Podcast | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 2 / 766 / 1.33 | 2 / 766 / 1.33 |
| Talkshow | 0 / 0 / 0.00 | 2 / 143 / 0.26 | 10 / 730 / 1.27 | 12 / 873 / 1.53 |
| Tel | 6 / 1,188 / 2.02 | 14 / 1,479 / 2.45 | 5 / 607 / 1.09 | 25 / 3,274 / 5.56 |
| **Total** | 13 / 2,773 / 4.80 | 21 / 2,912 / 4.96 | 27 / 3,437 / 6.02 | 61 / 9,122 / 15.78 |

## VietMed-L: ICD-10 label × split

The original ICD-10 labels are reproduced as provided; similar labels such as O00-O9A and O00_O99 are not merged without source verification.

| Group | train | dev | test | total |
| --- | --- | --- | --- | --- |
| A00-B99 | 0 / 0 / 0.00 | 2 / 95 / 0.06 | 1 / 21 / 0.04 | 3 / 116 / 0.10 |
| C00-D49 | 2 / 604 / 1.06 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 2 / 604 / 1.06 |
| D50-D89 | 0 / 0 / 0.00 | 1 / 318 / 0.56 | 0 / 0 / 0.00 | 1 / 318 / 0.56 |
| E00-E89 | 3 / 611 / 1.08 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 3 / 611 / 1.08 |
| F01-F99 | 0 / 0 / 0.00 | 1 / 514 / 0.91 | 0 / 0 / 0.00 | 1 / 514 / 0.91 |
| G00-G99 | 3 / 546 / 0.96 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 3 / 546 / 0.96 |
| H60-H95 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 2 / 192 / 0.33 | 2 / 192 / 0.33 |
| I00-I99 | 2 / 370 / 0.64 | 5 / 672 / 1.15 | 0 / 0 / 0.00 | 7 / 1,042 / 1.79 |
| J00-J99 | 0 / 0 / 0.00 | 2 / 63 / 0.11 | 0 / 0 / 0.00 | 2 / 63 / 0.11 |
| K00-K95 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 8 / 605 / 1.06 | 8 / 605 / 1.06 |
| L00-L99 | 0 / 0 / 0.00 | 2 / 143 / 0.26 | 2 / 174 / 0.30 | 4 / 317 / 0.56 |
| M00-M99 | 3 / 642 / 1.07 | 0 / 0 / 0.00 | 1 / 446 / 0.78 | 4 / 1,088 / 1.84 |
| N00-N99 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 1 / 363 / 0.65 | 1 / 363 / 0.65 |
| O00-O9A | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 3 / 425 / 0.77 | 3 / 425 / 0.77 |
| O00_O99 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 1 / 376 / 0.64 | 1 / 376 / 0.64 |
| P00-P96 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 1 / 390 / 0.69 | 1 / 390 / 0.69 |
| R00-R99 | 0 / 0 / 0.00 | 2 / 342 / 0.58 | 0 / 0 / 0.00 | 2 / 342 / 0.58 |
| S00-T88 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 2 / 93 / 0.16 | 2 / 93 / 0.16 |
| U00-U85 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 2 / 133 / 0.23 | 2 / 133 / 0.23 |
| V00-Y99 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 3 / 219 / 0.37 | 3 / 219 / 0.37 |
| Z00-Z99 | 0 / 0 / 0.00 | 6 / 765 / 1.34 | 0 / 0 / 0.00 | 6 / 765 / 1.34 |
| **Total** | 13 / 2,773 / 4.80 | 21 / 2,912 / 4.96 | 27 / 3,437 / 6.02 | 61 / 9,122 / 15.78 |

## ViMD: region × split

| Group | train | valid | test | total |
| --- | --- | --- | --- | --- |
| Central | 3,197 / 4,705 / 24.98 | 434 / 602 / 3.20 | 444 / 623 / 3.29 | 4,073 / 5,930 / 31.47 |
| North | 4,339 / 5,913 / 32.27 | 544 / 752 / 4.08 | 528 / 783 / 4.24 | 5,411 / 7,448 / 40.59 |
| South | 2,755 / 4,405 / 24.18 | 342 / 546 / 2.98 | 372 / 620 / 3.34 | 3,469 / 5,571 / 30.50 |
| **Total** | 10,291 / 15,023 / 81.43 | 1,320 / 1,900 / 10.26 | 1,344 / 2,026 / 10.87 | 12,953 / 18,949 / 102.56 |

## VietMed-L test: accent × recording condition

| Accent | Book | Consultation | Diagnosis | Lectures | News | Podcast | Talkshow | Tel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Central Highland | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 |
| North | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 1 / 86 / 0.15 | 5 / 607 / 1.09 |
| North Central Coast | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 1 / 21 / 0.04 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 |
| South Central Coast | 0 / 0 / 0.00 | 1 / 446 / 0.78 | 0 / 0 / 0.00 | 1 / 363 / 0.65 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 0 / 0 / 0.00 |
| South East | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 1 / 91 / 0.16 | 0 / 0 / 0.00 | 4 / 283 / 0.48 | 1 / 376 / 0.64 | 0 / 0 / 0.00 | 0 / 0 / 0.00 |
| South West | 0 / 0 / 0.00 | 0 / 0 / 0.00 | 1 / 101 / 0.18 | 0 / 0 / 0.00 | 1 / 29 / 0.05 | 1 / 390 / 0.69 | 9 / 644 / 1.12 | 0 / 0 / 0.00 |

The full test is not perfectly one-to-one by accent and recording condition: North has 607 Tel and 86 Talkshow rows; South East has 283 News, 376 Podcast and 91 Diagnosis rows. Nonetheless several cells contain only one speaker ID. This is descriptive and does not isolate the effect of accent.

## Utterance duration

| Dataset | Split | Min (s) | Mean (s) | Max (s) | Missing duration | >30 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| VietMed-L | train | 1.00 | 6.23 | 13.00 | 0 | 0 |
| VietMed-L | dev | 1.00 | 6.13 | 10.00 | 0 | 0 |
| VietMed-L | test | 2.00 | 6.31 | 49.00 | 0 | 1 |
| VietMed-L | total | 1.00 | 6.23 | 49.00 | 0 | 1 |
| ViMD | train | 1.05 | 19.51 | 35.28 | 0 | 445 |
| ViMD | valid | 1.30 | 19.44 | 31.83 | 0 | 61 |
| ViMD | test | 2.54 | 19.32 | 32.03 | 0 | 64 |
| ViMD | total | 1.05 | 19.49 | 35.28 | 0 | 570 |

The >30 s column is strictly greater than 30 seconds; NA means this count is unavailable. ViMD min/mean/max and regional hours reuse an earlier complete audio-header scan, checked against current metadata totals and per-region row counts. When present, >30 s counts come from a separate full audio-header audit.

## Speaker ID overlap

| Dataset | Train–dev/valid | Train–test | Dev/valid–test |
| --- | ---: | ---: | ---: |
| VietMed-L | 0 | 0 | 0 |
| ViMD | 0 | 0 | 2 |

ViMD has 12,955 when per-split distinct ID counts are added and 12,953 distinct IDs after combining splits. Overlap explains the difference in ID counts; equal IDs alone do not establish that they are the same person. Missing-ID counts are in the aggregate inputs.

Of the shared ViMD valid/test IDs, 2 have matching region/province metadata across splits and 0 differ; this is not proof of identity.

## Dataset licenses

- VietMed-L: the [dataset card](https://huggingface.co/datasets/leduckhai/VietMed) declares MIT. MIT permits reuse and redistribution subject to retaining the copyright and permission notice; it includes a warranty disclaimer. See the [MIT text](https://opensource.org/license/mit).

- ViMD: the [dataset card](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) declares CC BY-NC-ND 4.0: attribution required, noncommercial use, and no distribution of adapted material; see the [license](https://creativecommons.org/licenses/by-nc-nd/4.0/). Source and other rights may also apply.

- VietMed: in the [arXiv paper, Appendix A.1](https://arxiv.org/pdf/2404.05659), the authors state that they collected and published the source data for noncommercial and research purposes in their fair-use discussion. This statement is distinct from the dataset card's MIT declaration; seek clarification before uses outside that context.

- Raw audio and transcripts remain outside Git.

## Notes for R2

VietMed-L train lacks the following original accent labels present in test: North Central Coast, South Central Coast, South West.

VietMed-L train/test share these original ICD-10 labels: M00-M99. The train recording-condition labels are Consultation, Tel; test has 7 labels. Fine-tuning evaluation may therefore include both unseen diagnostic-label groups and recording conditions; it does not isolate their causal effects.

Combining the North Central Coast and South Central Coast labels gives 3 distinct VietMed-L test speaker IDs (21 and 809 utterances respectively). Accent results for these speakers are descriptive.

## Balanced ViMD-test subset

The manifest selects 1,116 test clips: 372 in each region, one clip per distinct speaker ID. Seed: 20261227; ranking uses deterministic SHA-256 as implemented in [select_vimd_subset.py](../../scripts/select_vimd_subset.py). This is a project choice, not a subset size specified by G2.

Eligible test speaker IDs: North 528, Central 442, South 372. Test clips from any speaker ID also present in train or valid were excluded; this excluded 3 test clips.

Counts and distinct speaker IDs are equal by region; duration and provincial distribution are not guaranteed equal. The ID-only [selection](../../results/tables/vimd_test_balanced_ids.csv) and [manifest](../../results/tables/vimd_test_balanced_manifest.json) contain no transcript or audio.

The full-scan [ViMD duration audit](../../results/tables/vimd_duration_audit.json) records counts and revision; no audio or transcript is exported.
