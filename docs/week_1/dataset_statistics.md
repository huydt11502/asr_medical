# VietMed-L and ViMD dataset statistics

VietMed uses train/dev/test; ViMD uses train/valid/test. VietMed duration comes from the dataset metadata; ViMD duration is derived from audio sample counts and sample rates. Rounded totals may differ.

Sources: [VietMed](https://huggingface.co/datasets/leduckhai/VietMed), [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset). Data: `results/tables/dataset_overview.json`; code: `scripts/dataset_overview.py`.

## VietMed-L

| Metric | Train | Dev / valid | Test | Total |
| --- | --- | --- | --- | --- |
| Utterances | 2,773 | 2,912 | 3,437 | 9,122 |
| Hours | 4.80 | 4.96 | 6.02 | 15.78 |
| Unique speaker IDs | 13 | 21 | 27 | 61 |
| Whitespace tokens (v0.1) | 68,776 | 70,546 | 77,492 | 216,814 |
| Unique tokens (v0.1) | 1,741 | 1,998 | 2,120 | 2,815 |

**Utterance duration**, all splits:

| Duration (seconds) | Utterances | Share |
| --- | --- | --- |
| <5 | 121 | 1.33% |
| 5-<10 | 8,965 | 98.28% |
| 10-<20 | 35 | 0.38% |
| >=20 | 1 | 0.01% |

**Accent / region labels** from the dataset:

| Label | Train | Dev / valid | Test | Total | Share | Hours |
| --- | --- | --- | --- | --- | --- | --- |
| South East | 1,406 | 1,133 | 750 | 3,289 | 36.06% | 5.63 |
| North | 1,246 | 1,323 | 693 | 3,262 | 35.76% | 5.66 |
| South West | 0 | 340 | 1,164 | 1,504 | 16.49% | 2.61 |
| South Central Coast | 0 | 0 | 809 | 809 | 8.87% | 1.42 |
| Central Highland | 121 | 116 | 0 | 237 | 2.60% | 0.41 |
| North Central Coast | 0 | 0 | 21 | 21 | 0.23% | 0.04 |

**Recording conditions** from the dataset:

| Label | Train | Dev | Test | Total | Share | Hours |
| --- | --- | --- | --- | --- | --- | --- |
| Tel | 1,188 | 1,479 | 607 | 3,274 | 35.89% | 5.56 |
| Consultation | 1,585 | 458 | 446 | 2,489 | 27.29% | 4.34 |
| Talkshow | 0 | 143 | 730 | 873 | 9.57% | 1.53 |
| Book | 0 | 832 | 0 | 832 | 9.12% | 1.47 |
| Podcast | 0 | 0 | 766 | 766 | 8.40% | 1.33 |
| Lectures | 0 | 0 | 384 | 384 | 4.21% | 0.69 |
| News | 0 | 0 | 312 | 312 | 3.42% | 0.54 |
| Diagnosis | 0 | 0 | 192 | 192 | 2.10% | 0.33 |

**Gender labels** count utterances, not individual speakers:

| Label | Train | Dev / valid | Test | Total |
| --- | --- | --- | --- | --- |
| Female | 818 | 982 | 2,322 | 4,122 |
| Male | 1,955 | 1,930 | 1,115 | 5,000 |

## ViMD

| Metric | Train | Dev / valid | Test | Total |
| --- | --- | --- | --- | --- |
| Utterances | 15,023 | 1,900 | 2,026 | 18,949 |
| Hours | 81.43 | 10.26 | 10.87 | 102.56 |
| Unique speaker IDs | 10,291 | 1,320 | 1,344 | 12,953 |
| Whitespace tokens (v0.1) | 981,391 | 125,305 | 132,471 | 1,239,167 |
| Unique tokens (v0.1) | 4,812 | 2,660 | 2,723 | 5,155 |

**Utterance duration**, all splits:

| Duration (seconds) | Utterances | Share |
| --- | --- | --- |
| <5 | 173 | 0.91% |
| 5-<10 | 1,171 | 6.18% |
| 10-<20 | 8,654 | 45.67% |
| >=20 | 8,951 | 47.24% |

**Accent / region labels** from the dataset:

| Label | Train | Dev / valid | Test | Total | Share | Hours |
| --- | --- | --- | --- | --- | --- | --- |
| North | 5,913 | 752 | 783 | 7,448 | 39.31% | 40.59 |
| Central | 4,705 | 602 | 623 | 5,930 | 31.29% | 31.47 |
| South | 4,405 | 546 | 620 | 5,571 | 29.40% | 30.50 |

**Recording conditions:** ViMD has no equivalent metadata column; its sources are described as provincial news broadcasts. Do not infer noise or equipment statistics.

**Gender labels** count utterances, not individual speakers:

| Label | Train | Dev / valid | Test | Total |
| --- | --- | --- | --- | --- |
| 0 | 4,209 | 540 | 596 | 5,345 |
| 1 | 10,814 | 1,360 | 1,430 | 13,604 |

## Interpretation and limitations

- Speaker counts use unique dataset IDs, not verified individuals. Total IDs are deduplicated across splits.

- Tokens are separated by whitespace after v0.1 normalization. They are not necessarily segmented Vietnamese words.

- ViMD gender labels are 0 = female and 1 = male according to its dataset card; counts refer to utterances.

- Region and recording-condition shares are based on utterance counts, not speakers or audio duration.

- ViMD speaker ID overlap: train–valid 0, train–test 0, valid–test 2. Matching IDs require further verification before concluding they represent the same individual.

- ViMD regional duration is derived from individual audio durations.

- Medical terminology has not yet been validated; G2 recommends VietMed-NER.
