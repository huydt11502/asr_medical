# VietMed-NER alignment and MTER

This note records the alignment investigation and an exploratory MTER pilot. Official full-test MTER has not been established; the alignment procedure and treatment of incomplete labels still need review.

## Data and license

The local VietMed-NER download is revision `e3d0393c733858402a7c04228f45d351d2ce6d8f`. Its train/validation/test splits contain 4,616/1,154/3,497 rows. The compared VietMed-L test has 3,437 rows from declared revision `3cec171fa8653db0549783a47268f8680014df84`. The NER files do not include a common utterance ID.

The dataset license is **not stated clearly** in the checked [dataset card](https://huggingface.co/datasets/leduckhai/VietMed-NER), [author README](https://github.com/leduckhai/MultiMed/blob/master/VietMed-NER/README.md), or [paper](https://aclanthology.org/2025.naacl-industry.59.pdf). Public access does not establish reuse rights. Keep the data local and seek clarification before broader distribution.

## Candidate alignment

An initial strict audio check, requiring equal sample rate and dimensions and maximum decoded sample difference at most 0.0001, found 3,247 of 3,437 VietMed-L test rows with candidates. A normalized-text exact match was found for 1,084 rows. The count-only [initial summary](../../results/tables/vietmed_ner_alignment.json) documents this run.

An additional **exploratory** check on the remaining 190 rows required equal sample rate and dimensions, correlation at least 0.995 at 256 sampled positions, and whole-waveform correlation at least 0.9999. It found 187 additional rows with a single candidate. Thresholds were chosen after investigating mismatches; correlation is evidence of a similar signal, not proof of correct labels. The [correlation script](../../scripts/evaluation/audio_correlation.py) reproduced the candidate file exactly; independent checks are still needed before treating coverage as final.

| Candidate group | VietMed-L test rows |
| --- | ---: |
| One audio candidate, equal text after v0.2 | 1,083 |
| One audio candidate, different text after v0.2 | 2,350 |
| Two audio candidates | 1 |
| No audio candidate found | 3 |
| **Total** | **3,437** |

The candidate union is 3,434/3,437 (99.91%). This is **not** the rate of successfully transferred labels. One of the three without an audio candidate has exact normalized text but missing NER audio. The two-candidate case must not be counted twice.

On the original 2,172 one-to-one audio matches with differing text, a preliminary automated token-alignment screen found 1,338 rows where every labeled medical span appeared in the VietMed text, 133 with only some mapped, 35 with none mapped, 660 with no medical spans, and six with malformed BIO labels. Repeated terms, omitted text and missing annotations can still make apparently mapped spans misleading. These figures exclude the 178 additional different-text candidates from the correlation screen and the ambiguous pair. They are exploratory and do not establish usable MTER coverage.

## Leakage and proposed next steps

The initial exact-text, strict-audio and approximate-text screens found no candidate overlap between VietMed-L test and NER train/validation. Missing NER audio and altered clips can be missed. The later correlation check covered NER **test only**, so it does not strengthen the train/validation leakage conclusion.

Propose retaining candidate sentence pairs, then checking each NER medical entity span separately. Record full, uncertain and untransferable spans, duplicate candidates, text missing on either side and cases where the reference may lack annotations. Do not silently drop unmatched entities or claim a full-test MTER from a partially labeled subset. Agree on the scoring population and missing-label policy before reporting official scores.

Per-sentence transcripts, audio and detailed match tables remain outside Git. The [review notebook](../../notebooks/03_vietmed_ner_review.ipynb) illustrates the cases; clear notebook outputs before committing.

## Exploratory MTER comparison

These scores are a **pilot on automatically transferred spans, not official full-test MTER**. Both methods use the existing batch-4 predictions and v0.2. A medical span is eligible only when BIO is valid, word-wise normalization agrees with the whole NER text, and the complete span has one exact match in an equal NER/L word block and occurs once in L. Unknown or untransferred spans are omitted, not scored as correct. The omissions can bias results in either direction.

| Method | Scored sentences | Scored spans | PhoWhisper-small | PhoWhisper-medium | wav2vec2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common block | 2,131 | 3,640 | 1,149/3,640 = 31.57% | 952/3,640 = 26.15% | 1,544/3,640 = 42.42% |
| Whole sentence | 2,157 | 3,700 | 1,177/3,700 = 31.81% | 984/3,700 = 26.59% | 1,580/3,700 = 42.70% |

The common-block experiment selects the **unique longest equal NER/L word block**, projects its hypothesis from the full-sentence Levenshtein alignment, excludes insertions at the crop boundaries, and then aligns the cropped pair again. The whole-sentence experiment retains full L and prediction text and scores all eligible spans in equal blocks. For both, all syllable tokens must be equal and an insertion strictly inside a span makes it wrong. Boundary treatment and alignment ties require review; this is a proposed implementation, not an instructor-approved protocol.

The common 3,640 spans have the same correctness under both methods for small and wav2vec2; medium differs on one span. The table uses different denominators, so the two rows are not a controlled comparison of model quality. Among 3,427 unique valid sentence pairs, 4,762 source medical spans were found; **1,062 could not be transferred** by these conservative rules. This cannot measure medical terms missing from the NER transcript itself. Six rows with invalid BIO, one with multiple audio candidates, and three without audio candidates were excluded. Another 1,110 valid pairs have no source span in the eight medical categories; these do not contribute to the denominator.

The [pilot script](../../scripts/evaluation/pilot_mter.py) records hashes, method details and per-type counts. The [aggregate pilot snapshot](../../results/runs/E1-v02-batch4-analysis-20261225/metadata/mter_pilot.json) contains no transcripts; its status reflects the time of the run, before the later review. Detailed local results are in `results/local/mter_pilot_20261227/`; the CSVs contain transcripts and must remain outside Git.

The user confirmed that the 30 sampled cases were reviewed. Individual human verdicts were not recorded in the local sample CSV, so an agreement rate cannot be reconstructed from it. One **protein** case remains for instructor discussion: the term appears in both reference and prediction, but full-sentence minimum-edit alignment maps the predicted occurrence elsewhere. In the checked example, the minimum alignment has 10 edits; forcing those occurrences to align requires 11. The current code follows the minimum alignment. No score was changed.

Region/specialization breakdown, extra-term counts, missing-label policy and instructor confirmation remain outstanding.

To reproduce from the repository root, install `requirements.txt` and prepare the data outside the repository. The following PowerShell example uses an `_data` directory next to the repo; change it to an appropriate local directory if needed:

```powershell
$taskData = Join-Path (Split-Path (Get-Location).Path -Parent) "_data"
python data/download_vietmed.py --out "$taskData/vietmed"
python data/download_vietmed.py --dataset ner --out "$taskData/vietmed_ner"
$taskNer = "$taskData\vietmed_ner\e3d0393c733858402a7c04228f45d351d2ce6d8f\data\test-00000-of-00001.parquet"
$taskVietmed = "$taskData\vietmed\leduckhai___viet_med\default\0.0.0\3cec171fa8653db0549783a47268f8680014df84\viet_med-test.arrow"
$taskMatches = "$taskData\vietmed_ner\audit_e3d039_3cec17_v2\audio_matches.csv"
$taskCorrelation = "$taskData\vietmed_ner\audio_correlation_screening_local.json"
python scripts/evaluation/ner_alignment.py --ner-dir "$taskData/vietmed_ner/e3d0393c733858402a7c04228f45d351d2ce6d8f" --vietmed-test $taskVietmed --output "$taskData/vietmed_ner/audit_e3d039_3cec17_v2"
python scripts/evaluation/audio_correlation.py --ner $taskNer --vietmed-test $taskVietmed --audio-matches $taskMatches --output $taskCorrelation
python scripts/evaluation/pilot_mter.py --ner $taskNer --vietmed-test $taskVietmed --audio-matches $taskMatches --correlation-candidates $taskCorrelation --output results/local/mter_reproduction
```

The NER downloader verifies the pinned file sizes and SHA-256 hashes, then creates the manifest required by the alignment script. Audit and output destinations must not already exist. Obtain the batch-4 predictions separately through an authorized private transfer, or rerun the baseline: they are not committed. Compare recorded input hashes before comparing results. To use a different data location in notebook 03, set `THESIS_DATA_DIR` before opening the notebook; set `THESIS_REPO_DIR` if launching outside the repository tree.
