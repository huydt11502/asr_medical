# Week 1 — G1 and R1

The instructor's G1 document is maintained separately and is not committed to this repository.

1. Read the [VietMed and ViMD statistics](dataset_statistics.md) or open [notebook 01](../../notebooks/01_dataset_overview.ipynb).
2. Open the [200-utterance VietMed-test pilot](../../notebooks/02_pilot_200.ipynb): PhoWhisper-small, raw WER/CER **15.06% / 8.38%**, normalized v0.1 **11.91% / 7.55%**.
3. Read the [20 highest-WER utterance notes](pilot_error_analysis.md). Text was inspected, but the audio has not been reviewed individually. R1 incorrectly described these as “20 utterances with WER > 75%”: the highest is 75%, and none exceeds it.

| G1 task | Status |
| --- | --- |
| Download and summarize the datasets | Counts, hours, duration, accent/region and available recording-condition statistics are recorded. |
| Medical terminology statistics | Incomplete. The 12 AI-suggested examples are not a validated evaluation set; G2 recommends VietMed-NER. |
| Pilot, raw/normalized WER/CER and error notes | Completed for the first 200 test utterances. The sample contains only five speaker IDs and two accent labels and is not representative of the whole test set. |
| Read four papers | R1 reported three papers read in depth. The remaining paper still needs independent reading and verification. |
| Environment and repository | Pilot ran on the server; a private repository exists. Full Colab/Kaggle, PEFT and accelerate setup remains unverified. Confirm instructor access to the private repository. |

**Provenance:** pilot code and metrics entered Git in `a07033e` on December 22, after the run. The R1 configuration records `git_commit: null`; its recorded script and v0.1 SHA-256 values match that commit. See the [configuration, metrics and log](../../results/runs/E1-test-200-20261220/) and [experiment log](../../results/experiments.csv).

**Data:** VietMed revision `3cec171fa8653db0549783a47268f8680014df84` (MIT according to its dataset card); ViMD revision `3a5b30157034e7eadd5c75fae1a820c6f9383398` (CC BY-NC-ND 4.0 according to its dataset card). Review each license before sharing. R1 cited the wrong VietMed publication; G2 identifies Le-Duc (2024), LREC-COLING.

To rerun the pilot on Linux, after environment setup and approval for PhoWhisper-small:

```bash
python scripts/pilot_vietmed_test.py --count 200 \
  --cache "$HOME/asr_data/vietmed" --output "$HOME/asr_runs/pilot_test_200"
```

The output directory must not exist. It contains transcripts. Set `ASR_DATA_ROOT` and `ASR_TEST_RUN` to the external cache and output locations when using notebook 02.
