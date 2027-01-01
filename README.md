# Vietnamese Medical Speech Recognition

## Current results

The current corrected E1 results are in [E1-corrected-20270101](results/runs/E1-corrected-20270101/). The historical E1-v02 and batch16 results predate the padding fix and are retained for comparison.

Code and experiment records for evaluating Vietnamese medical ASR on VietMed and ViMD.

For the complete list of runs, GPU, timings, commits and result locations, start with the [Experiment Overview](docs/experiment_overview.md).

1. **Week 1:** [scope, dataset statistics and 200-utterance pilot](docs/week_1/results.md). Open [01 Dataset Overview](notebooks/01_dataset_overview.ipynb) and then [02 Pilot](notebooks/02_pilot_200.ipynb).
2. **Week 2:** [three-model VietMed baseline and outstanding work](docs/week_2/results.md). Run code: [baseline_vietmed.py](scripts/baseline_vietmed.py).
3. **Text evaluation:** [normalization versions and limitations](docs/normalization_rules.md). Version 0.1 is in `src/thesis_asr/text/normalize.py`; version 0.2 is in `src/thesis_asr/text/normalize_v02.py`.

```text
docs/week_1/    Week 1 findings, dataset statistics and pilot error analysis
docs/week_2/    Week 2 baseline results and remaining work
notebooks/      Dataset overview and 200-utterance pilot
data/           Dataset download scripts
scripts/        Statistics, pilot and baseline scripts
src/            Text normalization and WER/CER utilities
results/        Experiment log, configurations and aggregate metrics
tests/          Functional tests
```

The statistics scripts are `dataset_overview.py`, `build_dataset_tables.py` and `check_vimd_speaker_overlap.py`. The two `pilot_vietmed_*.py` scripts reproduce the historical dev/test pilots. `export_r1_predictions.py` adds metadata to the R1 output. `baseline_vietmed.py` runs the week 2 models; `merge_vietmed_parts.py` validates and merges the interrupted medium run.

## Setup

Example for Python 3.12 on Linux/Colab:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. Select a PyTorch build compatible with the GPU/driver; this setup was used on a Tesla P40 and has not been verified on every platform. PhoWhisper requires approved Hugging Face access: authenticate with `hf auth login`, without placing tokens in code.

Notebook 01 reads the tracked aggregate statistics. Notebook 02 requires the VietMed cache; set `ASR_TEST_RUN` to the external output directory to inspect per-utterance predictions. Run commands are in the weekly notes.

Audio, full transcripts, credentials and per-utterance predictions stay outside Git. Instructor documents G1 and G2 are private local references and are intentionally ignored by Git.
