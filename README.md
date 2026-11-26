# Load or the Clock? Code & Reproduction Guide

Source code for **"Load or the Clock? A Validated Trust Check and a Fix for Cross-Driver Cognitive-Load Accuracy"**.

This repository contains:
- **Trust check (`exp/trust/`):** The four diagnostic tests (**D** design order, **S** shuffled block labels, **R** rest-only LOSO, **T** drift-only transfer with drift share), permutation nulls, verdict rules, synthetic ground-truth validation (`synth.py`), 8 misspecified stress scenarios (`synth2.py`), INLP/feature-removal bounds (`drift_removed.py`), and real-data audit scripts (`run_real.py`).
- **Virtual counterbalancing (`exp/feat/counterbalance*.py`, `exp/rac/rac.py --cb`):** Training-time drift-swapping fix evaluated with clock scramble, rest-break classification, placebo arm, synthetic stress scenarios, and planted-time-label controls.
- **Models & baselines (`exp/rac/rac.py`, `exp/feat/`):** Per-modality 1D-CNN + cross-modal Transformer (`--arch transformer`), Lee et al. (2026) TCN/PreAct-ResNet/ECA re-implementation (`--arch lee`), 116-feature LR/RF/HGB pipelines (`feat.py`), episodic prototypical few-shot calibration (`fewshot_meta.py`), and rest-anchoring designs (Z, embedding anchor, rest-level FiLM, BCM, jitter, AdaBN, session/calm z-scoring).
- **Dataset builders (`exp/data/`) & statistical/figure scripts (`exp/analysis/`).**

---

## 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you run commands from outside the repo root or want a custom data location, set `REPO_ROOT=/path/to/this/repo` (defaults automatically to the repo root).

---

## 2. Quick Verification (No External Datasets Required)

All synthetic validations and trust-check unit tests run out of the box on CPU:

```bash
# 1) Trust-check known-answer tests (5 ground-truth verdict cases + helper/shuffle invariants; ~5 min)
python3 -I exp/trust/test_trustcheck.py

# 2) Quick synthetic validation smoke test (full paper grid: --reps 12 --null_reps 30)
TRUST_NPERM=40 python3 -I exp/trust/synth.py --reps 2 --null_reps 5 --jobs 4 \
  --out exp/results/trust/synth_smoke.csv

# 3) Misspecified drift & carry-over stress test smoke run (full 480-study grid: omit --scen)
TRUST_NPERM=40 python3 -I exp/trust/synth2.py --scen base,carry --jobs 4 \
  --out exp/results/trust/synth2_smoke.csv

# 4) Virtual counterbalancing + placebo on synthetic studies with known drift share
python3 -I exp/feat/counterbalance_synth.py --arms plain,cb,placebo --reps 2 \
  --out counterbalance_synth_smoke.csv
```

Stored CSV results from the paper runs are included under `exp/results/{feat,tables,trust}/`, so you can also immediately inspect and re-run post-hoc analyses:

```bash
python3 -I exp/trust/report.py
python3 -I exp/analysis/share_interval.py
python3 -I exp/analysis/threshold_sensitivity.py
```

---

## 3. Reproducing Real-Dataset Experiments

All four datasets are public; built `.npz` files go into `data_built/` (gitignored):

| Dataset | Source | Builder script |
|---|---|---|
| **CL-Drive** (21 drivers) | Borealis / DOI `10.5683/SP3/JJ2YZZ` (set `CLDRIVE_RAW` and `CLDRIVE_WIN_NPZ` or place under `data_raw/`) | `exp/data/build_cldrive_common.py`, `exp/data/build_cldrive_lee.py`, `exp/data/build_cldrive_restonly.py` |
| **COG-BCI** (29 participants) | Zenodo `7413650` (selective HTTP-range downloader included) | `exp/data/fetch_cogbci.py` then `exp/data/build_cogbci.py` |
| **WESAD** (15 subjects) | Official WESAD chest RespiBAN `.pkl` files | `exp/data/build_wesad.py`, `exp/data/build_wesad_sa.py` |
| **drivedb** (7 drives) | PhysioNet Stress Recognition in Automobile Drivers | `exp/data/build_drivedb.py`, `exp/data/build_drivedb_lastrest.py` |

See [exp/data/README_data2.md](exp/data/README_data2.md) and [exp/data/README_cogbci.md](exp/data/README_cogbci.md) for preprocessing and segmentation details.

### Classical feature pipelines, controls & virtual counterbalancing (CPU)

```bash
# Feature baselines & protocol inflation on CL-Drive, WESAD, drivedb, COG-BCI
python3 -I exp/feat/feat.py data_built/cldrive_common.npz --restonly
python3 -I exp/feat/cogbci.py data_built/cogbci_rest_windows.npz
python3 -I exp/feat/shuffle_control.py
python3 -I exp/feat/fewshot_meta.py

# Trust check on CL-Drive and COG-BCI (true labels + planted time-label confound)
python3 -I exp/trust/run_real.py --only cldrive --perm 100 --jobs 4
python3 -I exp/trust/run_real.py --only cogbci --perm 100 --jobs 4
# 10-seed check, INLP/feature-removal bounds, EDA & rest dynamics
python3 -I exp/trust/seed_check.py --seeds 0,1,2,3,4,5,6,7,8,9 --jobs 5
python3 -I exp/trust/drift_removed.py
python3 -I exp/trust/eda_levels.py
python3 -I exp/trust/rest_dynamics.py

# Virtual counterbalancing + placebo + robustness sweeps (CL-Drive & COG-BCI)
bash exp/feat/run_tests_2026-11-16.sh
bash exp/feat/run_tests_2026-11-16b.sh
```

### Deep architectures (GPU recommended)

`exp/rac/rac.py` runs both our multimodal CNN+Transformer (`--arch transformer`) and the Lee et al. (2026) re-implementation (`--arch lee`):

```bash
# Example: honest LOSO with first-rest z-scoring (Z) vs zero calibration
python3 -I exp/rac/rac.py --data cldrive_common.npz --norm train --model base --adabn --tag A_train_base
python3 -I exp/rac/rac.py --data cldrive_common.npz --norm rest --model base --adabn --tag A_rest_base

# Example: Lee et al. (2026) shuffled-block control (S) under 10-fold stratified window split
python3 -I exp/rac/rac.py --data cldrive_lee.npz --mods eeg,ecg,eda --arch lee --aux 0 --ls 0 \
  --epochs 60 --bs 64 --sched plateau --aug lee --ft '' --label selfreport --norm train \
  --split window --n_folds 10 --strat --seeds 0 --shuffle_blocks 0 --tag L_lee_self3_cv10_shuf0

# Example: raw-signal virtual counterbalancing (--cb) + clock tests (--clock_tests)
python3 -I exp/rac/rac.py --data cldrive_common.npz --norm rest --model base --ft '' \
  --cb --clock_tests --seeds 0 --tag L_tf_z_cb_s0
```

Pre-defined experiment queues and Kaggle GPU job configs live in `exp/local/` (`q*.txt`, `run_worker.sh`) and `exp/kaggle/` (`configs_*.txt`, `build_job.py`).

### Tables, statistical tests & figures

Once raw GPU results (`exp/results/raw/<slug>/res/`) and CPU results exist:

```bash
python3 -I exp/analysis/stats.py
python3 -I exp/analysis/lee_k.py
python3 -I exp/analysis/tune_summary.py
python3 -I exp/analysis/trust_numbers.py
python3 -I exp/analysis/make_tables.py
python3 -I exp/analysis/make_fix_numbers.py
python3 -I exp/analysis/make_fig_check.py
python3 -I exp/analysis/make_fig_trust.py
python3 -I exp/analysis/make_fig.py
python3 -I exp/analysis/make_fig_fix.py
```

---

## 4. Repository Layout

| Path | Contents |
|---|---|
| `exp/data/` | Dataset fetchers and window builders (`CL-Drive`, `COG-BCI`, `WESAD`, `drivedb`, rest-only & Lee-filtered variants) |
| `exp/trust/` | Trust check core (`trustcheck.py`), known-answer tests (`test_trustcheck.py`), synthetic grids (`synth.py`, `synth2.py`, `synth2_null.py`), real-data runner (`run_real.py`), INLP/feature removal & rest dynamics |
| `exp/feat/` | Hand-crafted 116-feature pipelines (`feat.py`), COG-BCI probes (`cogbci.py`), shuffle control (`shuffle_control.py`), meta-learned few-shot (`fewshot_meta.py`), virtual counterbalancing (`counterbalance.py`, `counterbalance_synth.py`) |
| `exp/rac/` | PyTorch runner (`rac.py`) for CNN+Transformer & Lee et al. (2026) architectures, rest anchoring, protocol splits, drift-only tests & raw-signal `--cb` |
| `exp/analysis/` | Statistical summaries, Holm-corrected Wilcoxon tests, conformal share intervals, threshold sensitivity, LaTeX table/macro & figure builders |
| `exp/kaggle/`, `exp/local/` | Multi-worker Kaggle kernel packer (`build_job.py`) and local GPU queue configs |
| `exp/results/` | Stored CSV results from CPU/synthetic/summary runs (`feat/`, `tables/`, `trust/`) |
