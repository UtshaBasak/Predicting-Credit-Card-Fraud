# Predicting Credit Card Fraud

<!-- Build and security -->
[![CI](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/actions/workflows/ci.yml/badge.svg)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/actions/workflows/ci.yml)
[![CodeQL](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/actions/workflows/codeql.yml/badge.svg)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/actions/workflows/codeql.yml)
[![Lint](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/actions/workflows/lint.yml/badge.svg)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/actions/workflows/lint.yml)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/UtshaBasak/Predicting-Credit-Card-Fraud/badge)](https://scorecard.dev/viewer/?uri=github.com/UtshaBasak/Predicting-Credit-Card-Fraud)
[![GitGuardian scan](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/actions/workflows/gitguardian.yml/badge.svg)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/actions/workflows/gitguardian.yml)
[![Dependabot](https://img.shields.io/badge/dependabot-enabled-025E8C?logo=dependabot)](.github/dependabot.yml)
[![Fuzzing: Atheris](https://img.shields.io/badge/fuzzing-Atheris-4285F4)](fuzz/fuzz_untrusted.py)
[![Secret scanning: gitleaks](https://img.shields.io/badge/gitleaks-enabled-brightgreen)](.pre-commit-config.yaml)
[![Security policy](https://img.shields.io/badge/security-policy-brightgreen)](SECURITY.md)

<!-- Code quality -->
[![Quality gate](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Security rating](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=security_rating)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Reliability rating](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=reliability_rating)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Maintainability rating](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=sqale_rating)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Vulnerabilities](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=vulnerabilities)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Bugs](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=bugs)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Code smells](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=code_smells)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Duplicated lines](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=duplicated_lines_density)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Technical debt](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=sqale_index)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)
[![Lines of code](https://sonarcloud.io/api/project_badges/measure?project=UtshaBasak_Predicting-Credit-Card-Fraud&metric=ncloc)](https://sonarcloud.io/summary/new_code?id=UtshaBasak_Predicting-Credit-Card-Fraud)

<!-- Package -->
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Kaggle: Playground S6E11](https://img.shields.io/badge/Kaggle-Playground%20S6E11-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Nested CV AUC](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Fresults%2Fstack_cv.csv&search=0%5C.1%2C%5Cd%2B%2C%28%5B%5Cd.%5D%2B%29&replace=%241&label=nested%20CV%20AUC&color=success)](#results)
[![Public leaderboard AUC](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Fresults%2Fkaggle_submissions.csv&search=2026-11-19%2019%3A26.%2A%3F%280%5C.95%5Cd%2B%29&replace=%241&label=public%20LB%20AUC&color=20BEFF&logo=kaggle&logoColor=white)](#results)
[![Status: final](https://img.shields.io/badge/status-final-blue)](CHANGELOG.md)
[![Platform: Windows](https://img.shields.io/badge/platform-Windows-0078D4)](#limitations)

<!-- Libraries (versions read from requirements.txt) -->
[![scikit-learn](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=scikit-learn%3D%3D%28%5CS%2B%29&replace=%241&label=scikit-learn&color=F7931E&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=lightgbm%3D%3D%28%5CS%2B%29&replace=%241&label=LightGBM&color=2C7A3F)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=xgboost%3D%3D%28%5CS%2B%29&replace=%241&label=XGBoost&color=337AB7)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=catboost%3D%3D%28%5CS%2B%29&replace=%241&label=CatBoost&color=FFCC00)](https://catboost.ai/)
[![PyTorch](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=torch%3D%3D%28%5CS%2B%29&replace=%241&label=PyTorch&color=EE4C2C&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![pytabkit](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=pytabkit%3D%3D%28%5CS%2B%29&replace=%241&label=pytabkit&color=6A5ACD)](https://github.com/dholzmueller/pytabkit)
[![NumPy](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=numpy%3D%3D%28%5CS%2B%29&replace=%241&label=NumPy&color=013243&logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=pandas%3D%3D%28%5CS%2B%29&replace=%241&label=pandas&color=150458&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2FUtshaBasak%2FPredicting-Credit-Card-Fraud%2Fmain%2Frequirements.txt&search=scipy%3D%3D%28%5CS%2B%29&replace=%241&label=SciPy&color=8CAAE6&logo=scipy&logoColor=white)](https://scipy.org/)

<!-- Tooling and conventions -->
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2A6DB2)](https://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit&logoColor=white)](.pre-commit-config.yaml)
[![Conventional Commits](https://img.shields.io/badge/Conventional%20Commits-1.0.0-FE5196?logo=conventionalcommits&logoColor=white)](https://www.conventionalcommits.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Tested with pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/test_untrusted.py)
[![markdownlint](https://img.shields.io/badge/markdownlint-enabled-000000?logo=markdown&logoColor=white)](.markdownlint-cli2.jsonc)
[![Contributor Covenant 2.1](https://img.shields.io/badge/Contributor%20Covenant-2.1-4BAAAA?logo=contributorcovenant&logoColor=white)](CODE_OF_CONDUCT.md)
[![Keep a Changelog 1.1.0](https://img.shields.io/badge/Keep%20a%20Changelog-1.1.0-E05735?logo=keepachangelog&logoColor=white)](CHANGELOG.md)
[![Semantic Versioning 2.0.0](https://img.shields.io/badge/SemVer-2.0.0-3F4551?logo=semver&logoColor=white)](https://semver.org/spec/v2.0.0.html)

<!-- Repository -->
[![Last commit](https://img.shields.io/github/last-commit/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/commits/main)
[![Commit activity](https://img.shields.io/github/commit-activity/m/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/graphs/commit-activity)
[![Open issues](https://img.shields.io/github/issues/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/issues)
[![Open pull requests](https://img.shields.io/github/issues-pr/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/pulls)
[![Closed pull requests](https://img.shields.io/github/issues-pr-closed/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/pulls?q=is%3Apr+is%3Aclosed)
[![Discussions](https://img.shields.io/github/discussions/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/discussions)
[![Top language](https://img.shields.io/github/languages/top/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud)
[![Code size](https://img.shields.io/github/languages/code-size/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud)
[![Repository size](https://img.shields.io/github/repo-size/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud)
[![Created](https://img.shields.io/github/created-at/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/commits/main)
[![Stars](https://img.shields.io/github/stars/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud)
[![Forks](https://img.shields.io/github/forks/UtshaBasak/Predicting-Credit-Card-Fraud)](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/forks)

**A stacked ensemble that predicts credit card fraud for the Kaggle Playground Series S6E11
competition.**

This repository holds the full code behind one competition entry: feature building, the models,
the stacker and the submitted predictions. It is written for anyone who wants to see what worked
on this dataset, or to rerun it. The code is under the MIT licence: you may reuse it if you keep
the copyright notice.

> **Status: v1.0.0, final.** The scripts below produced the submitted `submission.csv` (public
> leaderboard AUC 0.95259). See the [CHANGELOG](CHANGELOG.md); there is no further roadmap.

## Quick start

```bash
pip install -r requirements.txt
# put train.csv, test.csv, sample_submission.csv and credit_card_fraud_2026.csv in this folder
python train_te.py glm glmb xglmb cglmb   # best single models -> oof/
bash restack.sh                           # stack everything in oof/ (+ public/) -> submission
```

## Contents

- [What it does](#what-it-does)
- [Install](#install)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Results](#results)
- [Privacy and safety](#privacy-and-safety)
- [Limitations](#limitations)
- [Development](#development)
- [Security](#security)
- [License](#license)

## What it does

The competition asks for the probability that each card transaction is fraud (`is_fraud`), scored
by ROC-AUC. The data is synthetic: a generator was trained on the original "Credit Card Fraud
Detection 2026" dataset. These scripts:

- train about 24 models on the competition's `train.csv`, all on the same 5 folds;
- use the original dataset only for extra features (for example, whether a value also appears in
  it), never as validation rows;
- stack the out-of-fold predictions with a logistic regression, scored by nested cross-validation;
- write `submission.csv` with one prediction for every `test.csv` id.

## Install

Python 3.13 on Windows was used. The language model needs a CUDA GPU; everything else runs on the
CPU.

```bash
pip install -r requirements.txt
```

The data is not in this repository, because Kaggle's terms do not allow redistributing it.
Download these into the repository root:

| File | Source |
| --- | --- |
| `train.csv`, `test.csv`, `sample_submission.csv` | The [competition data page](https://www.kaggle.com/competitions/playground-series-s6e11/data) |
| `credit_card_fraud_2026.csv` | The original "Credit Card Fraud Detection 2026" dataset on Kaggle |

Optional: the stack also uses public out-of-fold prediction files that other competitors shared on
Kaggle. To fetch them, install the Kaggle CLI, add your API token to `~/.kaggle/`, and run
`download_public.ps1` (PowerShell). They land in `public/`. Without them, the stack uses only the
models in `oof/`.

## Usage

Each training script writes `oof/<name>_oof.npy` (out-of-fold predictions for the training rows)
and `oof/<name>_test.npy` (predictions for the test rows).

| Command | What it trains | Time on the test machine |
| --- | --- | --- |
| `python train.py lgb xgb cb lgb_d2` | Plain GBDTs. Options: `FE=freq,numcat,origte`, `ORIG=1`, `TAG=_x` | Not recorded |
| `python train_lr.py` | Spline logistic regression | Not recorded |
| `python train_te.py glm glmb xglmb cglmb` | Target-encoded GLM and the GLM-boost models. Options: `SEED`, `TAG`, `THREADS` | 20 to 50 minutes per model |
| `python train_nn.py realmlp --epochs 24` | RealMLP on the CPU | About 2 hours |
| `python train_nn.py tabm --epochs 3 --lr 1e-3` | TabM on the CPU | About 3 hours |
| `AMP=0 python lm_small.py run --epochs 8` | Row language model on the GPU (`AMP=0` for GPUs with slow fp16) | About 10 hours on a GTX 1650 |
| `bash restack.sh` | Collects `oof/` and `public/` into `bank.npz`, stacks them, and replaces `submission.csv` only if the nested CV beats `BEST` (default 0.95243) | About 5 minutes |
| `python make_results.py` | Scores every model and rewrites the results table below | Seconds |

`lm_check.py` is a one-fold learning check for the language model.

## How it works

1. **Digit and value keys.** The generator leaves label signal in exact values and digit patterns:
   cents, leading digits, number length and rounding. `train_te.py` builds 76 such keys on the
   train and test rows together. It target-encodes them inside each training fold with
   scikit-learn's `TargetEncoder`, so held-out rows never see their own labels. It adds value
   counts and flags for values found in the original dataset.
2. **Spline GLM.** Logistic regression over spline-transformed numbers, one-hot categories and
   the encoded keys.
3. **GLM-boost.** Shallow gradient-boosted trees that start from the GLM's output and learn only
   a correction: LightGBM with 4 leaves, XGBoost with depth 2, CatBoost with depth 4. These are
   the strongest single models.
4. **Other model types** for variety: plain GBDTs, RealMLP and TabM (via `pytabkit`), and a small
   transformer trained from scratch on rows written as text, label first, scored under both
   labels.
5. **Stacking.** `collect_public.py` gathers our predictions and the public ones into `bank.npz`,
   after checks on length, values and test-set agreement. It drops files whose names show they
   were tuned on the leaderboard (`anchor`, `stack`, `blend`, `board`, `steer`). `stack_bank.py`
   turns each member into logit-ranks and fits an L2 logistic regression. Its score is nested CV
   on a different fold split (`random_state=7`), so the stacker is never scored on rows it was
   fitted on.

## Results

These tables are written by `make_results.py` from `oof/`, `results/stack_cv.csv` and
`results/kaggle_submissions.csv`.

<!-- results:start -->

| Model | Out-of-fold AUC |
| --- | --- |
| CatBoost GLM-boost (depth 4) (`te_cglmb_art`) | 0.95080 |
| LightGBM GLM-boost (4 leaves) (`te_glmb_art`) | 0.95078 |
| XGBoost GLM-boost (depth 2) (`te_xglmb_art`) | 0.95074 |
| Spline GLM + target-encoded keys (`te_glm_art`) | 0.95045 |
| LightGBM, depth 2 (`lgb_d2`) | 0.94767 |
| LightGBM (`lgb`) | 0.94708 |
| XGBoost (`xgb`) | 0.94680 |
| TabM (`nn_tabm`) | 0.94675 |
| RealMLP (`nn_realmlp`) | 0.94636 |
| CatBoost (`cb`) | 0.94590 |
| Row language model (from scratch) (`lm_small`) | 0.94409 |
| Spline logistic regression (`lr`) | 0.94346 |
| **Final stack** (191 members, C=0.1, nested CV) | **0.95243** |

<!-- results:end -->

## Privacy and safety

- The data is synthetic; no real cardholder data is involved.
- Files downloaded from other competitors are treated as untrusted. `untrusted.py` parses them
  without pickle and checks each array header against the real file size before reading, so a
  malformed file is rejected instead of crashing the run or exhausting memory. Their scripts are
  never run, and the collector runs with `python -P -E`.
- `untrusted.py` has unit tests and an [Atheris](https://github.com/google/atheris) fuzz target,
  both run in CI.
- No credentials are stored here; the Kaggle token stays in your own `~/.kaggle/` folder.

## Limitations

- The extra model types (TabM, RealMLP, the language model) and extra seeds each added 0.0001 AUC
  or less to the stack.
- Only `untrusted.py` has automated tests and fuzzing. The training and stacking scripts need the
  competition data, which cannot be shipped, so CI checks them for lint, formatting and types
  only.
- Only Windows was used to run the scripts.

## Development

```bash
pre-commit install            # optional: run the checks before each commit
pre-commit run --all-files    # Ruff, mypy, markdownlint, gitleaks and file checks
uv sync --locked              # test and fuzzing tools, from uv.lock
uv run pytest                 # unit tests for untrusted.py, on synthetic arrays
```

The fuzz target runs on Linux only, because Atheris has no Windows wheels:

```bash
PYTHONPATH=. uv run python fuzz/fuzz_untrusted.py -max_total_time=60
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how changes are made.

## Security

Please report security problems privately, as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE).
