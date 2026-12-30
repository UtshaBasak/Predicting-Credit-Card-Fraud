# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `untrusted.py`: reads downloaded prediction files without pickle and checks each array header
  against the real file size before reading. `collect_public.py` now uses it.
- Unit tests (`pytest`) and an Atheris fuzz target for `untrusted.py`, both run in CI. Their tools
  are listed in `pyproject.toml` and locked with hashes in `uv.lock`.
- CI, CodeQL, Lint, OpenSSF Scorecard, GitGuardian and Dependabot badges in the README.
- README badges for SonarCloud code quality, scores, library versions, tooling and repository
  activity. Scores and versions are read live from the files in this repository.

### Changed

- GitGuardian scans each pull request update once instead of twice, to save API quota.
- Workflow runs on `main` are never cancelled by a later merge, so the README badges no longer show
  "failing" after two quick merges.

### Fixed

- The stack's test-order check no longer accepts a member whose test predictions are constant
  (their rank correlation is NaN, which the old `rho < 0.5` test let through).
- Files are now closed after writing, and other CodeQL findings are resolved.
- Dependabot no longer opens two identical pull requests for each `requirements.txt` update.

### Security

- `osv-scanner.toml` records why the LightGBM advisory GHSA-fhjh-xqqj-cjf5 does not affect this
  project: it needs a crafted model file, and the scripts never load one. No fixed release exists.
- CI runs Ruff and mypy from prebuilt wheels only, and the Scorecard workflow no longer uses
  `read-all` permissions.

## [1.0.0] - 2026-11-30

### Added

- Feature building with digit and value keys, target-encoded inside each fold (`train_te.py`).
- Models: plain GBDTs (`train.py`), spline logistic regression (`train_lr.py`), spline GLM and
  GLM-boost with LightGBM, XGBoost and CatBoost (`train_te.py`), RealMLP and TabM
  (`train_nn.py`), and a row language model trained from scratch (`lm_small.py`).
- Stacking of our own and public out-of-fold predictions with nested cross-validation
  (`collect_public.py`, `stack_bank.py`, `restack.sh`).
- `make_results.py`, which scores every model and writes the README results tables.
- The submitted `submission.csv` (public leaderboard AUC 0.95259).
- Project files: README, MIT licence, code of conduct, contributing and security policies,
  issue and pull request templates, CI (lint, types, Markdown), CodeQL, OpenSSF Scorecard,
  Super-Linter, GitGuardian, PR-Agent, Dependabot and pre-commit.

[Unreleased]: https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/compare/53fac9e...HEAD
[1.0.0]: https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/commits/main
