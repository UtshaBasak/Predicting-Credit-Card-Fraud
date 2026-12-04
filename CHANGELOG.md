# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- CI, CodeQL, Lint, OpenSSF Scorecard, GitGuardian and Dependabot badges in the README.

### Fixed

- Files are now closed after writing, and other CodeQL findings are resolved.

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
