# Contributing

Thanks for your interest in this project.

## What is welcome

- **Bug reports and questions:** open an issue with one of the templates.
- **Security problems:** report them privately as described in [SECURITY.md](SECURITY.md).

**Code contributions from outside the project are not accepted.** This repository records one
competition entry, so pull requests from others are closed without review. Describe the idea in
an issue instead. You are free to fork and reuse the code under the [MIT licence](LICENSE).

The rest of this page describes how the owner works on the code.

## Development setup

```bash
pip install -r requirements.txt
pip install pre-commit
pre-commit install
```

## Before opening a pull request

```bash
pre-commit run --all-files   # Ruff (lint + format), mypy, markdownlint, gitleaks, file checks
uv sync --locked             # test and fuzzing tools, from uv.lock
uv run pytest                # unit tests for untrusted.py
```

CI runs the same checks, plus a two-minute Atheris fuzz run of `untrusted.py` on Linux. If a change touches models or the stack, rerun `bash restack.sh` and
`python make_results.py`, so the results tables come from real outputs.

## Conventions

- **Branches:** one piece of work per branch, with a short descriptive name.
- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, `refactor:`, `chore:`, `ci:`).
- **Code:** formatted and linted with Ruff (`ruff.toml`), type-checked with mypy (`mypy.ini`).
- **Changelog:** add a line to `CHANGELOG.md`.

## Data rules

Never commit secrets, Kaggle tokens, the competition or original data, files downloaded from other
competitors, or generated predictions other than `submission.csv`. `.gitignore` already excludes
them.

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
