# Security Policy

## Supported versions

Only the latest commit on `main` is supported.

| Version | Supported |
| --- | --- |
| 1.0.x (`main`) | Yes |

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report them privately through
[GitHub private vulnerability reporting](https://github.com/UtshaBasak/Predicting-Credit-Card-Fraud/security/advisories/new).
Include a description of the impact and the steps to reproduce it. You should receive an
acknowledgement within 7 days.

## Scope

The scripts read files downloaded from Kaggle, including prediction files shared by other
competitors. In scope are, for example:

- Code execution triggered by a crafted data or prediction file. The scripts load NumPy files
  with `allow_pickle=False` and never run downloaded code.
- A Kaggle token or other secret leaking into output, logs or the repository.
