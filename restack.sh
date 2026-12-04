#!/usr/bin/env bash
# Rebuild bank.npz from oof/ + public/, stack it into submission_candidate.csv, and replace submission.csv
# only if the candidate is well-formed and its nested CV beats BEST (the score of the current submission).
set -e
cd "$(dirname "$0")"
BEST=${BEST:-0.95243}
python -P -E collect_public.py
OUT=submission_candidate.csv python -P -E stack_bank.py | tee restack.log
BEST=$BEST python -P -E - <<'PY'
import os, re, shutil, numpy as np, pandas as pd
old = float(os.environ['BEST'])
new = max(float(s) for s in re.findall(r'nested CV ([0-9.]+)', open('restack.log').read()))
c = pd.read_csv('submission_candidate.csv'); s = pd.read_csv('sample_submission.csv')
ok = len(c) == len(s) and (c.id.values == s.id.values).all() and c.is_fraud.between(0, 1).all() and np.isfinite(c.is_fraud).all()
print(f'nested CV {new:.5f} vs current {old:.5f}, format ok={ok}')
if ok and new > old: shutil.copy('submission_candidate.csv', 'submission.csv'); print('replaced submission.csv')
else: print('kept submission.csv')
PY
