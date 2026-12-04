#!/bin/bash
# A4(c), optional: TabPFN v2.5, FINGERPRINT_FEATURE=False,
# at the all-deletion maximum (k = n) on higgs, n <= 512, six seeds, position-clean,
# MPS. Registered: preregister_a4c_v25A_exact_higgs_2026-09-04.md. Scorer
# committed before any cell: a4c_score.py.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PY=.venv-tabpfn/bin/python
echo "REGISTRATION_A4C_SHA256=$(shasum -a 256 registrations/preregister_a4c_v25A_exact_higgs_2026-09-04.md | cut -d' ' -f1)"
echo "QUEUE_START=$(date '+%Y-%m-%dT%H:%M:%S')"
T0=$(date +%s)
rm -f scripts/exp/a4c_exact_v25A_higgs.json scripts/exp/a4c_exact_v25A_higgs.log
PYTHONPATH=. $PY scripts/exp/influence_decay_tabpfn.py --dataset higgs \
  --ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --position-clean \
  --device mps --t9-arm A --out scripts/exp/a4c_exact_v25A_higgs.json \
  --tag a4c-exact-v25A-higgs || echo "A4C_FAILED rc=$?"
echo "A4C_ELAPSED=$(( $(date +%s) - T0 ))"
PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json scripts/exp/a4c_exact_v25A_higgs.json \
  --tag a4c-exact-v25A-higgs --script scripts/exp/influence_decay_tabpfn.py \
  --note "A4(c) supported configuration (FINGERPRINT_FEATURE=False) at k = n on higgs, preregister_a4c_v25A_exact_higgs_2026-09-04.md" \
  || echo "MANIFEST_A4C_FAILED"
PYTHONPATH=. $PY scripts/exp/a4c_score.py || echo "A4C_SCORE_HALTED rc=$?"
echo "QUEUE_END=$(date '+%Y-%m-%dT%H:%M:%S')"
echo "A4C_ALL_DONE"
