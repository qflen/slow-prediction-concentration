#!/bin/bash
# A4(a) and A4(b):
# (a) all-deletion (k = n) classical calibration: logreg and 5-NN on higgs
#     and magic, n <= 512, six seeds (preregister_a4a_kn_refit_2026-09-04.md).
# (b) paired accuracy, shipped vs FINGERPRINT_FEATURE=False, on higgs and
#     magic, n <= 512, six seeds, 200 fixed queries, CPU
#     (preregister_a4b_dacc_prod_2026-09-04.md).
# Scorers committed before any cell: kn_refit_score.py, dacc_prod_score.py.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PYR=.venv/bin/python
PYT=.venv-tabpfn/bin/python
echo "REGISTRATION_A4A_SHA256=$(shasum -a 256 registrations/preregister_a4a_kn_refit_2026-09-04.md | cut -d' ' -f1)"
echo "REGISTRATION_A4B_SHA256=$(shasum -a 256 registrations/preregister_a4b_dacc_prod_2026-09-04.md | cut -d' ' -f1)"
echo "QUEUE_START=$(date '+%Y-%m-%dT%H:%M:%S')"
T0=$(date +%s)
$PYR -c "import sklearn, numpy, pandas; print('refit env ok', sklearn.__version__)" || { echo "REFIT_ENV_FAILED"; exit 1; }

echo "=== A4(a) refits at k = n ==="
for DS in higgs magic; do
  rm -f scripts/exp/kn_refit_${DS}.json scripts/exp/kn_refit_${DS}.log
  PYTHONPATH=. $PYR scripts/exp/influence_decay_refit.py --models logreg knn --dataset $DS \
    --ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 \
    --out scripts/exp/kn_refit_${DS}.json || echo "KN_REFIT_${DS}_FAILED rc=$?"
  PYTHONPATH=. $PYR scripts/exp/make_run_manifest.py --json scripts/exp/kn_refit_${DS}.json \
    --tag kn-refit-${DS} --script scripts/exp/influence_decay_refit.py \
    --note "A4(a) exact-supremum (k = n) classical calibration, logreg and 5-NN, preregister_a4a_kn_refit_2026-09-04.md" \
    || echo "MANIFEST_KN_${DS}_FAILED"
  echo "KN_${DS}_ELAPSED=$(( $(date +%s) - T0 ))"
done

echo "=== A4(b) paired accuracy ==="
for DS in higgs magic; do
  for ARM in 0 A; do
    if [ "$ARM" = "A" ]; then FLAG="--t9-arm A"; else FLAG=""; fi
    rm -f scripts/exp/dacc_${DS}_${ARM}.json scripts/exp/dacc_${DS}_${ARM}.log
    PYTHONPATH=. $PYT scripts/exp/accuracy_vs_n.py --model tabpfn --dataset $DS \
      --ns 64 128 256 512 --seeds 0 1 2 3 4 5 --n-query 200 --device cpu $FLAG \
      --out scripts/exp/dacc_${DS}_${ARM}.json --tag dacc-${DS}-${ARM} || echo "DACC_${DS}_${ARM}_FAILED rc=$?"
    PYTHONPATH=. $PYT scripts/exp/make_run_manifest.py --json scripts/exp/dacc_${DS}_${ARM}.json \
      --tag dacc-${DS}-${ARM} --script scripts/exp/accuracy_vs_n.py \
      --note "A4(b) paired accuracy (arm ${ARM}: 0=shipped, A=FINGERPRINT_FEATURE=False), preregister_a4b_dacc_prod_2026-09-04.md" \
      || echo "MANIFEST_DACC_${DS}_${ARM}_FAILED"
  done
  echo "DACC_${DS}_ELAPSED=$(( $(date +%s) - T0 ))"
done

echo "=== scoring ==="
PYTHONPATH=. $PYR scripts/exp/kn_refit_score.py || echo "KN_SCORE_HALTED rc=$?"
PYTHONPATH=. $PYT scripts/exp/dacc_prod_score.py || echo "DACC_SCORE_FAILED rc=$?"
echo "QUEUE_END=$(date '+%Y-%m-%dT%H:%M:%S')"
echo "A4_ALL_DONE"
