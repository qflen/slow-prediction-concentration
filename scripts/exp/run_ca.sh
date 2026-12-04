#!/bin/bash
# Arm CA: classical refit anchors for the spread instrument (CPU, serial).
# Registered: registrations/preregister_c8_classical_spread_2026-08-22.md
cd <REPO_ROOT>
NS="64 128 256 512 1024 2048 4096 8192"
for ds in higgs magic; do
  for L in logreg knnsqrt knn xgb rf mlp; do
    echo "=== CA $L $ds $(date) ==="
    PYTHONPATH=.:scripts/exp .venv/bin/python scripts/exp/variance_vs_n.py --model classical --classical $L \
      --dataset $ds --ns $NS --reps 48 --order-reps 8 --n-query 50 --store-probs \
      --out scripts/exp/ca_${L}_${ds}.json --tag ca-$L-$ds 2>&1 | grep -v Warning
  done
done
echo "CA_QUEUE_DONE $(date)"
