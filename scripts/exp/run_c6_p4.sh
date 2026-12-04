#!/bin/bash
# Paired accuracy under the defingerprinted flag, twelve strip
# datasets x ns 64-512 x 6 seeds x {shipped, arm A}, first 200 test rows, cpu.
# Registration: registrations/preregister_c6_defp_accuracy_2026-08-18.md
# (runner option + scorer committed before any cell).
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PY=.venv-tabpfn/bin/python
echo "REGISTRATION_SHA256=$(shasum -a 256 registrations/preregister_c6_defp_accuracy_2026-08-18.md | cut -d' ' -f1)"
echo "QUEUE_START=$(date '+%Y-%m-%dT%H:%M:%S')"
DATASETS="electricity jm1 phoneme churn wilt credit_gmsc covertype_b pol eye_movements house_16h miniboone numerai"
T0=$(date +%s)
for DS in $DATASETS; do
  for ARM in 0 A; do
    if [ "$ARM" = "A" ]; then FLAG="--t9-arm A"; else FLAG=""; fi
    rm -f scripts/exp/dacc_${DS}_${ARM}.json scripts/exp/dacc_${DS}_${ARM}.log
    echo "=== dacc $DS arm $ARM ==="
    PYTHONPATH=. $PY scripts/exp/accuracy_vs_n.py --model tabpfn --dataset $DS \
      --ns 64 128 256 512 --seeds 0 1 2 3 4 5 --n-query 200 --device cpu $FLAG \
      --out scripts/exp/dacc_${DS}_${ARM}.json --tag dacc-${DS}-${ARM} || echo "DACC_${DS}_${ARM}_FAILED rc=$?"
    PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json scripts/exp/dacc_${DS}_${ARM}.json \
      --tag dacc-${DS}-${ARM} --script scripts/exp/accuracy_vs_n.py \
      --note "P4 paired accuracy (arm ${ARM}: 0=shipped, A=FINGERPRINT_FEATURE=False), preregister_c6_defp_accuracy_2026-08-18.md" \
      || echo "MANIFEST_${DS}_${ARM}_FAILED"
  done
  echo "DACC_${DS}_ELAPSED=$(( $(date +%s) - T0 ))"
done
echo "QUEUE_END=$(date '+%Y-%m-%dT%H:%M:%S')"
echo "DACC_ALL_DONE"
