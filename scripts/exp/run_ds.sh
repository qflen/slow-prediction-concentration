#!/bin/bash
# Arm DS: dimension grid on Nagler's design, TabPFN v1 (pinned 0.1.8), CPU, serial.
# Registered: registrations/preregister_c8_classical_spread_2026-08-22.md section 5.
cd <REPO_ROOT>
PYV1=.venv-tabpfn-v1/bin/python
NS8="64 128 256 512 1024 2048 4096 8192"
for D in 10 28; do
  echo "=== DS d=$D $(date) ==="
  $PYV1 scripts/exp/tabpfn_v1_arms.py --mode spread --dataset synthetic --dims $D \
    --ns $NS8 --reps 48 --order-reps 8 \
    --out scripts/exp/ds_v1_var_synthetic_d${D}.json --tag ds-v1-var-synthetic-d$D \
    || echo "DS_D${D}_FAILED"
done
echo "DS_QUEUE_DONE $(date)"
