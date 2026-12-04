#!/bin/bash
# Platform gate for the 2026-09-05 registrations instance. Reruns two
# stored TabPFN v2.5 cells on the instance from the same seeded draws, twice each,
# and compares them digit for digit to the macOS system's stored values:
#   gate A: k10c-v25-higgs, shipped draws, n = 1024, R = 48, order-reps 8
#   gate B: dh-v25-higgs, disjoint draws over higgs_full, n = 8192, R = 48, order-reps 8
# Numerics as every instance arm: TICP_PIN_NUMERICS=1 (sitecustomize: TF32 off,
# deterministic algorithms), CUBLAS_WORKSPACE_CONFIG=:4096:8, fp32, cuda.
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
# CPU thread cap: the container exposes the host's 128 cores while the instance has 16 vCPUs, and
# torch's default pool oversubscribes them (6 s per call instead of under 1 s, found 2026-09-05 10:25).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
PY=$L/venvs/tabpfn/bin/python
OUT=$W/artifacts/gate; mkdir -p $OUT
LOG=$OUT/gate_platform.log
echo "=== platform gate start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee -a $LOG
$PY -c "import torch, tabpfn; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), 'tabpfn', tabpfn.__version__)" 2>&1 | tee -a $LOG
for rep in 1 2; do
  echo "--- gate A run $rep (n=1024, R=48, order-reps 8) $(date -u '+%H:%M:%S')" | tee -a $LOG
  rm -f $OUT/gateA_run$rep.json $OUT/gateA_run$rep.log
  PYTHONPATH=. $PY scripts/exp/k10b_tabpfn.py --dataset higgs --ns 1024 --reps 48 --order-reps 8 --n-query 50 \
    --device cuda --store-probs --out $OUT/gateA_run$rep.json --tag gateA-run$rep 2>&1 | grep -v Warning | tee -a $LOG
done
for rep in 1 2; do
  echo "--- gate B run $rep (disjoint n=8192, R=48, order-reps 8) $(date -u '+%H:%M:%S')" | tee -a $LOG
  rm -f $OUT/gateB_run$rep.json $OUT/gateB_run$rep.log
  PYTHONPATH=. $PY scripts/exp/k10b_tabpfn.py --dataset higgs_full --disjoint --ns 8192 --reps 48 --order-reps 8 --n-query 50 \
    --device cuda --out $OUT/gateB_run$rep.json --tag gateB-run$rep 2>&1 | grep -v Warning | tee -a $LOG
done
echo "=== comparison A (laptop k10c-v25-higgs n=1024 vs instance) ===" | tee -a $LOG
$PY scripts/queues/compare_cells.py --ref $W/payload/ref/k10c-v25-higgs_metrics.json --new $OUT/gateA_run1.json --repeat $OUT/gateA_run2.json --n 1024 2>&1 | tee -a $LOG
echo "=== comparison B (laptop dh-v25-higgs n=8192 vs instance) ===" | tee -a $LOG
$PY scripts/queues/compare_cells.py --ref $W/payload/ref/dh-v25-higgs_n8192_metrics.json --new $OUT/gateB_run1.json --repeat $OUT/gateB_run2.json --n 8192 2>&1 | tee -a $LOG
echo "=== platform gate end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
