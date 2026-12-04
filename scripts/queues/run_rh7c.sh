#!/bin/bash
# RH7 pre-cell addendum of 2026-09-05 12:45: the platform's k = 32 twins of
# the two shipped v2.5 rows (higgs, magic) that print as their own Table 11 rows under rule (d).
# Protocol of t9l-arm0-inf-higgs and t9l-arm0-inf-magic: shipped v2.5 default checkpoint, k = 32,
# scheme B (position-clean), n in {64,128,256,512}, seeds 0-5, 50 queries, fp32, TF32 off,
# deterministic algorithms. Scorer entries (rh_inf_score.py batch rh7, G17/G18) committed before any cell.
# Usage: run_rh7c.sh
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
PP=".:scripts/exp"
PY=$L/venvs/tabpfn/bin/python
REG=$W/payload/registrations/preregister_rh7_rms_2026-09-05.md
LOG=scripts/exp/rh7_queue_gpu_c.log
NOTE="RH7 pre-cell addendum 2026-09-05 12:45 (platform k = 32 twins), preregister_rh7_rms_2026-09-05.md; the cloud platform instance (second instance, same host)"
COMMON="--ns 64 128 256 512 --n-query 50 --seeds 0 1 2 3 4 5 --position-clean --device cuda --k 32"
arm () {  # arm <tag> <json> <dataset>
  local TAG=$1 OUT=$2 DS=$3
  rm -f "$OUT" "${OUT%.json}.log"
  echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=5400s args: --dataset $DS $COMMON" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout 5400 $PY scripts/exp/influence_decay_tabpfn.py --dataset $DS $COMMON --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  [ -f "$OUT" ] && PYTHONPATH=$PP $PY scripts/exp/make_run_manifest.py --json "$OUT" --tag "$TAG" --script scripts/exp/influence_decay_tabpfn.py --note "$NOTE; shipped v2.5 $DS k = 32 scheme B, the platform twin of the rule-d rerun row" | tee -a $LOG
  [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
}
echo "=== RH7 queue gpu-c (k = 32 twins) start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG
arm rh-v25-inf-higgs scripts/exp/rh_v25_inf_higgs.json higgs
arm rh-v25-inf-magic scripts/exp/rh_v25_inf_magic.json magic
echo "RH7_GPU_C_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
