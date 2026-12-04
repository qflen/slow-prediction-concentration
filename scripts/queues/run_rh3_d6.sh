#!/bin/bash
# RH3 arm D6 alone (supported v3, magic, k = n, stored matrices). Protocol,
# registration, scorer and pins identical to run_rh3.sh; the manifest note names the arm. Before
# this runs, instance 1's queue must have been stopped between D5 and D6 (its arm() would otherwise
# start D6 there too and remove this arm's output), and D5's manifest is then written by hand.
# Usage: run_rh3_d6.sh
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
PP=".:scripts/exp"
PY=$L/venvs/tabpfn/bin/python
REG=$W/payload/registrations/preregister_rh3_v3_deletion_2026-09-05.md
LOG=scripts/exp/rh3_queue_d6.log
CK="--ckpt tabpfn-v3-classifier-v3_default.ckpt"
COMMON="--ns 64 128 256 512 --n-query 50 --seeds 0 1 2 3 4 5 --position-clean --device cuda"
TAG=rh-v3A-exact-magic; OUT=scripts/exp/rh_v3A_exact_magic.json
if grep -q "^--- $TAG start" scripts/exp/rh3_queue.log 2>/dev/null; then echo "D6 already started by instance 1's queue; nothing to do" | tee -a $LOG; exit 0; fi
echo "=== RH3 D6 (second instance) start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG
rm -f "$OUT" "${OUT%.json}.log"; rm -rf "${OUT%.json}_mats"
echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=10800s args: --k 512 --t9-arm A --store-matrix" | tee -a $LOG
T0=$(date +%s)
PYTHONPATH=$PP timeout 10800 $PY scripts/exp/influence_decay_tabpfn.py --dataset magic $CK $COMMON --k 512 --t9-arm A --store-matrix --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
RC=${PIPESTATUS[0]}
echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
[ -f "$OUT" ] && PYTHONPATH=$PP $PY scripts/exp/make_run_manifest.py --json "$OUT" --tag "$TAG" --script scripts/exp/influence_decay_tabpfn.py \
  --note "RH3 (the 2026-09-05 registrations priorities 3 and 6): D6 supported v3, magic, k = n, scheme B, stored matrices; preregister_rh3_v3_deletion_2026-09-05.md; the cloud platform NVIDIA A100 80GB PCIe (second instance, same host), cuda, fp32, TF32 off, deterministic algorithms" | tee -a $LOG
[ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
echo "RH3_D6_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
