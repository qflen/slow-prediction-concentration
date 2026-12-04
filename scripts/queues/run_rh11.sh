#!/bin/bash
# RH11 (the 2026-09-05 registrations extra 11): TabPFN v3 at the all-deletion maximum on higgs,
# registered in preregister_rh11_v3_exact_higgs_2026-09-05.md before any cell; scorer batch rh11
# committed before any cell. The D5/D6 protocol on higgs. Usage: run_rh11.sh shipped | supported
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
PP=".:scripts/exp"
PY=$L/venvs/tabpfn/bin/python
REG=$W/payload/registrations/preregister_rh11_v3_exact_higgs_2026-09-05.md
LOG=scripts/exp/rh11_queue_$1.log
CK="--ckpt tabpfn-v3-classifier-v3_default.ckpt"
COMMON="--dataset higgs --ns 64 128 256 512 --n-query 50 --seeds 0 1 2 3 4 5 --position-clean --device cuda --k 512 --store-matrix"
if [ "$1" = "shipped" ]; then TAG=rh-v3-exact-higgs; OUT=scripts/exp/rh_v3_exact_higgs.json; EXTRA=""; NOTE="V1 shipped v3, higgs, k = n, scheme B, stored matrices"; fi
if [ "$1" = "supported" ]; then TAG=rh-v3A-exact-higgs; OUT=scripts/exp/rh_v3A_exact_higgs.json; EXTRA="--t9-arm A"; NOTE="V2 supported v3 (FINGERPRINT_FEATURE=False), higgs, k = n, scheme B, stored matrices"; fi
echo "=== RH11 queue $1 start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG
rm -f "$OUT" "${OUT%.json}.log"; rm -rf "${OUT%.json}_mats"
echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=10800s args: $CK $COMMON $EXTRA" | tee -a $LOG
T0=$(date +%s)
PYTHONPATH=$PP timeout 10800 $PY scripts/exp/influence_decay_tabpfn.py $CK $COMMON $EXTRA --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
RC=${PIPESTATUS[0]}
echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
[ -f "$OUT" ] && PYTHONPATH=$PP $PY scripts/exp/make_run_manifest.py --json "$OUT" --tag "$TAG" --script scripts/exp/influence_decay_tabpfn.py --note "RH11 (the 2026-09-05 registrations extra 11): $NOTE; preregister_rh11_v3_exact_higgs_2026-09-05.md; the cloud platform NVIDIA A100 80GB PCIe (two instances, one host), cuda, fp32, TF32 off, deterministic algorithms" | tee -a $LOG
[ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
echo "RH11_${1}_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
