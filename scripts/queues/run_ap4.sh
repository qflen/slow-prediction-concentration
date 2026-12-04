#!/bin/bash
# AP4 (the 2026-09-06 registrations, arm 4; preregister_ap4_last_cells_2026-09-05.md), the platform's part:
#   l2 : the Mitra-shuffled copy's 16,384 disjoint cell (CPU, deterministic harness; the cell JSON is
#        merged with the stored copy arm's rows and manifested on the macOS system, which holds those rows)
#   l4 : the full-scope TabICLv2 copy's deletion cells on higgs and magic (GPU, k = 32, K7/K11 protocol)
# Scorers committed before any cell: rh_spread_score.py (ap-mitra-shuf-dh-higgs), rh_inf_score.py batch ap4.
# Usage: run_ap4.sh l2 | l4
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
PP=".:scripts/exp"
PYB=$L/venvs/base/bin/python
PYMIT=$L/venvs/mitra/bin/python
REG=$W/payload/registrations/preregister_ap4_last_cells_2026-09-05.md
MODE=$1
LOG=scripts/exp/ap4_queue_$MODE.log
NOTE="AP4 (the 2026-09-06 registrations), preregister_ap4_last_cells_2026-09-05.md; platform host $(hostname)"
echo "=== AP4 queue $MODE start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
for AD in ${REG%.md}_addendum_*.md; do [ -f "$AD" ] && { echo "registration sha256: $(cat $REG $AD | sha256sum | cut -d' ' -f1)  $(basename $REG) + $(basename $AD)" | tee -a $LOG; echo "addendum sha256: $(sha256sum $AD | cut -d' ' -f1)  $(basename $AD)" | tee -a $LOG; }; done
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA; host $(hostname); nproc $(nproc)" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG
case $MODE in
l2)
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  TAG=ap-mitra-shuf-dh-higgs; CELL=scripts/exp/ap_mitra_shuf_dh_higgs_n16384.json
  rm -f $CELL ${CELL%.json}.log
  echo "--- $TAG n=16384 R=24 order-reps=2 timeout=50400s start $(date -u '+%Y-%m-%dT%H:%M:%SZ') OMP_NUM_THREADS=$OMP_NUM_THREADS" | tee -a $LOG
  T0=$(date +%s)
  PYTHONPATH=$PP timeout 50400 $PYMIT scripts/exp/variance_vs_n.py --model mitra --state-dict scripts/exp/mitra_shuffled_trunk.safetensors --dataset higgs_full --disjoint \
    --ns 16384 --reps 24 --order-reps 2 --n-query 50 --out $CELL --tag $TAG-n16384 2>&1 | grep -v Warning | tee -a $LOG
  RC=${PIPESTATUS[0]}
  echo "--- $TAG n=16384 rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  [ $RC -eq 0 ] || echo "CELL_FAILED_OR_GATED $TAG n=16384 rc=$RC" | tee -a $LOG
  echo "the cell is merged with the stored copy arm and manifested on the laptop (run_ap_laptop.sh merge-l2)" | tee -a $LOG
  ;;
l4)
  for DS in higgs magic; do
    TAG=ap-tabicl-fullshuf-inf-$DS; OUT=scripts/exp/ap_tabicl_fullshuf_inf_$DS.json
    rm -f $OUT ${OUT%.json}.log
    echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=3600s" | tee -a $LOG
    T0=$(date +%s)
    PYTHONPATH=$PP timeout 3600 $PYB scripts/exp/influence_decay.py --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt --dataset $DS --k 32 --ns 64 128 256 512 --seeds 0 1 2 3 4 5 --n-query 50 --out $OUT --tag $TAG 2>&1 | grep -v Warning | tee -a $LOG
    RC=${PIPESTATUS[0]}
    echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
    [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
    [ -f $OUT ] && PYTHONPATH=$PP $PYB scripts/exp/make_run_manifest.py --json $OUT --tag $TAG --script scripts/exp/influence_decay.py --note "$NOTE; L4 full-scope TabICLv2 copy, $DS, k = 32, six seeds, 64-512, cuda" | tee -a $LOG
  done
  ;;
*) echo "unknown mode $MODE"; exit 2;;
esac
echo "=== AP4 queue $MODE end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
