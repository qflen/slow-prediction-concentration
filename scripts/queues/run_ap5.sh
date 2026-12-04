#!/bin/bash
# AP5 (conditional; preregister_ap5_remainder_2026-09-05.md): the cross-row
# remainder term of Proposition 1 against n for Mitra on higgs, deterministic harness, a gated host's CPU.
# Scorer committed before the first cell: ap_remainder_score.py. Cap 6 h for the arm (the queue's timeout).
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TICP_PIN_NUMERICS=1 HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
PP=".:scripts/exp"
PYB=$L/venvs/base/bin/python
PYMIT=$L/venvs/mitra/bin/python
REG=$W/payload/registrations/preregister_ap5_remainder_2026-09-05.md
LOG=scripts/exp/ap5_queue.log
TAG=ap-remainder-mitra-higgs; OUT=scripts/exp/ap_remainder_mitra_higgs.json
echo "=== AP5 queue start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA; runner sha256 $(sha256sum scripts/exp/remainder_vs_n.py | cut -c1-16); scorer sha256 $(sha256sum scripts/exp/ap_remainder_score.py | cut -c1-16); host $(hostname); nproc $(nproc); OMP_NUM_THREADS=$OMP_NUM_THREADS" | tee -a $LOG
rm -f $OUT ${OUT%.json}.log
echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=21600s" | tee -a $LOG
T0=$(date +%s)
PYTHONPATH=$PP timeout 21600 $PYMIT scripts/exp/remainder_vs_n.py --dataset higgs --ns 64 128 256 512 1024 --seeds 0 1 2 3 4 5 --k 32 --n-query 20 --out $OUT --tag $TAG 2>&1 | grep -v Warning | tee -a $LOG
RC=${PIPESTATUS[0]}
echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
[ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
[ -f $OUT ] && PYTHONPATH=$PP $PYB scripts/exp/make_run_manifest.py --json $OUT --tag $TAG --script scripts/exp/remainder_vs_n.py --note "AP5 (the 2026-09-06 registrations, conditional), preregister_ap5_remainder_2026-09-05.md: Proposition 1's cross-row remainder against n, Mitra higgs, deterministic harness, platform host $(hostname) CPU OMP_NUM_THREADS=8" | tee -a $LOG
echo "=== AP5 queue end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
