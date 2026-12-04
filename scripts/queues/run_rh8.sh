#!/bin/bash
# RH8: the two weight-randomized copies
# on the magic spread instrument, on the instance. Registered:
# registrations/preregister_rh8_controls_magic_spread_2026-09-05.md (payload copy's
# sha256 echoed). Scorer entries committed before any cell: rh_spread_score.py.
# Usage: run_rh8.sh cpu   (Mitra-shuffled, deterministic harness, CPU)
#        run_rh8.sh gpu   (TabICLv2 full-shuffled, cuda)
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
# CPU thread cap: the container exposes the host's 128 cores while the instance has 16 vCPUs, and
# torch's default pool oversubscribes them (6 s per call instead of under 1 s).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
PP=".:scripts/exp"
PYMIT=$L/venvs/mitra/bin/python
PYICL=$L/venvs/base/bin/python
REG=$W/payload/registrations/preregister_rh8_controls_magic_spread_2026-09-05.md
LOG=scripts/exp/rh8_queue_$1.log
NOTE="RH8 (priority 8 of the 2026-09-05 registrations), preregister_rh8_controls_magic_spread_2026-09-05.md; the cloud platform instance"
manifest () { PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script scripts/exp/variance_vs_n.py --note "$NOTE; $3" || echo "MANIFEST_FAILED $2" | tee -a $LOG; }
echo "=== RH8 queue $1 start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA" | tee -a $LOG
sha256sum scripts/exp/mitra_shuffled_trunk.safetensors scripts/exp/tabicl_v2_shuffled_full.ckpt | tee -a $LOG
C="--dataset magic --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50 --store-probs"
if [ "$1" = "cpu" ]; then
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  OUT=scripts/exp/rh_mitra_shuf_magic_var.json; rm -f $OUT ${OUT%.json}.log
  T0=$(date +%s)
  PYTHONPATH=$PP timeout 7200 $PYMIT scripts/exp/variance_vs_n.py --model mitra --state-dict scripts/exp/mitra_shuffled_trunk.safetensors $C \
    --out $OUT --tag rh-mitra-shuf-magic-var 2>&1 | grep -v Warning | tee -a $LOG
  echo "--- rh-mitra-shuf-magic-var rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - T0 ))s" | tee -a $LOG
  [ -f $OUT ] && manifest $OUT rh-mitra-shuf-magic-var "C1 Mitra shuffled-trunk copy, magic spread, deterministic harness, instance CPU"
fi
if [ "$1" = "gpu" ]; then
  OUT=scripts/exp/rh_tabicl_fullshuf_magic_var.json; rm -f $OUT ${OUT%.json}.log
  T0=$(date +%s)
  PYTHONPATH=$PP timeout 3600 $PYICL scripts/exp/variance_vs_n.py --model tabicl --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt --device cuda $C \
    --out $OUT --tag rh-tabicl-fullshuf-magic-var 2>&1 | grep -v Warning | tee -a $LOG
  echo "--- rh-tabicl-fullshuf-magic-var rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - T0 ))s" | tee -a $LOG
  [ -f $OUT ] && manifest $OUT rh-tabicl-fullshuf-magic-var "C2 TabICLv2 full-scope shuffled copy, magic spread, cuda"
fi
echo "=== RH8 queue $1 end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
