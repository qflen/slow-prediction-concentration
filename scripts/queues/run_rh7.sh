#!/bin/bash
# RH7: the all-deletion arms rerun
# with stored deletion matrices on the instance, so Table 11's Q_pair_rms column fills.
# Registered: registrations/preregister_rh7_rms_2026-09-05.md (payload copy's sha256
# echoed). Scorer committed before any cell: rh_inf_score.py batch rh7.
# Usage: run_rh7.sh gpu   (v2.5 shipped higgs, v2.5 shipped magic, v2.5 supported magic,
#                          v2.5 supported higgs, TabFM magic; cuda)
#        run_rh7.sh cpu   (Mitra magic 64-256, deterministic harness; CPU)
# The two queues may run concurrently. RESUME=1 skips arms already on disk.
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
# CPU thread cap: the container exposes the host's 128 cores while the instance has 16 vCPUs, and
# torch's default pool oversubscribes them (6 s per call instead of under 1 s, found 2026-09-05 10:25).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYTAB=$L/venvs/tabpfn/bin/python
PYTFM=$L/venvs/tabfm/bin/python
PYMIT=$L/venvs/mitra/bin/python
PYICL=$L/venvs/base/bin/python
REG=$W/payload/registrations/preregister_rh7_rms_2026-09-05.md
LOG=scripts/exp/rh7_queue_$1.log
NOTE="RH7 (priority 7 of the 2026-09-05 registrations), preregister_rh7_rms_2026-09-05.md; the cloud platform instance <INSTANCE_ID>"

manifest () { PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script "$3" --note "$NOTE; $4" || echo "MANIFEST_FAILED $2" | tee -a $LOG; }
arm () {  # arm <py> <tag> <json> <timeout s> <script> <note> <args...>
  local PY=$1 TAG=$2 OUT=$3 T=$4 SCRIPT=$5 NOTEA=$6; shift 6
  if [ "$RESUME" = "1" ] && [ -f "$OUT" ]; then echo "--- $TAG already on disk (resume); skipped" | tee -a $LOG; return 0; fi
  rm -f "$OUT" "${OUT%.json}.log"; rm -rf "${OUT%.json}_mats"
  echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=${T}s args: $*" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY $SCRIPT "$@" --store-matrix --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  [ -f "$OUT" ] && manifest "$OUT" "$TAG" "$SCRIPT" "$NOTEA"
  [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
}

echo "=== RH7 queue $1 start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG

C="--ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --device cuda"
if [ "$1" = "gpu" ]; then
  arm $PYTAB rh-v25-exact-higgs-rms  scripts/exp/rh_v25_exact_higgs_rms.json  10800 scripts/exp/influence_decay_tabpfn.py "R1 v2.5 shipped higgs k = n, scheme B, stored matrices (ask2-exact-v25-higgs protocol)" --dataset higgs --position-clean $C
  arm $PYTAB rh-v25-exact-magic-rms  scripts/exp/rh_v25_exact_magic_rms.json  10800 scripts/exp/influence_decay_tabpfn.py "R2 v2.5 shipped magic k = n (ask2-exact-v25-magic protocol)" --dataset magic --position-clean $C
  arm $PYTAB rh-v25A-exact-magic-rms scripts/exp/rh_v25A_exact_magic_rms.json 10800 scripts/exp/influence_decay_tabpfn.py "R3 v2.5 supported magic k = n (ask2-exact-v25A-magic protocol)" --dataset magic --position-clean --t9-arm A $C
  arm $PYTAB rh-v25A-exact-higgs-rms scripts/exp/rh_v25A_exact_higgs_rms.json 10800 scripts/exp/influence_decay_tabpfn.py "R4 v2.5 supported higgs k = n (a4c-exact-v25A-higgs protocol)" --dataset higgs --position-clean --t9-arm A $C
  arm $PYTFM rh-tabfm-exact-magic-rms scripts/exp/rh_tabfm_exact_magic_rms.json 10800 scripts/exp/influence_decay_tabfm.py "R5 TabFM magic k = n (c7-exact-tabfm-magic protocol)" --dataset magic $C
  echo "RH7_GPU_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
fi
if [ "$1" = "cpu" ]; then
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  echo "Mitra CPU arm: OMP_NUM_THREADS=$OMP_NUM_THREADS" | tee -a $LOG
  arm $PYMIT rh-mitra-exact-magic-rms scripts/exp/rh_mitra_exact_magic_rms.json 21600 scripts/exp/influence_decay_mitra.py "R6 Mitra magic k = n, 64-256 (mex1 protocol and window), deterministic harness" --dataset magic --ns 64 128 256 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --deterministic
  echo "RH7_CPU_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
fi
echo "=== RH7 queue $1 end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
