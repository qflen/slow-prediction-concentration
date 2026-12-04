#!/bin/bash
# RH7 second GPU queue: arms R3, R4 and R5 of
# run_rh7.sh on the FIRST instance's GPU while the second instance's queue works R1 and R2, so the two
# RH7 GPU queues meet without a double run. The second instance's queue skips any arm whose JSON
# already exists (it runs with RESUME=1), so a placeholder ("[]") is written first for each
# arm that instance has not started; each arm here re-checks that instance's queue log and yields if it
# was started there, then removes its placeholder and runs. Same registration, scorer, pins
# and thread cap as run_rh7.sh; the two instances are one platform.
# Order: R5, R4, R3 (the far end of the other queue first).
# Usage: run_rh7b.sh
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
PP=".:scripts/exp"
PYTAB=$L/venvs/tabpfn/bin/python
PYTFM=$L/venvs/tabfm/bin/python
PYICL=$L/venvs/base/bin/python
REG=$W/payload/registrations/preregister_rh7_rms_2026-09-05.md
LOG=scripts/exp/rh7_queue_gpu_b.log
OTHER=scripts/exp/rh7_queue_gpu.log
NOTE="RH7 (priority 7 of the 2026-09-05 registrations), preregister_rh7_rms_2026-09-05.md; the cloud platform instance (first instance's GPU, second RH7 queue)"

manifest () { PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script "$3" --note "$NOTE; $4" || echo "MANIFEST_FAILED $2" | tee -a $LOG; }
other_has () { grep -q "^--- $1 start" $OTHER 2>/dev/null; }
arm () {  # arm <py> <tag> <json> <timeout s> <script> <note> <args...>
  local PY=$1 TAG=$2 OUT=$3 T=$4 SCRIPT=$5 NOTEA=$6; shift 6
  if other_has "$TAG"; then echo "--- $TAG started by the other instance's queue; yielded" | tee -a $LOG; return 0; fi
  rm -f "$OUT" "${OUT%.json}.log"; rm -rf "${OUT%.json}_mats"
  echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=${T}s args: $*" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY $SCRIPT "$@" --store-matrix --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  [ -f "$OUT" ] && manifest "$OUT" "$TAG" "$SCRIPT" "$NOTEA"
  [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
}

echo "=== RH7 queue gpu-b start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG
# placeholders, so the other queue's RESUME=1 check skips these three arms from now on
for pair in rh-v25A-exact-magic-rms:rh_v25A_exact_magic_rms rh-v25A-exact-higgs-rms:rh_v25A_exact_higgs_rms rh-tabfm-exact-magic-rms:rh_tabfm_exact_magic_rms; do
  TAG=${pair%%:*}; F=scripts/exp/${pair##*:}.json
  if other_has "$TAG"; then echo "placeholder not written for $TAG (the other instance started it)" | tee -a $LOG
  elif [ -f "$F" ]; then echo "placeholder not needed for $TAG ($F exists)" | tee -a $LOG
  else echo '[]' > "$F"; echo "placeholder written: $F" | tee -a $LOG; fi
done
C="--ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --device cuda"
arm $PYTFM rh-tabfm-exact-magic-rms scripts/exp/rh_tabfm_exact_magic_rms.json 10800 scripts/exp/influence_decay_tabfm.py "R5 TabFM magic k = n (c7-exact-tabfm-magic protocol)" --dataset magic $C
arm $PYTAB rh-v25A-exact-higgs-rms scripts/exp/rh_v25A_exact_higgs_rms.json 10800 scripts/exp/influence_decay_tabpfn.py "R4 v2.5 supported higgs k = n (a4c-exact-v25A-higgs protocol)" --dataset higgs --position-clean --t9-arm A $C
arm $PYTAB rh-v25A-exact-magic-rms scripts/exp/rh_v25A_exact_magic_rms.json 10800 scripts/exp/influence_decay_tabpfn.py "R3 v2.5 supported magic k = n (ask2-exact-v25A-magic protocol)" --dataset magic --position-clean --t9-arm A $C
echo "RH7_GPU_B_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
echo "=== RH7 queue gpu-b end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
