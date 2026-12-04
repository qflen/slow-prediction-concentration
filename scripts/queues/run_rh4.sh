#!/bin/bash
# RH4: TabFM and Mitra on the instance.
# Registered: registrations/preregister_rh4_tabfm_mitra_2026-09-05.md (payload
# copy's sha256 echoed). Scorers committed before any cell: rh_spread_score.py (F1),
# rh_inf_score.py batch rh4 (F2 to F6).
# Usage: run_rh4.sh gpu   (F1 TabFM disjoint, F2/F3 TabFM k = 32, F4 TabFM exact higgs; cuda)
#        run_rh4.sh cpu   (F5 Mitra k = 32 higgs, F6 Mitra exact higgs with the mex1 stage rule; CPU)
# The two queues may run concurrently. RESUME=1 skips arms/cells already on disk.
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
# CPU thread cap: the container exposes the host's 128 cores while the instance has 16 vCPUs, and
# torch's default pool oversubscribes them (6 s per call instead of under 1 s).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYTFM=$L/venvs/tabfm/bin/python
PYMIT=$L/venvs/mitra/bin/python
PYICL=$L/venvs/base/bin/python
REG=$W/payload/registrations/preregister_rh4_tabfm_mitra_2026-09-05.md
LOG=scripts/exp/rh4_queue_$1.log
NOTE="RH4 (priority 4 of the 2026-09-05 registrations), preregister_rh4_tabfm_mitra_2026-09-05.md; the cloud platform instance <INSTANCE_ID>"

manifest () {  # manifest <json> <tag> <script> <note>
  PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script "$3" --note "$NOTE; $4" \
    || echo "MANIFEST_FAILED $2" | tee -a $LOG
}
dh_merge () { $PYICL - "$1" "$2" <<'EOF'
import json, os, sys
arm, cell = sys.argv[1], sys.argv[2]
rows = json.load(open(arm)) if os.path.exists(arm) else []
new = json.load(open(cell)); have = {r["n"] for r in rows}
rows += [r for r in new if r["n"] not in have]; rows.sort(key=lambda r: r["n"])
json.dump(rows, open(arm, "w"), indent=2); print(f"merged {cell} -> {arm}: ns {[r['n'] for r in rows]}")
EOF
cat "${2%.json}.log" >> "${1%.json}.log" 2>/dev/null; }
have_cell () { [ -f "$1" ] && $PYICL -c "import json,sys; rows=json.load(open(sys.argv[1])); sys.exit(0 if any(r['n']==int(sys.argv[2]) for r in rows) else 1)" "$1" "$2"; }
cell () {  # cell <n> <reps> <order-reps> <timeout s> <arm json> <tag>
  local N=$1 R=$2 OR=$3 T=$4 ARM=$5 TAG=$6
  local CELL=${ARM%.json}_n${N}.json
  if [ "$RESUME" = "1" ] && have_cell "$ARM" "$N"; then echo "--- $TAG n=$N already on disk (resume); skipped" | tee -a $LOG; return 0; fi
  rm -f "$CELL" "${CELL%.json}.log"
  echo "--- $TAG n=$N R=$R order-reps=$OR timeout=${T}s start $(date -u '+%H:%M:%S')" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PYTFM scripts/exp/variance_vs_n.py --model tabfm --device cuda --dataset higgs_full --disjoint \
    --ns $N --reps $R --order-reps $OR --n-query 50 --out "$CELL" --tag "$TAG-n$N" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  if [ $RC -eq 0 ] && [ -f "$CELL" ]; then dh_merge "$ARM" "$CELL" | tee -a $LOG; return 0; fi
  echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG; return 1
}
inf_arm () {  # inf_arm <py> <tag> <json> <timeout s> <note> <args...>
  local PY=$1 TAG=$2 OUT=$3 T=$4 NOTEA=$5; shift 5
  if [ "$RESUME" = "1" ] && [ -f "$OUT" ]; then echo "--- $TAG already on disk (resume); skipped" | tee -a $LOG; return 0; fi
  rm -f "$OUT" "${OUT%.json}.log"; rm -rf "${OUT%.json}_mats"
  echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=${T}s args: $*" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY "$@" --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
}

echo "=== RH4 queue $1 start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG

if [ "$1" = "gpu" ]; then
  ARM=scripts/exp/rh_tabfm_dh_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  OK=1
  for N in 64 128 256 512 1024 2048 4096 8192; do cell $N 24 8 7200 $ARM rh-tabfm-dh-higgs || { OK=0; break; }; done
  W16=99999
  if [ $OK -eq 1 ]; then T0=$(date +%s); cell 16384 24 8 7200 $ARM rh-tabfm-dh-higgs || OK=0; W16=$(( $(date +%s) - T0 )); fi
  if [ $OK -eq 1 ] && [ $W16 -lt 7200 ]; then cell 32768 16 4 7200 $ARM rh-tabfm-dh-higgs || true; else echo "RH4_TABFM_32768_SKIPPED (gate: ok=$OK wall16384=${W16}s)" | tee -a $LOG; fi
  [ -f $ARM ] && manifest $ARM rh-tabfm-dh-higgs scripts/exp/variance_vs_n.py "F1 TabFM disjoint higgs, DH grid, R = 24, cuda fp32"
  echo "RH4_F1_DONE $(date -u '+%H:%M:%S')" | tee -a $LOG

  C="--ns 64 128 256 512 --n-query 50 --seeds 0 1 2 3 4 5 --device cuda"
  inf_arm $PYTFM rh-tabfm-inf-higgs scripts/exp/rh_tabfm_inf_higgs.json 5400 "F2" scripts/exp/influence_decay_tabfm.py --dataset higgs --k 32 $C
  [ -f scripts/exp/rh_tabfm_inf_higgs.json ] && manifest scripts/exp/rh_tabfm_inf_higgs.json rh-tabfm-inf-higgs scripts/exp/influence_decay_tabfm.py "F2 TabFM higgs k = 32 with probability-scale twins (K7 protocol, instance)"
  inf_arm $PYTFM rh-tabfm-inf-magic scripts/exp/rh_tabfm_inf_magic.json 5400 "F3" scripts/exp/influence_decay_tabfm.py --dataset magic --k 32 $C
  [ -f scripts/exp/rh_tabfm_inf_magic.json ] && manifest scripts/exp/rh_tabfm_inf_magic.json rh-tabfm-inf-magic scripts/exp/influence_decay_tabfm.py "F3 TabFM magic k = 32 with probability-scale twins (K11 protocol, instance)"
  inf_arm $PYTFM rh-tabfm-exact-higgs scripts/exp/rh_tabfm_exact_higgs.json 10800 "F4" scripts/exp/influence_decay_tabfm.py --dataset higgs --k 512 --store-matrix $C
  [ -f scripts/exp/rh_tabfm_exact_higgs.json ] && manifest scripts/exp/rh_tabfm_exact_higgs.json rh-tabfm-exact-higgs scripts/exp/influence_decay_tabfm.py "F4 TabFM higgs k = n, stored matrices (arm-D protocol, dataset higgs)"
  echo "RH4_GPU_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
fi

if [ "$1" = "cpu" ]; then
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  echo "Mitra CPU arms: OMP_NUM_THREADS=$OMP_NUM_THREADS; nproc $(nproc)" | tee -a $LOG
  CM="--dataset higgs --n-query 50 --seeds 0 1 2 3 4 5 --deterministic"
  inf_arm $PYMIT rh-mitra-inf-higgs scripts/exp/rh_mitra_inf_higgs.json 7200 "F5" scripts/exp/influence_decay_mitra.py --ns 64 128 256 512 --k 32 $CM
  [ -f scripts/exp/rh_mitra_inf_higgs.json ] && manifest scripts/exp/rh_mitra_inf_higgs.json rh-mitra-inf-higgs scripts/exp/influence_decay_mitra.py "F5 Mitra higgs k = 32, deterministic harness (K13 P-e protocol, instance CPU)"
  # F6 stage 1 (64-256), then the mex1 stage-2 rule for n = 512
  T0=$(date +%s)
  inf_arm $PYMIT rh-mitra-exact-higgs scripts/exp/rh_mitra_exact_higgs.json 14400 "F6 stage 1" scripts/exp/influence_decay_mitra.py --ns 64 128 256 --k 512 --store-matrix $CM
  S1=$(( $(date +%s) - T0 ))
  S256=$($PYICL -c "import json,sys; r=[x for x in json.load(open('scripts/exp/rh_mitra_exact_higgs.json')) if x['n']==256]; print(sum(x['sec_per_call'] for x in r)/len(r) if r else 1e9)")
  PROJ=$($PYICL -c "print(6*514*2.0*float('$S256'))")
  echo "F6 stage 1 wall ${S1}s; s_256=${S256}s per call; stage-2 projection ${PROJ}s (rule: stage1 <= 9000 s AND projection <= 14400 s)" | tee -a $LOG
  if [ $S1 -le 9000 ] && $PYICL -c "import sys; sys.exit(0 if float('$PROJ') <= 14400 else 1)"; then
    echo "F6 stage 2 (n = 512) LAUNCHES under the mex1 rule" | tee -a $LOG
    rm -f scripts/exp/rh_mitra_exact_higgs_s2.json scripts/exp/rh_mitra_exact_higgs_s2.log
    PYTHONPATH=$PP timeout 21600 $PYMIT scripts/exp/influence_decay_mitra.py --ns 512 --k 512 --store-matrix $CM \
      --out scripts/exp/rh_mitra_exact_higgs_s2.json --tag rh-mitra-exact-higgs 2>&1 | grep -v Warning | tee -a $LOG
    if [ -f scripts/exp/rh_mitra_exact_higgs_s2.json ]; then
      $PYICL - <<'EOF'
import json, shutil, os
a = json.load(open("scripts/exp/rh_mitra_exact_higgs.json")); b = json.load(open("scripts/exp/rh_mitra_exact_higgs_s2.json"))
a += b; a.sort(key=lambda r: (r["n"], r["seed"])); json.dump(a, open("scripts/exp/rh_mitra_exact_higgs.json", "w"), indent=2)
src, dst = "scripts/exp/rh_mitra_exact_higgs_s2_mats", "scripts/exp/rh_mitra_exact_higgs_mats"
if os.path.isdir(src):
    for f in os.listdir(src): shutil.move(os.path.join(src, f), os.path.join(dst, f))
print(f"stage 2 merged: {len(a)} rows")
EOF
      cat scripts/exp/rh_mitra_exact_higgs_s2.log >> scripts/exp/rh_mitra_exact_higgs.log
    fi
  else
    echo "F6 stage 2 DESCOPED under the mex1 rule (window 64-256, disclosed)" | tee -a $LOG
  fi
  [ -f scripts/exp/rh_mitra_exact_higgs.json ] && manifest scripts/exp/rh_mitra_exact_higgs.json rh-mitra-exact-higgs scripts/exp/influence_decay_mitra.py "F6 Mitra higgs k = n, deterministic harness, stored matrices (mex1 protocol and stage rule, instance CPU)"
  echo "RH4_CPU_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
fi
echo "=== RH4 queue $1 end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
