#!/bin/bash
# RH2: TabPFN v3 on the disjoint
# higgs arm, and the TabICLv2 disjoint grid rerun to 16,384 and 32,768, on the
# the cloud platform NVIDIA A100. Registered: registrations/preregister_rh2_v3_disjoint_higgs_2026-09-05.md
# (the macOS system's copy; its sha256 is echoed from the payload copy below).
# Protocol and gates as run_dh.sh: one n per invocation, 2 h per-cell timeout,
# an out-of-memory failure ends the arm at the last completed n; the 32,768
# cell runs only if the 16,384 cell completed in under 2 h.
# Usage: run_rh2.sh v3 | tabicl      (RESUME=1 keeps cells already on disk)
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
# CPU thread cap: the container exposes the host's 128 cores while the instance has 16 vCPUs, and
# torch's default pool oversubscribes them (6 s per call instead of under 1 s, found 2026-09-05 10:25).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')  # the RH2/RH3 manifests recorded an empty git_sha (filled post hoc, manifest_fixes.md)
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYTAB=$L/venvs/tabpfn/bin/python
PYICL=$L/venvs/base/bin/python
REG=$W/payload/registrations/preregister_rh2_v3_disjoint_higgs_2026-09-05.md
LOG=scripts/exp/rh2_queue_$1.log

dh_merge () {  # dh_merge <arm json> <cell json>
  $PYICL - "$1" "$2" <<'EOF'
import json, os, sys
arm, cell = sys.argv[1], sys.argv[2]
rows = json.load(open(arm)) if os.path.exists(arm) else []
new = json.load(open(cell))
have = {r["n"] for r in rows}
rows += [r for r in new if r["n"] not in have]
rows.sort(key=lambda r: r["n"])
json.dump(rows, open(arm, "w"), indent=2)
print(f"merged {cell} -> {arm}: ns {[r['n'] for r in rows]}")
EOF
  cat "${2%.json}.log" >> "${1%.json}.log" 2>/dev/null
}
manifest () {  # manifest <json> <tag> <script>
  PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script "$3" \
    --note "RH2 (priority 2 of the 2026-09-05 registrations), preregister_rh2_v3_disjoint_higgs_2026-09-05.md; the cloud platform NVIDIA A100 80GB PCIe, cuda, fp32, TF32 off, deterministic algorithms" \
    || echo "MANIFEST_FAILED $2"
}
have_cell () { [ -f "$1" ] && $PYICL -c "import json,sys; rows=json.load(open(sys.argv[1])); sys.exit(0 if any(r['n']==int(sys.argv[2]) for r in rows) else 1)" "$1" "$2"; }
cell () {  # cell <py> <script> <model args> <n> <reps> <order-reps> <timeout s> <arm json> <tag>
  local PY=$1 SCRIPT=$2 MARGS=$3 N=$4 R=$5 OR=$6 T=$7 ARM=$8 TAG=$9
  local CELL=${ARM%.json}_n${N}.json
  if [ "$RESUME" = "1" ] && have_cell "$ARM" "$N"; then echo "--- $TAG n=$N already on disk (resume); skipped" | tee -a $LOG; return 0; fi
  rm -f "$CELL" "${CELL%.json}.log"
  echo "--- $TAG n=$N R=$R order-reps=$OR timeout=${T}s start $(date -u '+%H:%M:%S')" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY $SCRIPT $MARGS --dataset higgs_full --disjoint \
    --ns $N --reps $R --order-reps $OR --n-query 50 --out "$CELL" --tag "$TAG-n$N" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  if [ $RC -eq 0 ] && [ -f "$CELL" ]; then dh_merge "$ARM" "$CELL" | tee -a $LOG; return 0; fi
  echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG
  return 1
}

echo "=== RH2 queue $1 start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha)" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG
PYTHONPATH=$PP $PYICL -m ticp.data.higgs_full --verify 2>/dev/null | tail -1 | tee -a $LOG

if [ "$1" = "v3" ]; then
  ARM=scripts/exp/rh_v3_dh_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  MARGS="--device cuda --ckpt tabpfn-v3-classifier-v3_default.ckpt"
  OK=1
  for N in 64 128 256 512 1024 2048 4096 8192; do
    cell $PYTAB scripts/exp/k10b_tabpfn.py "$MARGS" $N 24 8 7200 $ARM rh-v3-dh-higgs || { OK=0; break; }
  done
  W16=99999
  if [ $OK -eq 1 ]; then
    T0=$(date +%s)
    cell $PYTAB scripts/exp/k10b_tabpfn.py "$MARGS" 16384 24 8 7200 $ARM rh-v3-dh-higgs || OK=0
    W16=$(( $(date +%s) - T0 ))
  fi
  if [ $OK -eq 1 ] && [ $W16 -lt 7200 ]; then
    cell $PYTAB scripts/exp/k10b_tabpfn.py "$MARGS" 32768 16 4 7200 $ARM rh-v3-dh-higgs || true
  else
    echo "RH2_V3_32768_SKIPPED (gate: ok=$OK wall16384=${W16}s)" | tee -a $LOG
  fi
  manifest $ARM rh-v3-dh-higgs scripts/exp/k10b_tabpfn.py
  echo "RH2_V3_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
fi

if [ "$1" = "tabicl" ]; then
  ARM=scripts/exp/rh_tabicl_dh_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  MARGS="--model tabicl --device cuda"
  OK=1
  for N in 64 128 256 512 1024 2048 4096 8192; do
    cell $PYICL scripts/exp/variance_vs_n.py "$MARGS" $N 24 8 7200 $ARM rh-tabicl-dh-higgs || { OK=0; break; }
  done
  W16=99999
  if [ $OK -eq 1 ]; then
    T0=$(date +%s)
    cell $PYICL scripts/exp/variance_vs_n.py "$MARGS" 16384 24 8 7200 $ARM rh-tabicl-dh-higgs || OK=0
    W16=$(( $(date +%s) - T0 ))
  fi
  if [ $OK -eq 1 ] && [ $W16 -lt 7200 ]; then
    cell $PYICL scripts/exp/variance_vs_n.py "$MARGS" 32768 16 4 7200 $ARM rh-tabicl-dh-higgs || true
  else
    echo "RH2_TABICL_32768_SKIPPED (gate: ok=$OK wall16384=${W16}s)" | tee -a $LOG
  fi
  manifest $ARM rh-tabicl-dh-higgs scripts/exp/variance_vs_n.py
  echo "RH2_TABICL_DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a $LOG
fi
echo "=== RH2 queue $1 end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
