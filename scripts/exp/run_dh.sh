#!/bin/bash
# Arm DH: the overlap-free higgs extension on disjoint supports.
# Registered: registrations/preregister_c9_disjoint_higgs_2026-08-22.md
# (sections 2-3: cells, R, order-reps, per-cell wall-clock gates).
#
# Cells run ONE n PER INVOCATION so the registered per-cell gates can be
# enforced with `timeout`; the disjoint draws at a given n depend only on the
# rng seeds 10_000 + r and the pool, never on other n, so per-n invocations are
# bit-identical to a single multi-n run. Per-n JSONs are merged into the arm's
# JSON (scripts/exp/dh_<model>_higgs.json) after each cell by dh_merge.
#
# Usage: run_dh.sh mps   (logreg then TabICLv2 then v2.5; serial on the MPS)
#        run_dh.sh mitra (the CPU arm; may run beside the MPS queue)
# RESUME=1 run_dh.sh <queue> keeps every arm JSON already on disk and skips
# the cells it already holds (the reboot of 2026-08-22 ~17:00 killed both
# queues mid-cell; a re-run cell is bit-identical, the draws being seeded).
# The MPS allocator is capped (PYTORCH_MPS_HIGH_WATERMARK_RATIO) so an
# oversized cell fails as a gated out-of-memory error instead of exhausting
# unified memory.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
export HF_HUB_OFFLINE=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.8}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.7}
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYICL=.venv/bin/python
PYTAB=.venv-tabpfn/bin/python
PYMIT=.venv-mitra/bin/python
LOG=scripts/exp/dh_queue_$1.log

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
  PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script "$3" --note "preregister_c9_disjoint_higgs_2026-08-22.md" \
    || echo "MANIFEST_FAILED $2"
}

have_cell () {  # have_cell <arm json> <n>: 0 if the merged arm JSON already holds n
  [ -f "$1" ] && $PYICL -c "import json,sys; rows=json.load(open(sys.argv[1])); sys.exit(0 if any(r['n']==int(sys.argv[2]) for r in rows) else 1)" "$1" "$2"
}

cell () {  # cell <py> <script> <model args> <n> <reps> <order-reps> <timeout s> <arm json> <tag>
  local PY=$1 SCRIPT=$2 MARGS=$3 N=$4 R=$5 OR=$6 T=$7 ARM=$8 TAG=$9
  local CELL=${ARM%.json}_n${N}.json
  if [ "$RESUME" = "1" ] && have_cell "$ARM" "$N"; then
    echo "--- $TAG n=$N already on disk (resume); skipped $(date +%H:%M:%S)" | tee -a $LOG; return 0
  fi
  rm -f "$CELL" "${CELL%.json}.log"
  echo "--- $TAG n=$N R=$R order-reps=$OR timeout=${T}s start $(date +%H:%M:%S)" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY $SCRIPT $MARGS --dataset higgs_full --disjoint \
    --ns $N --reps $R --order-reps $OR --n-query 50 --out "$CELL" --tag "$TAG-n$N" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date +%H:%M:%S)" | tee -a $LOG
  if [ $RC -eq 0 ] && [ -f "$CELL" ]; then dh_merge "$ARM" "$CELL" | tee -a $LOG; return 0; fi
  echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG
  return 1
}

echo "=== DH queue $1 start $(date) ===" | tee -a $LOG
echo "registration sha256: $(shasum -a 256 registrations/preregister_c9_disjoint_higgs_2026-08-22.md)" | tee -a $LOG
echo "git HEAD: $(git rev-parse HEAD)" | tee -a $LOG
echo "loader verification:" | tee -a $LOG
$PYICL -m ticp.data.higgs_full --verify 2>/dev/null | tee -a $LOG

if [ "$1" = "mps" ]; then
  # 1. logreg (CPU, minutes): 64..32768 at R=48, 65536 at R=24; order-reps 8
  ARM=scripts/exp/dh_logreg_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  for N in 64 128 256 512 1024 2048 4096 8192 16384 32768; do
    cell $PYICL scripts/exp/variance_vs_n.py "--model classical --classical logreg" $N 48 8 7200 $ARM dh-logreg-higgs
  done
  cell $PYICL scripts/exp/variance_vs_n.py "--model classical --classical logreg" 65536 24 8 7200 $ARM dh-logreg-higgs
  manifest $ARM dh-logreg-higgs scripts/exp/variance_vs_n.py
  echo "DH_LOGREG_DONE $(date)" | tee -a $LOG

  # 2. TabICLv2 (MPS): 64..16384 at R=24; order-reps 8; 2 h per-cell gate;
  #    32768 at R=16 only if the 16384 cell completed in under 2 h
  ARM=scripts/exp/dh_tabicl_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  OK=1
  for N in 64 128 256 512 1024 2048 4096 8192 16384; do
    T0=$(date +%s)
    cell $PYICL scripts/exp/variance_vs_n.py "--model tabicl" $N 24 8 7200 $ARM dh-tabicl-higgs || { OK=0; break; }
    W=$(( $(date +%s) - T0 ))
  done
  if [ $OK -eq 1 ] && [ $W -lt 7200 ]; then
    cell $PYICL scripts/exp/variance_vs_n.py "--model tabicl" 32768 16 4 7200 $ARM dh-tabicl-higgs || true
  else
    echo "DH_TABICL_32768_SKIPPED (gate: ok=$OK wall16384=${W}s)" | tee -a $LOG
  fi
  manifest $ARM dh-tabicl-higgs scripts/exp/variance_vs_n.py
  echo "DH_TABICL_DONE $(date)" | tee -a $LOG

  # 3. TabPFN v2.5 (MPS): 64..8192 at R=48, 16384 at R=24; order-reps 8; 2 h gate;
  #    32768 at R=16 (4 order permutations) only if 16384 completed in under 2 h
  ARM=scripts/exp/dh_v25_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  OK=1
  for N in 64 128 256 512 1024 2048 4096 8192; do
    cell $PYTAB scripts/exp/k10b_tabpfn.py "--device mps" $N 48 8 7200 $ARM dh-v25-higgs || { OK=0; break; }
  done
  W=99999
  if [ $OK -eq 1 ]; then
    T0=$(date +%s)
    cell $PYTAB scripts/exp/k10b_tabpfn.py "--device mps" 16384 24 8 7200 $ARM dh-v25-higgs || OK=0
    W=$(( $(date +%s) - T0 ))
  fi
  if [ $OK -eq 1 ] && [ $W -lt 7200 ]; then
    cell $PYTAB scripts/exp/k10b_tabpfn.py "--device mps" 32768 16 4 7200 $ARM dh-v25-higgs || true
  else
    echo "DH_V25_32768_SKIPPED (gate: ok=$OK wall16384=${W}s)" | tee -a $LOG
  fi
  manifest $ARM dh-v25-higgs scripts/exp/k10b_tabpfn.py
  echo "DH_V25_DONE $(date)" | tee -a $LOG
  echo "DH_MPS_QUEUE_DONE $(date)" | tee -a $LOG
fi

if [ "$1" = "mitra" ]; then
  # 4. Mitra (CPU, deterministic harness): 64..8192 at R=24; order-reps 8 for
  #    n <= 1024 and 2 for n >= 2048; 8192 cell gated at 4 h (fallback: R=12,
  #    the identical first 12 draws); the arm stopped at 6 h
  ARM=scripts/exp/dh_mitra_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  TARM=$(date +%s)
  for N in 64 128 256 512 1024; do
    cell $PYMIT scripts/exp/variance_vs_n.py "--model mitra" $N 24 8 7200 $ARM dh-mitra-higgs || true
  done
  for N in 2048 4096; do
    cell $PYMIT scripts/exp/variance_vs_n.py "--model mitra" $N 24 2 7200 $ARM dh-mitra-higgs || true
  done
  if [ $(( $(date +%s) - TARM )) -lt 21600 ]; then
    if ! cell $PYMIT scripts/exp/variance_vs_n.py "--model mitra" 8192 24 2 14400 $ARM dh-mitra-higgs; then
      echo "DH_MITRA_8192_GATED: rerunning the identical first 12 draws (registered fallback)" | tee -a $LOG
      cell $PYMIT scripts/exp/variance_vs_n.py "--model mitra" 8192 12 2 7200 $ARM dh-mitra-higgs || true
    fi
  else
    echo "DH_MITRA_8192_SKIPPED (arm past 6 h)" | tee -a $LOG
  fi
  manifest $ARM dh-mitra-higgs scripts/exp/variance_vs_n.py
  echo "DH_MITRA_DONE $(date)" | tee -a $LOG
fi
echo "=== DH queue $1 end $(date) ===" | tee -a $LOG
