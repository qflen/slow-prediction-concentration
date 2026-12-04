#!/bin/bash
# AP6 (preregister_ap6_local_refits_disjoint_2026-09-07.md): the local refits
# (sqrt(n)-NN, XGBoost, 5-NN) on the disjoint higgs draws, arm DH's grid and R schedule (48 to 8192, 24 at
# 16,384, 16 at 32,768), the spread instrument's protocol, one n per invocation, merged by n; macOS system CPU.
# Scorer committed before any cell: rh_spread_score.py (ap-knnsqrt-dh-higgs, ap-xgb-dh-higgs,
# ap-knn5-dh-higgs; unit kind flatter_set). Cap 600 s per cell, equal to the timeout below.
# Usage: scripts/exp/run_ap6.sh [knnsqrt|xgb|knn5 ...]   (default: all three, in that order)
set -uo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env 2>/dev/null; set +a
export HF_HUB_OFFLINE=1
PP=".:scripts/exp"
PY=.venv/bin/python
REG=registrations/preregister_ap6_local_refits_disjoint_2026-09-07.md
LOG=scripts/exp/ap6_queue.log
T=600
ARMS=${@:-knnsqrt xgb knn5}

dh_merge () {  # dh_merge <arm json> <cell json>
  $PY - "$1" "$2" <<'PYEOF'
import json, os, sys
arm, cell = sys.argv[1], sys.argv[2]
rows = json.load(open(arm)) if os.path.exists(arm) else []
new = json.load(open(cell))
have = {r["n"] for r in rows}
rows += [r for r in new if r["n"] not in have]
rows.sort(key=lambda r: r["n"])
json.dump(rows, open(arm, "w"), indent=2)
print(f"merged {cell} -> {arm}: ns {[r['n'] for r in rows]}")
PYEOF
  cat "${2%.json}.log" >> "${1%.json}.log" 2>/dev/null
}

cell () {  # cell <classical> <n> <reps> <arm json> <tag>
  local CL=$1 N=$2 R=$3 ARM=$4 TAG=$5
  local CELL=${ARM%.json}_n${N}.json
  rm -f "$CELL" "${CELL%.json}.log"
  echo "--- $TAG n=$N R=$R order-reps=8 timeout=${T}s start $(date '+%Y-%m-%dT%H:%M:%S%z')" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY scripts/exp/variance_vs_n.py --model classical --classical $CL --dataset higgs_full --disjoint \
    --ns $N --reps $R --order-reps 8 --n-query 50 --out "$CELL" --tag "$TAG-n$N" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date '+%H:%M:%S')" | tee -a $LOG
  if [ $RC -eq 0 ] && [ -f "$CELL" ]; then dh_merge "$ARM" "$CELL" | tee -a $LOG; return 0; fi
  echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG
  return 1
}

echo "=== AP6 queue start $(date '+%Y-%m-%dT%H:%M:%S%z') ===" | tee -a $LOG
echo "registration sha256: $(shasum -a 256 $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "GIT_HEAD=$(git rev-parse HEAD)" | tee -a $LOG
echo "loader verification:" | tee -a $LOG
PYTHONPATH=. $PY -m ticp.data.higgs_full --verify 2>/dev/null | tail -3 | tee -a $LOG
for M in $ARMS; do
  case $M in knnsqrt) CL=knnsqrt;; xgb) CL=xgb;; knn5) CL=knn;; *) echo "unknown arm $M" | tee -a $LOG; continue;; esac
  TAG=ap-$M-dh-higgs; ARM=scripts/exp/ap_${M}_dh_higgs.json
  rm -f $ARM ${ARM%.json}.log
  TARM=$(date +%s); OK=1
  for N in 64 128 256 512 1024 2048 4096 8192 16384 32768; do
    case $N in 16384) R=24;; 32768) R=16;; *) R=48;; esac
    if [ $(( $(date +%s) - TARM )) -ge 1800 ]; then echo "ARM_CAP_REACHED $TAG before n=$N (30 min)" | tee -a $LOG; OK=0; break; fi
    cell $CL $N $R $ARM $TAG || { OK=0; break; }
  done
  echo "$TAG cells complete=$OK wall=$(( $(date +%s) - TARM ))s" | tee -a $LOG
  [ -f $ARM ] && PYTHONPATH=$PP $PY scripts/exp/make_run_manifest.py --json $ARM --tag $TAG --script scripts/exp/variance_vs_n.py \
    --note "AP6 (the 2026-09-07 revision, item 1): the $CL refit on the disjoint higgs draws, arm DH's grid and R schedule, the spread instrument's protocol, laptop CPU; preregister_ap6_local_refits_disjoint_2026-09-07.md" | tee -a $LOG
done
echo "=== AP6 queue end $(date '+%Y-%m-%dT%H:%M:%S%z') ===" | tee -a $LOG
