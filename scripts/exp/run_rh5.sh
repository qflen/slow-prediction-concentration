#!/bin/bash
# RH5: the unregularized logistic
# regression anchor (C = 1e6) on higgs, shipped draws (the CA grid, 64-8192, R = 48)
# and disjoint draws (the DH grid, 64-32768 R = 48, 65536 R = 24), macOS system CPU.
# Registered: registrations/preregister_rh5_logreg_c1e6_higgs_2026-09-05.md.
# Scorer entries committed before any cell: scripts/exp/rh_spread_score.py.
cd <REPO_ROOT> || exit 1
set -a; . ./.env 2>/dev/null; set +a
export HF_HUB_OFFLINE=1
PP=".:scripts/exp"
PY=.venv/bin/python
REG=registrations/preregister_rh5_logreg_c1e6_higgs_2026-09-05.md
LOG=scripts/exp/rh5_queue.log
echo "=== RH5 queue start $(date '+%Y-%m-%dT%H:%M:%S') ===" | tee -a $LOG
echo "REGISTRATION_RH5_SHA256=$(shasum -a 256 $REG | cut -d' ' -f1)  mtime $(stat -f '%Sm' -t '%Y-%m-%dT%H:%M:%S' $REG)" | tee -a $LOG
echo "GIT_HEAD=$(git rev-parse HEAD)" | tee -a $LOG
manifest () { PYTHONPATH=$PP $PY scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script scripts/exp/variance_vs_n.py \
  --note "RH5 (priority 5 of the 2026-09-05 registrations), preregister_rh5_logreg_c1e6_higgs_2026-09-05.md; laptop CPU" || echo "MANIFEST_FAILED $2" | tee -a $LOG; }

echo "--- arm A: shipped draws (CA grid)" | tee -a $LOG
OUT=scripts/exp/rh_logreg_c1e6_higgs.json; rm -f $OUT ${OUT%.json}.log
T0=$(date +%s)
PYTHONPATH=$PP timeout 1800 $PY scripts/exp/variance_vs_n.py --model classical --classical logreg --logreg-c 1e6 \
  --dataset higgs --ns 64 128 256 512 1024 2048 4096 8192 --reps 48 --n-query 50 --store-probs \
  --out $OUT --tag rh-logreg-c1e6-higgs 2>&1 | grep -v Warning | tee -a $LOG
echo "--- arm A rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - T0 ))s" | tee -a $LOG
[ -f $OUT ] && manifest $OUT rh-logreg-c1e6-higgs

echo "--- arm B: disjoint draws (DH grid), one n per invocation" | tee -a $LOG
ARM=scripts/exp/rh_logreg_c1e6_dh_higgs.json; rm -f $ARM ${ARM%.json}.log
merge () { $PY - "$1" "$2" <<'PYEOF'
import json, os, sys
arm, cell = sys.argv[1], sys.argv[2]
rows = json.load(open(arm)) if os.path.exists(arm) else []
new = json.load(open(cell)); have = {r["n"] for r in rows}
rows += [r for r in new if r["n"] not in have]; rows.sort(key=lambda r: r["n"])
json.dump(rows, open(arm, "w"), indent=2); print(f"merged {cell} -> {arm}: ns {[r['n'] for r in rows]}")
PYEOF
cat "${2%.json}.log" >> "${1%.json}.log" 2>/dev/null; }
T0=$(date +%s)
for N in 64 128 256 512 1024 2048 4096 8192 16384 32768 65536; do
  R=48; [ $N -eq 65536 ] && R=24
  CELL=${ARM%.json}_n${N}.json; rm -f $CELL ${CELL%.json}.log
  PYTHONPATH=$PP timeout 600 $PY scripts/exp/variance_vs_n.py --model classical --classical logreg --logreg-c 1e6 \
    --dataset higgs_full --disjoint --ns $N --reps $R --order-reps 8 --n-query 50 \
    --out $CELL --tag rh-logreg-c1e6-dh-higgs-n$N 2>&1 | grep -v Warning | tee -a $LOG
  RC=${PIPESTATUS[0]}
  if [ $RC -eq 0 ] && [ -f $CELL ]; then merge $ARM $CELL | tee -a $LOG; else echo "CELL_FAILED_OR_GATED n=$N rc=$RC" | tee -a $LOG; break; fi
done
echo "--- arm B wall=$(( $(date +%s) - T0 ))s" | tee -a $LOG
[ -f $ARM ] && manifest $ARM rh-logreg-c1e6-dh-higgs
echo "--- scoring" | tee -a $LOG
PYTHONPATH=$PP $PY scripts/exp/rh_spread_score.py --arms rh-logreg-c1e6-higgs rh-logreg-c1e6-dh-higgs 2>&1 | tee -a $LOG
echo "=== RH5 queue end $(date '+%Y-%m-%dT%H:%M:%S') ===" | tee -a $LOG
echo "RH5_ALL_DONE" | tee -a $LOG
