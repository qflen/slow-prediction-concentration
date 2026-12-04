#!/bin/bash
# RH9: TabPFN v1 on the disjoint higgs arm,
# past its pretraining cap (disclosed), on the instance's CPU in the v1 venv. Registered:
# registrations/preregister_rh9_v1_disjoint_2026-09-05.md. Scorer entry committed before any cell.
# Step 0 exports the DH pool for the v1 venv (export_v1_data.py --higgs-full, base venv), sha256 logged.
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
# CPU thread cap: the container exposes the host's 128 cores while the instance has 16 vCPUs, and
# torch's default pool oversubscribes them (6 s per call instead of under 1 s, found 2026-09-05 10:25).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 HF_HUB_OFFLINE=1
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYV1=$L/venvs/tabpfn-v1/bin/python
PYICL=$L/venvs/base/bin/python
REG=$W/payload/registrations/preregister_rh9_v1_disjoint_2026-09-05.md
LOG=scripts/exp/rh9_queue.log
echo "=== RH9 queue start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA; OMP_NUM_THREADS=$OMP_NUM_THREADS" | tee -a $LOG
if [ ! -f scripts/exp/v1_data_higgs_full.npz ]; then
  echo "--- exporting the DH pool for the v1 venv" | tee -a $LOG
  PYTHONPATH=$PP $PYICL scripts/exp/export_v1_data.py --higgs-full 2>&1 | tee -a $LOG
fi
sha256sum scripts/exp/v1_data_higgs_full.npz | tee -a $LOG
$PYV1 -c "import tabpfn, torch, numpy; print('v1 venv: tabpfn', tabpfn.__version__, 'torch', torch.__version__, 'numpy', numpy.__version__)" 2>&1 | tee -a $LOG
dh_merge () { $PYICL - "$1" "$2" <<'PYEOF'
import json, os, sys
arm, cell = sys.argv[1], sys.argv[2]
rows = json.load(open(arm)) if os.path.exists(arm) else []
new = json.load(open(cell)); have = {r["n"] for r in rows}
rows += [r for r in new if r["n"] not in have]; rows.sort(key=lambda r: r["n"])
json.dump(rows, open(arm, "w"), indent=2); print(f"merged {cell} -> {arm}: ns {[r['n'] for r in rows]}")
PYEOF
cat "${2%.json}.log" >> "${1%.json}.log" 2>/dev/null; }
have_cell () { [ -f "$1" ] && $PYICL -c "import json,sys; rows=json.load(open(sys.argv[1])); sys.exit(0 if any(r['n']==int(sys.argv[2]) for r in rows) else 1)" "$1" "$2"; }
ARM=scripts/exp/rh_v1_dh_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
cell () {  # cell <n> <reps> <order-reps> <timeout s>
  local N=$1 R=$2 OR=$3 T=$4 CELL=${ARM%.json}_n${N}.json
  if [ "$RESUME" = "1" ] && have_cell "$ARM" "$N"; then echo "--- n=$N already on disk; skipped" | tee -a $LOG; return 0; fi
  rm -f "$CELL" "${CELL%.json}.log"
  echo "--- rh-v1-dh-higgs n=$N R=$R order-reps=$OR timeout=${T}s start $(date -u '+%H:%M:%S')" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PYV1 scripts/exp/tabpfn_v1_arms.py --mode spread --dataset higgs --disjoint \
    --ns $N --reps $R --order-reps $OR --n-query 50 --out "$CELL" --tag rh-v1-dh-higgs-n$N 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  if [ $RC -eq 0 ] && [ -f "$CELL" ]; then dh_merge "$ARM" "$CELL" | tee -a $LOG; return 0; fi
  echo "CELL_FAILED_OR_GATED n=$N rc=$RC" | tee -a $LOG; return 1
}
OK=1
for N in 64 128 256 512 1024 2048 4096 8192; do cell $N 48 8 7200 || { OK=0; break; }; done
W16=99999
if [ $OK -eq 1 ]; then T0=$(date +%s); cell 16384 24 8 7200 || OK=0; W16=$(( $(date +%s) - T0 )); fi
if [ $OK -eq 1 ] && [ $W16 -lt 7200 ]; then cell 32768 16 4 7200 || true; else echo "RH9_32768_SKIPPED (gate: ok=$OK wall16384=${W16}s)" | tee -a $LOG; fi
[ -f $ARM ] && PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json $ARM --tag rh-v1-dh-higgs --script scripts/exp/tabpfn_v1_arms.py \
  --note "RH9 (priority 9 of the 2026-09-05 registrations): TabPFN v1 (0.1.8) disjoint higgs, DH grid, past the 1024-row cap, the package's gate (disclosed), preregister_rh9_v1_disjoint_2026-09-05.md; the cloud platform instance CPU" | tee -a $LOG
echo "=== RH9 queue end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
