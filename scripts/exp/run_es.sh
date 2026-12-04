#!/bin/bash
# Arm ES (preregister_c10_efron_stein_2026-08-23.md): TabICLv2 Delta_rms on
# MATCHED queries (the spread instrument's 50 held-out rows, --query-mode
# unfiltered), higgs, n in {512, 1024, 2048}, k = 512 deletions, seeds 0-5,
# matrices stored. GATE CELL first: n=512 seed 0 in clean-correct mode must
# reproduce the stored RMS cell (es_score.py halts otherwise). MPS.
# Gates: 6 h whole-arm wall clock; per-invocation timeouts below; OOM
# watchdog kills at memory free < 15 percent or no CPU progress for 10 min
# (the cell is then UNEVALUABLE; never a reboot risk). RESUME=1 skips
# artifacts on disk.
cd <REPO_ROOT> || exit 1
set -a; . ./.env 2>/dev/null; set +a
export HF_HUB_OFFLINE=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.8}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.7}
PP=".:scripts/exp"
PYICL=.venv/bin/python
LOG=scripts/exp/es_queue.log
REG="preregister_c10_efron_stein_2026-08-23.md"
TARM=$(date +%s)

run_gated () {  # run_gated <timeout_s> <desc> -- <cmd...>
  local TO=$1 DESC=$2; shift 3
  if [ $(( $(date +%s) - TARM )) -ge 21600 ]; then
    echo "ES_ARM_GATE_6H: $DESC skipped $(date +%H:%M:%S)" | tee -a "$LOG"; return 1
  fi
  echo "--- $DESC start $(date +%H:%M:%S)" | tee -a "$LOG"
  local T0=$(date +%s) PID LASTCPU=0 STALL=0 FREE CPU
  PYTHONPATH=$PP "$PYICL" "$@" >> "$LOG" 2>&1 &
  PID=$!
  while kill -0 "$PID" 2>/dev/null; do
    sleep 30
    if [ $(( $(date +%s) - T0 )) -ge "$TO" ]; then
      echo "TIMEOUT_GATE: $DESC at ${TO}s; killing $PID $(date)" | tee -a "$LOG"
      kill -9 "$PID" 2>/dev/null; break
    fi
    FREE=$(memory_pressure 2>/dev/null | grep -o "free percentage: [0-9]*" | grep -o "[0-9]*$")
    if [ -n "$FREE" ] && [ "$FREE" -lt 15 ]; then
      echo "OOM_GATE: memory free ${FREE}% < 15%; killing $PID $(date)" | tee -a "$LOG"
      kill -9 "$PID" 2>/dev/null; break
    fi
    CPU=$(ps -o cputime= -p "$PID" 2>/dev/null | awk -F'[:.]' '{n=NF; s=$(n-1)+$(n-2)*60; if (n>=3) s+=$(n-2)*0; print s+0}')
    CPU=${CPU:-0}
    if [ "$CPU" -le "$LASTCPU" ]; then STALL=$((STALL+30)); else STALL=0; fi
    LASTCPU=$CPU
    if [ "$STALL" -ge 600 ]; then
      echo "STALL_GATE: no CPU progress for 10 min; killing $PID $(date)" | tee -a "$LOG"
      kill -9 "$PID" 2>/dev/null; break
    fi
  done
  wait "$PID" 2>/dev/null; local RC=$?
  echo "--- $DESC rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date +%H:%M:%S)" | tee -a "$LOG"
  return $RC
}

echo "=== ES queue start $(date) ===" | tee -a "$LOG"
echo "registration sha256: $(shasum -a 256 registrations/$REG)" | tee -a "$LOG"
echo "git HEAD: $(git rev-parse HEAD)" | tee -a "$LOG"
{
  echo "machine idle check: $(date)"
  memory_pressure | grep -i "free percentage" || echo "  memory_pressure unavailable"
  ps aux | grep -i "[p]ython" | grep -v grep || echo "  no python process"
} | tee -a "$LOG"

if [ "${RESUME:-0}" = "1" ] && [ -f scripts/exp/es_gate_higgs_mats/n512_s0.npz ]; then
  echo "--- gate cell already on disk (resume)" | tee -a "$LOG"
else
  run_gated 3600 "es-gate (clean-correct n=512 s0)" -- \
    scripts/exp/influence_decay.py --dataset higgs \
    --ns 512 --k 512 --seeds 0 --n-query 50 --store-matrix \
    --out scripts/exp/es_gate_higgs.json --tag es-gate-higgs
fi
for N in 512 1024 2048; do
  if [ "${RESUME:-0}" = "1" ] && [ -f "scripts/exp/es_tabicl_higgs_n${N}_mats/n${N}_s5.npz" ]; then
    echo "--- n=$N already on disk (resume)" | tee -a "$LOG"; continue
  fi
  run_gated 9000 "es-matched n=$N (unfiltered, seeds 0-5)" -- \
    scripts/exp/influence_decay.py --dataset higgs \
    --ns "$N" --k 512 --seeds 0 1 2 3 4 5 --n-query 50 --query-mode unfiltered \
    --store-matrix --out "scripts/exp/es_tabicl_higgs_n${N}.json" --tag es-tabicl-higgs || true
done
# consolidate: merge runner rows; hard-link per-n matrices into one mats dir
"$PYICL" - <<'PYEOF'
import json, glob, os
rows = []
for p in sorted(glob.glob("scripts/exp/es_tabicl_higgs_n*.json")):
    if p.endswith("_mats.json"): continue
    try: rows += json.load(open(p))
    except Exception as e: print(f"merge: skip {p}: {e}")
json.dump(rows, open("scripts/exp/es_tabicl_higgs.json", "w"), indent=1)
os.makedirs("scripts/exp/es_tabicl_higgs_mats", exist_ok=True)
n_l = 0
for z in glob.glob("scripts/exp/es_tabicl_higgs_n*_mats/*.npz"):
    dst = os.path.join("scripts/exp/es_tabicl_higgs_mats", os.path.basename(z))
    if not os.path.exists(dst):
        os.link(z, dst); n_l += 1
print(f"merged {len(rows)} rows; linked {n_l} matrices")
PYEOF
for J in scripts/exp/es_gate_higgs.json scripts/exp/es_tabicl_higgs.json; do
  [ -f "$J" ] && PYTHONPATH=$PP "$PYICL" scripts/exp/make_run_manifest.py --json "$J" \
    --tag "$(basename "$J" .json | tr _ -)" --script scripts/exp/influence_decay.py --note "$REG" \
    || echo "MANIFEST_FAILED $J" | tee -a "$LOG"
done
echo "ES_DONE $(date)" | tee -a "$LOG"
