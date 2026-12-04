#!/bin/bash
# RH10: the two weight-randomized copies on
# the disjoint higgs arm. Registered: registrations/preregister_rh10_controls_disjoint_2026-09-05.md.
# Usage: run_rh10.sh cpu (Mitra-shuffled, the DH Mitra grid and gates) | gpu (TabICLv2 full-shuffled, cuda)
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
# CPU thread cap: the container exposes the host's 128 cores while the instance has 16 vCPUs, and
# torch's default pool oversubscribes them (6 s per call instead of under 1 s, found 2026-09-05 10:25).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYMIT=$L/venvs/mitra/bin/python
PYICL=$L/venvs/base/bin/python
REG=$W/payload/registrations/preregister_rh10_controls_disjoint_2026-09-05.md
LOG=scripts/exp/rh10_queue_$1.log
NOTE="RH10 (priority 10 of the 2026-09-05 registrations), preregister_rh10_controls_disjoint_2026-09-05.md; the cloud platform instance"
manifest () { PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script scripts/exp/variance_vs_n.py --note "$NOTE; $3" || echo "MANIFEST_FAILED $2" | tee -a $LOG; }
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
cell () {  # cell <py> <model args> <n> <reps> <order-reps> <timeout s> <arm json> <tag>
  local PY=$1 MARGS=$2 N=$3 R=$4 OR=$5 T=$6 ARM=$7 TAG=$8 CELL=${7%.json}_n${3}.json
  if have_cell "$ARM" "$N"; then echo "--- $TAG n=$N already on disk; skipped" | tee -a $LOG; return 0; fi
  # cooperative queues (two instances on the shared volume, 2026-09-05 11:10): a cell belongs to the
  # instance that creates its lock directory; the other instance skips it
  local LK="scripts/exp/.lock_${TAG}_n${N}" ME=${INSTANCE_TAG:-$(hostname)}
  if mkdir "$LK" 2>/dev/null; then echo "$ME" > "$LK/owner"
  elif [ "$(cat "$LK/owner" 2>/dev/null)" != "$ME" ]; then echo "--- $TAG n=$N locked by the other instance ($(cat "$LK/owner" 2>/dev/null)); skipped" | tee -a $LOG; return 0
  fi   # a lock this instance owns is re-entered (the registered 8192 fallback re-attempts the cell)
  rm -f "$CELL" "${CELL%.json}.log"
  echo "--- $TAG n=$N R=$R order-reps=$OR timeout=${T}s start $(date -u '+%H:%M:%S')" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY scripts/exp/variance_vs_n.py $MARGS --dataset higgs_full --disjoint \
    --ns $N --reps $R --order-reps $OR --n-query 50 --out "$CELL" --tag "$TAG-n$N" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  if [ $RC -eq 0 ] && [ -f "$CELL" ]; then
    local W0=0; until mkdir "scripts/exp/.mergelock_${TAG}" 2>/dev/null; do sleep 1; W0=$((W0+1)); [ $W0 -gt 120 ] && break; done
    dh_merge "$ARM" "$CELL" | tee -a $LOG; rmdir "scripts/exp/.mergelock_${TAG}" 2>/dev/null; return 0
  fi
  echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG; return 1
}
echo "=== RH10 queue $1 start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA" | tee -a $LOG
sha256sum scripts/exp/mitra_shuffled_trunk.safetensors scripts/exp/tabicl_v2_shuffled_full.ckpt | tee -a $LOG
if [ "$1" = "cpu" ]; then
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  ARM=scripts/exp/rh_mitra_shuf_dh_higgs.json   # cooperative arm: never removed here (cells merge by n)
  M="--model mitra --state-dict scripts/exp/mitra_shuffled_trunk.safetensors"
  TARM=$(date +%s)
  for N in 64 128 256 512 1024; do cell $PYMIT "$M" $N 24 8 7200 $ARM rh-mitra-shuf-dh-higgs || true; done
  for N in 2048 4096; do cell $PYMIT "$M" $N 24 2 7200 $ARM rh-mitra-shuf-dh-higgs || true; done
  if [ $(( $(date +%s) - TARM )) -lt 21600 ]; then
    if ! cell $PYMIT "$M" 8192 24 2 14400 $ARM rh-mitra-shuf-dh-higgs; then
      echo "RH10_MITRA_8192_GATED: the identical first 12 draws (registered fallback)" | tee -a $LOG
      cell $PYMIT "$M" 8192 12 2 7200 $ARM rh-mitra-shuf-dh-higgs || true
    fi
  else echo "RH10_MITRA_8192_SKIPPED (arm past 6 h)" | tee -a $LOG; fi
  echo "RH10_CPU_PART_DONE on this instance $(date -u '+%Y-%m-%dT%H:%M:%SZ'); the arm's manifest is written from the laptop once every cell is in (two instances share the arm)" | tee -a $LOG
fi
if [ "$1" = "gpu" ]; then
  ARM=scripts/exp/rh_tabicl_fullshuf_dh_higgs.json; [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  M="--model tabicl --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt --device cuda"
  OK=1
  for N in 64 128 256 512 1024 2048 4096 8192; do cell $PYICL "$M" $N 24 8 7200 $ARM rh-tabicl-fullshuf-dh-higgs || { OK=0; break; }; done
  W16=99999
  if [ $OK -eq 1 ]; then T0=$(date +%s); cell $PYICL "$M" 16384 24 8 7200 $ARM rh-tabicl-fullshuf-dh-higgs || OK=0; W16=$(( $(date +%s) - T0 )); fi
  if [ $OK -eq 1 ] && [ $W16 -lt 7200 ]; then cell $PYICL "$M" 32768 16 4 7200 $ARM rh-tabicl-fullshuf-dh-higgs || true; else echo "RH10_TABICL_32768_SKIPPED (ok=$OK wall16384=${W16}s)" | tee -a $LOG; fi
  [ -f $ARM ] && manifest $ARM rh-tabicl-fullshuf-dh-higgs "K2 TabICLv2 full-scope shuffled copy, disjoint higgs, DH grid, cuda"
fi
echo "=== RH10 queue $1 end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
