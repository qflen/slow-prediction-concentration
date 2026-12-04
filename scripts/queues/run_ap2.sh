#!/bin/bash
# AP2 (preregister_ap2_disjoint_accuracy_2026-09-05.md): accuracy of the
# checkpoints on the disjoint higgs draws, 1024 to 32,768 rows, 8 supports, 2000 held-out queries,
# one n per invocation, merged by n. Scorer committed before any cell: ap_acc_score.py.
# Usage: run_ap2.sh v25 | v3 | tabicl | tabfm | mitra
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYB=$L/venvs/base/bin/python
REG=$W/payload/registrations/preregister_ap2_disjoint_accuracy_2026-09-05.md
REF=$W/payload/ref/ap2_dh_first8_support_indices.json
MODEL=$1
LOG=scripts/exp/ap2_queue_$MODEL.log
NOTE="AP2 (the 2026-09-06 registrations), preregister_ap2_disjoint_accuracy_2026-09-05.md; platform host $(hostname)"
case $MODEL in
  v25)    PY=$L/venvs/tabpfn/bin/python; ARGS="--model tabpfn --ckpt tabpfn-v2.5-classifier-v2.5_default.ckpt --device cuda"; NS="1024 2048 4096 8192 16384 32768"; T=3600;;
  v3)     PY=$L/venvs/tabpfn/bin/python; ARGS="--model tabpfn --ckpt tabpfn-v3-classifier-v3_default.ckpt --device cuda"; NS="1024 2048 4096 8192 16384 32768"; T=3600;;
  tabicl) PY=$L/venvs/base/bin/python;   ARGS="--model tabicl --device cuda"; NS="1024 2048 4096 8192 16384 32768"; T=3600;;
  tabfm)  PY=$L/venvs/tabfm/bin/python;  ARGS="--model tabfm --device cuda"; NS="1024 2048 4096 8192 16384 32768"; T=3600;;
  mitra)  PY=$L/venvs/mitra/bin/python;  ARGS="--model mitra --device cpu"; NS="1024 2048 4096 8192"; T=7200; export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8;;
  *) echo "unknown model $MODEL"; exit 2;;
esac
TAG=ap-acc-dh-$MODEL; ARM=scripts/exp/ap_acc_dh_$MODEL.json

merge () { $PYB - "$1" "$2" <<'EOF'
import json, os, sys
arm, cell = sys.argv[1], sys.argv[2]
rows = json.load(open(arm)) if os.path.exists(arm) else []
new = json.load(open(cell)); have = {r["n"] for r in rows}
rows += [r for r in new if r["n"] not in have]; rows.sort(key=lambda r: r["n"])
json.dump(rows, open(arm, "w"), indent=1); print(f"merged {cell} -> {arm}: ns {[r['n'] for r in rows]}")
EOF
cat "${2%.json}.log" >> "${1%.json}.log" 2>/dev/null; }
have_cell () { [ -f "$1" ] && $PYB -c "import json,sys; rows=json.load(open(sys.argv[1])); sys.exit(0 if any(r['n']==int(sys.argv[2]) for r in rows) else 1)" "$1" "$2"; }
cell () {  # cell <n> <timeout s>
  local N=$1 TT=$2 CELL=${ARM%.json}_n${N}.json
  if [ "$RESUME" = "1" ] && have_cell "$ARM" "$N"; then echo "--- $TAG n=$N already on disk (resume); skipped" | tee -a $LOG; return 0; fi
  rm -f "$CELL" "${CELL%.json}.log"
  echo "--- $TAG n=$N R=8 n_query=2000 timeout=${TT}s start $(date -u '+%H:%M:%S')" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$TT" $PY scripts/exp/disjoint_accuracy.py $ARGS --dataset higgs_full --ns $N --reps 8 --n-query 2000 \
    --same-draws-ref $REF --out "$CELL" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  if [ $RC -eq 0 ] && [ -f "$CELL" ]; then merge "$ARM" "$CELL" | tee -a $LOG; return 0; fi
  echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG; return 1
}

echo "=== AP2 queue $MODEL start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
for AD in ${REG%.md}_addendum_*.md; do [ -f "$AD" ] && { echo "registration sha256: $(cat $REG $AD | sha256sum | cut -d' ' -f1)  $(basename $REG) + $(basename $AD)" | tee -a $LOG; echo "addendum sha256: $(sha256sum $AD | cut -d' ' -f1)  $(basename $AD)" | tee -a $LOG; }; done
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA; host $(hostname); nproc $(nproc); OMP_NUM_THREADS=$OMP_NUM_THREADS" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG
[ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
OK=1
for N in $NS; do cell $N $T || { OK=0; break; }; done
if [ $MODEL = mitra ] && [ $OK -eq 1 ]; then
  W8=$(grep -E "^--- $TAG n=8192 rc=0 wall=" $LOG | tail -1 | sed 's/.*wall=\([0-9]*\)s.*/\1/')
  if [ -n "$W8" ] && [ "$W8" -lt 3600 ]; then echo "conditional 16,384 cell LAUNCHES (8192 cell took ${W8}s < 3600s)" | tee -a $LOG; cell 16384 14400 || true; else echo "conditional 16,384 cell NOT RUN (8192 cell took ${W8:-?}s; rule: under 3600 s)" | tee -a $LOG; fi
fi
[ -f $ARM ] && $PYB scripts/exp/make_run_manifest.py --json $ARM --tag $TAG --script scripts/exp/disjoint_accuracy.py --note "$NOTE; accuracy on the disjoint higgs draws, first 8 supports per n, 2000 fixed queries ($ARGS)" | tee -a $LOG
echo "=== AP2 queue $MODEL end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
