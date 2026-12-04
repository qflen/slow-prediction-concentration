#!/bin/bash
# The synthetic-only TabPFN-2.5 classifier twin (registrations/preregister_v25_synthetic_twin_2026-09-10.md): the
# stored v2.5 cells rerun with tabpfn-v2.5-classifier-v2.5_default-2.ckpt on the same draws, four groups in order:
#   1 the disjoint higgs spread (arm DH's grid and R schedule, one n per invocation, merged by n; the 32,768 cell only if
#     the 16,384 cell completed inside the per-cell cap, arm DH's gate);
#   2 the disjoint accuracy (8 supports per n, 2000 fixed queries, support indices asserted equal to the stored arm's);
#   3 the shipped-window spread on higgs and magic (64 to 1024, R = 48, probabilities stored);
#   4 the main deletion measurements on higgs and magic (position-clean, k = 32, six seeds, 64 to 512).
# Scorer committed before any cell: scripts/exp/twin_score.py. Cap 7200 s per cell (the timeout below). macOS system MPS only.
# Usage: scripts/exp/run_twin.sh [1 2 3 4]   (default: all four groups, in that order)
set -uo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env 2>/dev/null; set +a
export HF_HUB_OFFLINE=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.8}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.7}
PP=".:scripts/exp"
PY=.venv/bin/python
PYTAB=.venv-tabpfn/bin/python
REG=registrations/preregister_v25_synthetic_twin_2026-09-10.md
CKPT=tabpfn-v2.5-classifier-v2.5_default-2.ckpt
LOG=scripts/exp/twin_queue.log
T=7200
if [ $# -eq 0 ]; then TWIN_GROUPS="1 2 3 4"; else TWIN_GROUPS="$*"; fi

merge () {  # merge <arm json> <cell json>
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

manifest () {  # manifest <json> <tag> <script> <note>
  PYTHONPATH=$PP $PY scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script "$3" \
    --note "preregister_v25_synthetic_twin_2026-09-10.md; $4" || echo "MANIFEST_FAILED $2" | tee -a $LOG
}

run () {  # run <tag> <n label> <timeout> <command...>: one timed invocation, logged
  local TAG=$1 N=$2 TO=$3; shift 3
  echo "--- $TAG $N timeout=${TO}s start $(date '+%Y-%m-%dT%H:%M:%S%z')" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$TO" "$@" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  WALL=$(( $(date +%s) - T0 ))
  echo "--- $TAG $N rc=$RC wall=${WALL}s end $(date '+%H:%M:%S')" | tee -a $LOG
  return $RC
}

echo "=== twin queue start $(date '+%Y-%m-%dT%H:%M:%S%z') groups: $TWIN_GROUPS ===" | tee -a $LOG
echo "registration sha256: $(shasum -a 256 $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "GIT_HEAD=$(git rev-parse HEAD)" | tee -a $LOG
CK=$($PYTAB -c "from tabpfn.model_loading import get_cache_dir; print(get_cache_dir() / '$CKPT')")
echo "checkpoint: $CK sha256 $(shasum -a 256 "$CK" | cut -d' ' -f1) bytes $(stat -f %z "$CK")" | tee -a $LOG
echo "tabpfn $($PYTAB -c 'import tabpfn, torch; print(tabpfn.__version__, "torch", torch.__version__, "mps", torch.backends.mps.is_available())')" | tee -a $LOG

for GR in $TWIN_GROUPS; do
case $GR in
1)
  TAG=v25synth-dh-higgs; ARM=scripts/exp/v25synth_dh_higgs.json
  echo "loader verification:" | tee -a $LOG
  PYTHONPATH=. $PY -m ticp.data.higgs_full --verify 2>/dev/null | tail -3 | tee -a $LOG
  rm -f $ARM ${ARM%.json}.log; OK=1; W16=99999
  for N in 64 128 256 512 1024 2048 4096 8192 16384; do
    case $N in 16384) R=24;; *) R=48;; esac
    CELL=${ARM%.json}_n${N}.json; rm -f "$CELL" "${CELL%.json}.log"
    run $TAG n=$N $T $PYTAB scripts/exp/k10b_tabpfn.py --ckpt $CKPT --device mps --dataset higgs_full --disjoint \
      --ns $N --reps $R --order-reps 8 --n-query 50 --out "$CELL" --tag "$TAG-n$N"
    RC=$?
    if [ $RC -eq 0 ] && [ -f "$CELL" ]; then merge "$ARM" "$CELL" | tee -a $LOG; else echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG; OK=0; break; fi
    [ $N -eq 16384 ] && W16=$WALL
  done
  if [ $OK -eq 1 ] && [ $W16 -lt $T ]; then
    N=32768; CELL=${ARM%.json}_n${N}.json; rm -f "$CELL" "${CELL%.json}.log"
    run $TAG n=$N $T $PYTAB scripts/exp/k10b_tabpfn.py --ckpt $CKPT --device mps --dataset higgs_full --disjoint \
      --ns $N --reps 16 --order-reps 4 --n-query 50 --out "$CELL" --tag "$TAG-n$N"
    RC=$?
    if [ $RC -eq 0 ] && [ -f "$CELL" ]; then merge "$ARM" "$CELL" | tee -a $LOG; else echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG; fi
  else
    echo "TWIN_DH_32768_SKIPPED (gate: ok=$OK wall16384=${W16}s)" | tee -a $LOG
  fi
  [ -f $ARM ] && manifest $ARM $TAG scripts/exp/k10b_tabpfn.py "group 1: the disjoint higgs spread with the synthetic-only classifier on arm DH's draws"
  echo "TWIN_GROUP1_DONE $(date '+%Y-%m-%dT%H:%M:%S%z')" | tee -a $LOG ;;
2)
  TAG=v25synth-acc-dh; ARM=scripts/exp/v25synth_acc_dh.json
  rm -f $ARM ${ARM%.json}.log
  for N in 1024 2048 4096 8192 16384 32768; do
    CELL=${ARM%.json}_n${N}.json; rm -f "$CELL" "${CELL%.json}.log"
    run $TAG n=$N $T $PYTAB scripts/exp/disjoint_accuracy.py --model tabpfn --ckpt $CKPT --device mps --ns $N --reps 8 \
      --n-query 2000 --same-draws-ref runs/2026-08-22T1837_dh-v25-higgs/metrics.json --out "$CELL" --tag "$TAG"
    RC=$?
    if [ $RC -eq 0 ] && [ -f "$CELL" ]; then merge "$ARM" "$CELL" | tee -a $LOG; else echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG; break; fi
  done
  [ -f $ARM ] && manifest $ARM $TAG scripts/exp/disjoint_accuracy.py "group 2: accuracy on the disjoint higgs draws with the synthetic-only classifier, the first 8 supports per n, 2000 fixed queries"
  echo "TWIN_GROUP2_DONE $(date '+%Y-%m-%dT%H:%M:%S%z')" | tee -a $LOG ;;
3)
  for DS in higgs magic; do
    TAG=v25synth-k10c-$DS; ARM=scripts/exp/v25synth_k10c_$DS.json; rm -f $ARM ${ARM%.json}.log
    run $TAG all-n $T $PYTAB scripts/exp/k10b_tabpfn.py --ckpt $CKPT --device mps --dataset $DS --ns 64 128 256 512 1024 \
      --reps 48 --order-reps 8 --n-query 50 --store-probs --out $ARM --tag $TAG
    [ -f $ARM ] && manifest $ARM $TAG scripts/exp/k10b_tabpfn.py "group 3: the shipped-window spread on $DS with the synthetic-only classifier, the stored arm's seeds"
  done
  echo "TWIN_GROUP3_DONE $(date '+%Y-%m-%dT%H:%M:%S%z')" | tee -a $LOG ;;
4)
  for PAIR in "higgs v25synth-k8-higgs-B v25synth_k8_higgs_B" "magic v25synth-k11-magic-B v25synth_k11_magic_B"; do
    set -- $PAIR; DS=$1; TAG=$2; ARM=scripts/exp/$3.json; rm -f $ARM ${ARM%.json}.log
    run $TAG all-n $T $PYTAB scripts/exp/influence_decay_tabpfn.py --ckpt $CKPT --device mps --dataset $DS --position-clean \
      --k 32 --seeds 0 1 2 3 4 5 --ns 64 128 256 512 --n-query 50 --out $ARM --tag $TAG
    [ -f $ARM ] && manifest $ARM $TAG scripts/exp/influence_decay_tabpfn.py "group 4: the headline deletion cells on $DS with the synthetic-only classifier, position-clean, k = 32, six seeds"
  done
  echo "TWIN_GROUP4_DONE $(date '+%Y-%m-%dT%H:%M:%S%z')" | tee -a $LOG ;;
*) echo "unknown group $GR" | tee -a $LOG ;;
esac
done
echo "=== twin queue done $(date '+%Y-%m-%dT%H:%M:%S%z') ===" | tee -a $LOG
