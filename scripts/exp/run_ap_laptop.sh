#!/bin/bash
# The macOS system's queue of the 2026-09-06 registrations:
#   ap3      : AP3 descriptives (analysis only; preregister_ap3_descriptives_2026-09-05.md)
#   ap2      : AP2 refit anchors on the disjoint draws (logreg default, logreg C = 1e6, knnsqrt, xgb; preregister_ap2_disjoint_accuracy_2026-09-05.md)
#   l1       : AP4 L1, the Mitra 16,384 disjoint cell (OMP_NUM_THREADS=5; preregister_ap4_last_cells_2026-09-05.md)
#   l3       : AP4 L3, Mitra magic all-deletion maximum at n = 512 (OMP_NUM_THREADS=5)
#   merge-l1 | merge-l3 | merge-l2 : merge the new cells with the stored arms' rows and manifest
# Each mode echoes its registration's sha256 and GIT_HEAD before its first cell. Run from the checkout root.
set -uo pipefail
cd "$(dirname "$0")/../.."
MODE=$1
PP=".:scripts/exp"
PYB=.venv/bin/python
PYMIT=.venv-mitra/bin/python
LOG=scripts/exp/ap_laptop_queue_$MODE.log
R2=registrations/preregister_ap2_disjoint_accuracy_2026-09-05.md
R3=registrations/preregister_ap3_descriptives_2026-09-05.md
R4=registrations/preregister_ap4_last_cells_2026-09-05.md
echo "=== AP laptop queue $MODE start $(date '+%Y-%m-%dT%H:%M:%S%z') ===" | tee -a $LOG
echo "GIT_HEAD=$(git rev-parse HEAD)" | tee -a $LOG
manifest () { PYTHONPATH=$PP $PYB scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script "$3" --note "$4" | tee -a $LOG; }
merge_rows () { $PYB - "$1" "$2" "$3" <<'EOF'
import json, sys
stored, cell, out = sys.argv[1:4]
a = json.load(open(stored)); b = json.load(open(cell))
have = {(r["n"], r.get("seed")) for r in a}
rows = a + [r for r in b if (r["n"], r.get("seed")) not in have]
rows.sort(key=lambda r: (r["n"], r.get("seed", 0)))
json.dump(rows, open(out, "w"), indent=2)
print(f"merged {len(a)} stored rows + {len(b)} new -> {out}: ns {sorted({r['n'] for r in rows})}")
EOF
}
case $MODE in
ap3)
  echo "registration sha256: $(shasum -a 256 $R3 | cut -d' ' -f1)  $(basename $R3)" | tee -a $LOG
  echo "--- ap3-descriptives start $(date '+%Y-%m-%dT%H:%M:%S%z')" | tee -a $LOG
  PYTHONPATH=$PP $PYB scripts/exp/ap3_descriptives.py --out scripts/exp/ap3_descriptives.json 2>&1 | tee -a $LOG scripts/exp/ap3_descriptives.log
  echo "--- ap3-descriptives rc=${PIPESTATUS[0]} end $(date '+%H:%M:%S')" | tee -a $LOG
  manifest scripts/exp/ap3_descriptives.json ap3-descriptives scripts/exp/ap3_descriptives.py "AP3 post hoc descriptives from stored artifacts (worst-row levels normalized by the same-n median margin; margin-scale spread on pol and wilt); laptop; preregister_ap3_descriptives_2026-09-05.md"
  ;;
ap2)
  echo "registration sha256: $(shasum -a 256 $R2 | cut -d' ' -f1)  $(basename $R2)" | tee -a $LOG
  for M in logreg logreg-c1e6 knnsqrt xgb; do
    case $M in logreg-c1e6) ARGS="--model logreg --logreg-c 1e6";; *) ARGS="--model $M";; esac
    TAG=ap-acc-dh-$M; OUT=scripts/exp/ap_acc_dh_$M.json
    rm -f $OUT ${OUT%.json}.log
    echo "--- $TAG start $(date '+%Y-%m-%dT%H:%M:%S%z') timeout=10800s" | tee -a $LOG
    T0=$(date +%s)
    PYTHONPATH=$PP timeout 10800 $PYB scripts/exp/disjoint_accuracy.py $ARGS --dataset higgs_full --ns 1024 2048 4096 8192 16384 32768 --reps 8 --n-query 2000 \
      --same-draws-ref scripts/exp/dh_logreg_higgs.json --out $OUT --tag $TAG 2>&1 | grep -v Warning | tee -a $LOG
    RC=${PIPESTATUS[0]}
    echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date '+%H:%M:%S')" | tee -a $LOG
    [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
    [ -f $OUT ] && manifest $OUT $TAG scripts/exp/disjoint_accuracy.py "AP2 refit anchor on the disjoint higgs draws ($ARGS), first 8 supports per n, 2000 fixed queries, laptop CPU; preregister_ap2_disjoint_accuracy_2026-09-05.md"
  done
  ;;
l1)
  export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
  echo "registration sha256: $(shasum -a 256 $R4 | cut -d' ' -f1)  $(basename $R4)" | tee -a $LOG
  CELL=scripts/exp/ap_mitra_dh_higgs_n16384.json; TAG=ap-mitra-dh-higgs
  rm -f $CELL ${CELL%.json}.log
  echo "--- $TAG n=16384 R=24 order-reps=2 timeout=36000s start $(date '+%Y-%m-%dT%H:%M:%S%z') OMP_NUM_THREADS=$OMP_NUM_THREADS" | tee -a $LOG
  T0=$(date +%s)
  PYTHONPATH=$PP timeout 36000 $PYMIT scripts/exp/variance_vs_n.py --model mitra --dataset higgs_full --disjoint --ns 16384 --reps 24 --order-reps 2 --n-query 50 --out $CELL --tag $TAG-n16384 2>&1 | grep -v Warning | tee -a $LOG
  RC=${PIPESTATUS[0]}
  echo "--- $TAG n=16384 rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date '+%H:%M:%S')" | tee -a $LOG
  [ $RC -eq 0 ] || echo "CELL_FAILED_OR_GATED $TAG n=16384 rc=$RC" | tee -a $LOG
  ;;
l3)
  export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
  echo "registration sha256: $(shasum -a 256 $R4 | cut -d' ' -f1)  $(basename $R4)" | tee -a $LOG
  OUT=scripts/exp/ap_mitra_exact_magic_n512.json; TAG=ap-mitra-exact-magic
  rm -f $OUT ${OUT%.json}.log; rm -rf ${OUT%.json}_mats
  echo "--- $TAG n=512 k=512 six seeds timeout=50400s start $(date '+%Y-%m-%dT%H:%M:%S%z') OMP_NUM_THREADS=$OMP_NUM_THREADS" | tee -a $LOG
  T0=$(date +%s)
  PYTHONPATH=$PP timeout 50400 $PYMIT scripts/exp/influence_decay_mitra.py --dataset magic --ns 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --deterministic --store-matrix --out $OUT --tag $TAG-n512 2>&1 | grep -v Warning | tee -a $LOG
  RC=${PIPESTATUS[0]}
  echo "--- $TAG n=512 rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date '+%H:%M:%S')" | tee -a $LOG
  [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
  ;;
merge-l1)
  merge_rows scripts/exp/dh_mitra_higgs.json scripts/exp/ap_mitra_dh_higgs_n16384.json scripts/exp/ap_mitra_dh_higgs.json | tee -a $LOG
  cat scripts/exp/ap_mitra_dh_higgs_n16384.log > scripts/exp/ap_mitra_dh_higgs.log 2>/dev/null
  manifest scripts/exp/ap_mitra_dh_higgs.json ap-mitra-dh-higgs scripts/exp/variance_vs_n.py "AP4 L1: the DH Mitra arm (runs/2026-08-22T2129_dh-mitra-higgs, laptop) extended by its 16,384 cell on the laptop (OMP_NUM_THREADS=5); stored rows byte-identical; preregister_ap4_last_cells_2026-09-05.md"
  ;;
merge-l3)
  merge_rows runs/2026-08-11T2046_mex1-mitra-magic/metrics.json scripts/exp/ap_mitra_exact_magic_n512.json scripts/exp/ap_mitra_exact_magic.json | tee -a $LOG
  cat scripts/exp/ap_mitra_exact_magic_n512.log > scripts/exp/ap_mitra_exact_magic.log 2>/dev/null
  [ -d scripts/exp/ap_mitra_exact_magic_n512_mats ] && { rm -rf scripts/exp/ap_mitra_exact_magic_mats; cp -R scripts/exp/ap_mitra_exact_magic_n512_mats scripts/exp/ap_mitra_exact_magic_mats; }
  manifest scripts/exp/ap_mitra_exact_magic.json ap-mitra-exact-magic scripts/exp/influence_decay_mitra.py "AP4 L3: mex1-mitra-magic (laptop, 64-256) extended by the n = 512 exact-supremum cell on the laptop (OMP_NUM_THREADS=5, matrices stored for 512); stored rows byte-identical; preregister_ap4_last_cells_2026-09-05.md"
  ;;
merge-l2)
  merge_rows scripts/exp/rh_mitra_shuf_dh_higgs.json scripts/exp/ap_mitra_shuf_dh_higgs_n16384.json scripts/exp/ap_mitra_shuf_dh_higgs.json | tee -a $LOG
  cat scripts/exp/ap_mitra_shuf_dh_higgs_n16384.log > scripts/exp/ap_mitra_shuf_dh_higgs.log 2>/dev/null
  manifest scripts/exp/ap_mitra_shuf_dh_higgs.json ap-mitra-shuf-dh-higgs scripts/exp/variance_vs_n.py "AP4 L2: the copy's disjoint arm (rh-mitra-shuf-dh-higgs, platform) extended by its 16,384 cell on the platform (instance CPU, OMP_NUM_THREADS=8); stored rows byte-identical; preregister_ap4_last_cells_2026-09-05.md"
  ;;
*) echo "unknown mode $MODE"; exit 2;;
esac
echo "=== AP laptop queue $MODE end $(date '+%Y-%m-%dT%H:%M:%S%z') ===" | tee -a $LOG
