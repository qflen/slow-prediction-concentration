#!/bin/bash
# AP1 (preregister_ap1_vendor_default_2026-09-05.md): the vendor-default
# configurations on the platform. Scorers committed before any cell: rh_spread_score.py (the AP1
# spread arms), rh_inf_score.py batch ap1 (V10), ap_acc_score.py (V7, V8).
# Usage: run_ap1.sh gpu-tabicl | gpu-tabfm | cpu-acc | cpu-vs | gpu-inf
#   gpu-tabicl : V1, V2 (shipped window, higgs and magic), then V5 (disjoint higgs, DH grid, cell by cell)
#   gpu-tabfm  : V3, V4, then V6
#   cpu-acc    : V7, V8 (Mitra accuracy, deterministic harness and vendor stack, both datasets)
#   cpu-vs     : V9 (Mitra seeded vendor stack spread on higgs to 1024, cell by cell)
#   gpu-inf    : V10a (TabICLv2 vendor default, magic k = 32), then V10b (TabFM vendor default), conditional arms
#   gpu-inf-tabicl | gpu-inf-tabfm : the same two arms one at a time
# RESUME=1 skips cells or arms already on disk.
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
PYTFM=$L/venvs/tabfm/bin/python
PYMIT=$L/venvs/mitra/bin/python
REG=$W/payload/registrations/preregister_ap1_vendor_default_2026-09-05.md
MODE=$1
LOG=scripts/exp/ap1_queue_$MODE.log
NOTE="AP1 (the 2026-09-06 registrations), preregister_ap1_vendor_default_2026-09-05.md; platform host $(hostname)"

manifest () {  # manifest <json> <tag> <script> <note>
  PYTHONPATH=$PP $PYB scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script "$3" --note "$NOTE; $4" \
    || echo "MANIFEST_FAILED $2" | tee -a $LOG
}
dh_merge () { $PYB - "$1" "$2" <<'EOF'
import json, os, sys
arm, cell = sys.argv[1], sys.argv[2]
rows = json.load(open(arm)) if os.path.exists(arm) else []
new = json.load(open(cell)); have = {r["n"] for r in rows}
rows += [r for r in new if r["n"] not in have]; rows.sort(key=lambda r: r["n"])
json.dump(rows, open(arm, "w"), indent=2); print(f"merged {cell} -> {arm}: ns {[r['n'] for r in rows]}")
EOF
cat "${2%.json}.log" >> "${1%.json}.log" 2>/dev/null; }
have_cell () { [ -f "$1" ] && $PYB -c "import json,sys; rows=json.load(open(sys.argv[1])); sys.exit(0 if any(r['n']==int(sys.argv[2]) for r in rows) else 1)" "$1" "$2"; }

spread_arm () {  # spread_arm <py> <tag> <json> <timeout s> <args...>   (whole grid, one invocation)
  local PY=$1 TAG=$2 OUT=$3 T=$4; shift 4
  if [ "$RESUME" = "1" ] && [ -f "$OUT" ] && ls runs 2>/dev/null | grep -q "_$TAG\$"; then echo "--- $TAG already on disk (resume); skipped" | tee -a $LOG; return 0; fi
  rm -f "$OUT" "${OUT%.json}.log"
  echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=${T}s args: $*" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY scripts/exp/variance_vs_n.py "$@" --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
}
dh_cell () {  # dh_cell <py> <model> <n> <reps> <order-reps> <timeout s> <arm json> <tag>
  local PY=$1 MODEL=$2 N=$3 R=$4 OR=$5 T=$6 ARM=$7 TAG=$8
  local CELL=${ARM%.json}_n${N}.json
  if [ "$RESUME" = "1" ] && have_cell "$ARM" "$N"; then echo "--- $TAG n=$N already on disk (resume); skipped" | tee -a $LOG; return 0; fi
  rm -f "$CELL" "${CELL%.json}.log"
  echo "--- $TAG n=$N R=$R order-reps=$OR timeout=${T}s start $(date -u '+%H:%M:%S')" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY scripts/exp/variance_vs_n.py --model $MODEL --vendor-default --device cuda --dataset higgs_full --disjoint \
    --ns $N --reps $R --order-reps $OR --n-query 50 --out "$CELL" --tag "$TAG-n$N" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  if [ $RC -eq 0 ] && [ -f "$CELL" ]; then dh_merge "$ARM" "$CELL" | tee -a $LOG; return 0; fi
  echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG; return 1
}
dh_arm () {  # dh_arm <py> <model> <arm json> <tag>: the DH grid with the 2 h gate and the conditional 32,768 cell
  local PY=$1 MODEL=$2 ARM=$3 TAG=$4
  [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  local OK=1
  for N in 64 128 256 512 1024 2048 4096 8192; do dh_cell $PY $MODEL $N 24 8 7200 $ARM $TAG || { OK=0; break; }; done
  local W16=99999
  if [ $OK -eq 1 ]; then local T0=$(date +%s); dh_cell $PY $MODEL 16384 24 8 7200 $ARM $TAG || OK=0; W16=$(( $(date +%s) - T0 )); fi
  if [ $OK -eq 1 ] && [ $W16 -lt 7200 ]; then dh_cell $PY $MODEL 32768 16 4 7200 $ARM $TAG || true; else echo "${TAG}_32768_SKIPPED (gate: ok=$OK wall16384=${W16}s)" | tee -a $LOG; fi
  [ -f $ARM ] && manifest $ARM $TAG scripts/exp/variance_vs_n.py "vendor-default disjoint higgs, DH grid, R = 24, cuda"
}

echo "=== AP1 queue $MODE start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
for AD in ${REG%.md}_addendum_*.md; do [ -f "$AD" ] && { echo "registration sha256: $(cat $REG $AD | sha256sum | cut -d' ' -f1)  $(basename $REG) + $(basename $AD)" | tee -a $LOG; echo "addendum sha256: $(sha256sum $AD | cut -d' ' -f1)  $(basename $AD)" | tee -a $LOG; }; done
echo "code: $(cat $W/ticp/.code_sha); TICP_GIT_SHA=$TICP_GIT_SHA; host $(hostname); nproc $(nproc); OMP_NUM_THREADS=$OMP_NUM_THREADS" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG

case $MODE in
gpu-tabicl)
  SA="--model tabicl --vendor-default --device cuda --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50 --store-probs"
  spread_arm $PYB ap-tabicl-vd-higgs-var scripts/exp/ap_tabicl_vd_higgs_var.json 5400 $SA --dataset higgs
  [ -f scripts/exp/ap_tabicl_vd_higgs_var.json ] && manifest scripts/exp/ap_tabicl_vd_higgs_var.json ap-tabicl-vd-higgs-var scripts/exp/variance_vs_n.py "V1 TabICLv2 vendor default (8 estimators), higgs 64-1024, R = 24"
  spread_arm $PYB ap-tabicl-vd-magic-var scripts/exp/ap_tabicl_vd_magic_var.json 5400 $SA --dataset magic
  [ -f scripts/exp/ap_tabicl_vd_magic_var.json ] && manifest scripts/exp/ap_tabicl_vd_magic_var.json ap-tabicl-vd-magic-var scripts/exp/variance_vs_n.py "V2 TabICLv2 vendor default (8 estimators), magic 64-1024, R = 24"
  dh_arm $PYB tabicl scripts/exp/ap_tabicl_vd_dh_higgs.json ap-tabicl-vd-dh-higgs
  ;;
gpu-tabfm|gpu-tabfm-var|gpu-tabfm-dh)
  # gpu-tabfm-var runs V3 and V4 only, gpu-tabfm-dh runs V6 only
  SA="--model tabfm --vendor-default --device cuda --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50 --store-probs"
  if [ $MODE != gpu-tabfm-dh ]; then
  spread_arm $PYTFM ap-tabfm-vd-higgs-var scripts/exp/ap_tabfm_vd_higgs_var.json 5400 $SA --dataset higgs
  [ -f scripts/exp/ap_tabfm_vd_higgs_var.json ] && manifest scripts/exp/ap_tabfm_vd_higgs_var.json ap-tabfm-vd-higgs-var scripts/exp/variance_vs_n.py "V3 TabFM vendor default (32 views, bf16), higgs 64-1024, R = 24"
  spread_arm $PYTFM ap-tabfm-vd-magic-var scripts/exp/ap_tabfm_vd_magic_var.json 5400 $SA --dataset magic
  [ -f scripts/exp/ap_tabfm_vd_magic_var.json ] && manifest scripts/exp/ap_tabfm_vd_magic_var.json ap-tabfm-vd-magic-var scripts/exp/variance_vs_n.py "V4 TabFM vendor default (32 views, bf16), magic 64-1024, R = 24"
  fi
  if [ $MODE != gpu-tabfm-var ]; then
  dh_arm $PYTFM tabfm scripts/exp/ap_tabfm_vd_dh_higgs.json ap-tabfm-vd-dh-higgs
  fi
  ;;
cpu-acc)
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  for DS in higgs magic; do
    for CFG in det vs ft; do
      TAG=ap-mitra-acc-$DS-$CFG; OUT=scripts/exp/ap_mitra_acc_${DS}_$CFG.json
      EXTRA=""; [ $CFG = vs ] && EXTRA="--vendor-stack"; [ $CFG = ft ] && EXTRA="--vendor-stack --fine-tune"
      if [ "$RESUME" = "1" ] && [ -f "$OUT" ]; then echo "--- $TAG already on disk (resume); skipped" | tee -a $LOG; continue; fi
      rm -f $OUT ${OUT%.json}.log
      echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=7200s" | tee -a $LOG
      T0=$(date +%s)
      PYTHONPATH=$PP timeout 7200 $PYMIT scripts/exp/accuracy_vs_n.py --model mitra --dataset $DS --ns 64 128 256 512 1024 --seeds 0 1 2 3 4 5 --n-query 200 --device cpu $EXTRA --out $OUT --tag $TAG 2>&1 | grep -v Warning | tee -a $LOG
      RC=${PIPESTATUS[0]}
      echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
      [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
      [ -f $OUT ] && manifest $OUT $TAG scripts/exp/accuracy_vs_n.py "V7/V8 Mitra accuracy, $DS, $CFG (det = deterministic harness, vs = seeded vendor inference stack with fine-tuning off, ft = the package default with fine-tuning on, addendum 1), 200 fixed queries, instance CPU OMP_NUM_THREADS=8"
    done
  done
  ;;
cpu-vs)
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  ARM=scripts/exp/ap_mitra_vs_higgs_var.json; TAG=ap-mitra-vs-higgs-var
  [ "$RESUME" = "1" ] || rm -f $ARM ${ARM%.json}.log
  TSTART=$(date +%s)
  for N in 64 128 256 512 1024; do
    if [ $(( $(date +%s) - TSTART )) -gt 28800 ]; then echo "${TAG}_ARM_CAP_8H_REACHED before n=$N" | tee -a $LOG; break; fi
    CELL=${ARM%.json}_n${N}.json
    if [ "$RESUME" = "1" ] && have_cell "$ARM" "$N"; then echo "--- $TAG n=$N already on disk (resume); skipped" | tee -a $LOG; continue; fi
    rm -f "$CELL" "${CELL%.json}.log"
    echo "--- $TAG n=$N R=24 order-reps=8 timeout=10800s start $(date -u '+%H:%M:%S')" | tee -a $LOG
    T0=$(date +%s)
    PYTHONPATH=$PP timeout 10800 $PYMIT scripts/exp/variance_vs_n.py --model mitra --vendor-stack --dataset higgs --ns $N --reps 24 --order-reps 8 --n-query 50 --store-probs --out "$CELL" --tag "$TAG-n$N" 2>&1 | grep -v Warning | tee -a $LOG
    RC=${PIPESTATUS[0]}
    echo "--- $TAG n=$N rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
    if [ $RC -eq 0 ] && [ -f "$CELL" ]; then dh_merge "$ARM" "$CELL" | tee -a $LOG; else echo "CELL_FAILED_OR_GATED $TAG n=$N rc=$RC" | tee -a $LOG; break; fi
  done
  [ -f $ARM ] && manifest $ARM $TAG scripts/exp/variance_vs_n.py "V9 Mitra seeded vendor inference stack, higgs 64-1024 cell by cell, R = 24, instance CPU OMP_NUM_THREADS=8"
  ;;
gpu-inf|gpu-inf-tabicl|gpu-inf-tabfm)
  C="--dataset magic --k 32 --ns 64 128 256 512 --seeds 0 1 2 3 4 5 --n-query 50"
  if [ $MODE != gpu-inf-tabfm ]; then
  OUT=scripts/exp/ap_tabicl_vd_inf_magic.json; TAG=ap-tabicl-vd-inf-magic
  if [ "$RESUME" = "1" ] && [ -f $OUT ]; then echo "--- $TAG on disk; skipped" | tee -a $LOG; else
    rm -f $OUT ${OUT%.json}.log; echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=10800s" | tee -a $LOG; T0=$(date +%s)
    PYTHONPATH=$PP timeout 10800 $PYB scripts/exp/influence_decay.py --vendor-default --store-matrix $C --out $OUT --tag $TAG 2>&1 | grep -v Warning | tee -a $LOG
    RC=${PIPESTATUS[0]}; echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
    [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
  fi
  [ -f $OUT ] && manifest $OUT $TAG scripts/exp/influence_decay.py "V10a TabICLv2 vendor default (8 estimators), magic k = 32, K11 protocol, cuda (conditional arm)"
  fi
  if [ $MODE != gpu-inf-tabicl ]; then
  OUT=scripts/exp/ap_tabfm_vd_inf_magic.json; TAG=ap-tabfm-vd-inf-magic
  if [ "$RESUME" = "1" ] && [ -f $OUT ]; then echo "--- $TAG on disk; skipped" | tee -a $LOG; else
    rm -f $OUT ${OUT%.json}.log; echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=21600s" | tee -a $LOG; T0=$(date +%s)
    PYTHONPATH=$PP timeout 21600 $PYTFM scripts/exp/influence_decay_tabfm.py --vendor-default --store-matrix --device cuda $C --out $OUT --tag $TAG 2>&1 | grep -v Warning | tee -a $LOG
    RC=${PIPESTATUS[0]}; echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
    [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC" | tee -a $LOG
  fi
  [ -f $OUT ] && manifest $OUT $TAG scripts/exp/influence_decay_tabfm.py "V10b TabFM vendor default (32 views, bf16), magic k = 32, K11 protocol, cuda (conditional arm; capped at 6 h)"
  fi
  ;;
*) echo "unknown mode $MODE"; exit 2;;
esac
echo "=== AP1 queue $MODE end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
