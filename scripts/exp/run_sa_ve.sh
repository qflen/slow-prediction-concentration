#!/bin/bash
# Arms SA and VE: the spread instrument on the twelve strip
# datasets for v2.5 (SA, MPS), then the vendor-default ensemble spread (VE:
# v2.5 eight-estimator ensemble on the MPS; Mitra's seeded vendor inference
# stack on the CPU).
# Registered: registrations/preregister_c9_denominator_2026-08-22.md.
# Usage: run_sa_ve.sh sa | ve_v25 | ve_mitra ; RESUME=1 skips cells on disk.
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
LOG=scripts/exp/sa_ve_queue_$1.log
REG="preregister_c9_denominator_2026-08-22.md"

manifest () {  # manifest <json> <tag> <script>
  PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script "$3" --note "$REG" || echo "MANIFEST_FAILED $2"
}

run_arm () {  # run_arm <py> <script> <args> <ns> <reps> <order-reps> <timeout s> <out json> <tag>
  local PY=$1 SCRIPT=$2 MARGS=$3 NS=$4 R=$5 OR=$6 T=$7 OUT=$8 TAG=$9
  if [ "$RESUME" = "1" ] && [ -f "$OUT" ]; then
    echo "--- $TAG already on disk (resume); skipped $(date +%H:%M:%S)" | tee -a $LOG; return 0
  fi
  rm -f "$OUT" "${OUT%.json}.log"
  echo "--- $TAG ns=[$NS] R=$R order-reps=$OR timeout=${T}s start $(date +%H:%M:%S)" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY $SCRIPT $MARGS --ns $NS --reps $R --order-reps $OR \
    --n-query 50 --store-probs --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date +%H:%M:%S)" | tee -a $LOG
  [ $RC -eq 0 ] || echo "ARM_FAILED_OR_GATED $TAG rc=$RC (cells completed before the gate stay in $OUT)" | tee -a $LOG
}

echo "=== SA/VE queue $1 start $(date) ===" | tee -a $LOG
echo "registration sha256: $(shasum -a 256 registrations/$REG)" | tee -a $LOG
echo "git HEAD: $(git rev-parse HEAD)" | tee -a $LOG

if [ "$1" = "sa" ]; then
  # SA: v2.5, twelve strip datasets, 64-512, R=24, order-reps 8 (MPS); arm gate 2 h
  TARM=$(date +%s)
  for DS in electricity jm1 phoneme numerai churn wilt credit_gmsc covertype_b pol house_16h miniboone eye_movements; do
    if [ $(( $(date +%s) - TARM )) -ge 7200 ]; then echo "SA_ARM_GATE_2H: $DS and later skipped" | tee -a $LOG; continue; fi
    run_arm $PYTAB scripts/exp/k10b_tabpfn.py "--dataset $DS --device mps" "64 128 256 512" 24 8 1200 scripts/exp/sa_${DS}.json sa-$DS
    manifest scripts/exp/sa_${DS}.json sa-$DS scripts/exp/k10b_tabpfn.py
  done
  echo "SA_DONE $(date)" | tee -a $LOG
fi

if [ "$1" = "ve_v25" ]; then
  # VE: v2.5 eight-estimator ensemble, higgs and magic, 64-4096, R=24, order-reps 8 (MPS);
  # the 45-min per-cell gate is enforced by the arm timeout per dataset (the runner
  # writes after each cell; a gated arm keeps its completed cells)
  for DS in higgs magic; do
    run_arm $PYTAB scripts/exp/k10b_tabpfn.py "--dataset $DS --device mps --n-estimators 8" "64 128 256 512 1024 2048 4096" 24 8 4500 scripts/exp/ve_v25ens_${DS}.json ve-v25ens-$DS
    manifest scripts/exp/ve_v25ens_${DS}.json ve-v25ens-$DS scripts/exp/k10b_tabpfn.py
  done
  echo "VE_V25_DONE $(date)" | tee -a $LOG
fi

if [ "$1" = "ve_mitra" ]; then
  # VE: Mitra vendor inference stack, seeded; higgs and magic, 64-1024, R=24, order-reps 8 (CPU); 2 h per dataset
  for DS in higgs magic; do
    run_arm $PYMIT scripts/exp/variance_vs_n.py "--model mitra --vendor-stack --dataset $DS" "64 128 256 512 1024" 24 8 7200 scripts/exp/ve_mitravs_${DS}.json ve-mitravs-$DS
    manifest scripts/exp/ve_mitravs_${DS}.json ve-mitravs-$DS scripts/exp/variance_vs_n.py
  done
  echo "VE_MITRA_DONE $(date)" | tee -a $LOG
fi
echo "=== SA/VE queue $1 end $(date) ===" | tee -a $LOG
