#!/bin/bash
# Arm RMS: TabICLv2 all-deletion rerun storing the
# full deletion matrices, higgs and magic (MPS). Registered:
# registrations/preregister_c9_rms_2026-08-22.md.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.8}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.7}
PY=.venv/bin/python
LOG=scripts/exp/rms_queue.log
echo "=== RMS queue start $(date) ===" | tee -a $LOG
echo "registration sha256: $(shasum -a 256 registrations/preregister_c9_rms_2026-08-22.md)" | tee -a $LOG
echo "git HEAD: $(git rev-parse HEAD)" | tee -a $LOG
TARM=$(date +%s)
for DS in higgs magic; do
  if [ $(( $(date +%s) - TARM )) -ge 10800 ]; then echo "RMS_ARM_GATE_3H: $DS skipped" | tee -a $LOG; continue; fi
  OUT=scripts/exp/rms_tabicl_${DS}.json
  rm -f $OUT ${OUT%.json}.log; rm -rf ${OUT%.json}_mats
  echo "--- rms-tabicl-$DS start $(date +%H:%M:%S)" | tee -a $LOG
  T0=$(date +%s)
  PYTHONPATH=. timeout 7200 $PY scripts/exp/influence_decay.py --dataset $DS --ns 64 128 256 512 --k 512 \
    --n-query 50 --seeds 0 1 2 3 4 5 --store-matrix --out $OUT --tag rms-tabicl-$DS 2>&1 | grep -v Warning | tee -a $LOG
  RC=${PIPESTATUS[0]}
  echo "--- rms-tabicl-$DS rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date +%H:%M:%S)" | tee -a $LOG
  PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json $OUT --tag rms-tabicl-$DS \
    --script scripts/exp/influence_decay.py --note "preregister_c9_rms_2026-08-22.md" || echo "MANIFEST_FAILED rms-$DS" | tee -a $LOG
done
echo "RMS_DONE $(date)" | tee -a $LOG
