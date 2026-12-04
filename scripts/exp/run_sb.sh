#!/bin/bash
# Arm SB (preregister_c9_strip_tabicl_2026-08-22.md): TabICLv2 on the twelve
# strip datasets, spread 64-512, R = 24, order-reps 8, MPS. Per-dataset
# timeout 1200 s; the arm stopped at 1.5 h. RESUME=1 skips datasets on disk.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
export HF_HUB_OFFLINE=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.8}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.7}
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYICL=.venv/bin/python
LOG=scripts/exp/sb_queue.log
REG="preregister_c9_strip_tabicl_2026-08-22.md"

manifest () {  # manifest <json> <tag> <script>
  PYTHONPATH=$PP $PYICL scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script "$3" --note "$REG" || echo "MANIFEST_FAILED $2"
}

echo "=== SB queue start $(date) ===" | tee -a $LOG
echo "registration sha256: $(shasum -a 256 registrations/$REG)" | tee -a $LOG
echo "git HEAD: $(git rev-parse HEAD)" | tee -a $LOG
TARM=$(date +%s)
for DS in electricity jm1 phoneme numerai churn wilt credit_gmsc covertype_b pol house_16h miniboone eye_movements; do
  OUT=scripts/exp/sb_${DS}.json; TAG=sb-$DS
  if [ $(( $(date +%s) - TARM )) -ge 5400 ]; then echo "SB_ARM_GATE_90MIN: $DS and later skipped $(date +%H:%M:%S)" | tee -a $LOG; continue; fi
  if [ "$RESUME" = "1" ] && [ -f "$OUT" ]; then echo "--- $TAG already on disk (resume); skipped" | tee -a $LOG; continue; fi
  rm -f "$OUT"
  echo "--- $TAG ns=[64 128 256 512] R=24 order-reps=8 timeout=1200s start $(date +%H:%M:%S)" | tee -a $LOG
  T0=$(date +%s)
  PYTHONPATH=$PP timeout 1200 $PYICL scripts/exp/variance_vs_n.py --model tabicl --dataset $DS \
    --ns 64 128 256 512 --reps 24 --order-reps 8 --n-query 50 --store-probs --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date +%H:%M:%S)" | tee -a $LOG
  [ $RC -eq 0 ] || echo "DATASET_FAILED_OR_GATED $TAG rc=$RC" | tee -a $LOG
  [ -f "$OUT" ] && manifest "$OUT" "$TAG" scripts/exp/variance_vs_n.py
done
echo "SB_DONE $(date)" | tee -a $LOG
