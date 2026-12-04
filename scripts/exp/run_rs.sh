#!/bin/bash
# Arm RS (preregister_c10_refit_strip_2026-08-23.md): classical refits
# (logreg, knnsqrt, xgb) on the twelve additional datasets, spread 64-512, R = 24,
# CPU only (no --device; the classical path never touches one). Per-dataset
# timeout 300 s; per-learner gate 40 min; whole-arm gate 2 h (remaining cells
# skipped with a GATE line). RESUME=1 skips cells already on disk. Modeled on
# run_sb.sh. Score afterwards with scripts/exp/rs_score.py.
cd <REPO_ROOT> || exit 1
set -a
# shellcheck disable=SC1091
. ./.env 2>/dev/null
set +a
export HF_HUB_OFFLINE=1
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYICL=.venv/bin/python
LOG=scripts/exp/rs_queue.log
REG="preregister_c10_refit_strip_2026-08-23.md"

manifest () {  # manifest <json> <tag> <script>
  PYTHONPATH=$PP "$PYICL" scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script "$3" --note "$REG" || echo "MANIFEST_FAILED $2"
}

echo "=== RS queue start $(date) ===" | tee -a "$LOG"
echo "registration sha256: $(shasum -a 256 "registrations/$REG")" | tee -a "$LOG"
echo "git HEAD: $(git rev-parse HEAD)" | tee -a "$LOG"
{
  echo "machine idle check: $(date)"
  memory_pressure | grep -i "free percentage" || echo "  memory_pressure unavailable"
  echo "python processes (any using the MPS?):"
  # shellcheck disable=SC2009  # the registered idle check names ps aux | grep
  ps aux | grep -i python | grep -v grep || echo "  none"
} | tee -a "$LOG"
TARM=$(date +%s)
for LEARNER in logreg knnsqrt xgb; do
  TLRN=$(date +%s)
  echo "=== learner $LEARNER start $(date +%H:%M:%S)" | tee -a "$LOG"
  for DS in electricity jm1 phoneme numerai churn wilt credit_gmsc covertype_b pol house_16h miniboone eye_movements; do
    OUT=scripts/exp/rs_${LEARNER}_${DS}.json; TAG=rs-$LEARNER-$DS
    if [ $(( $(date +%s) - TARM )) -ge 7200 ]; then echo "RS_ARM_GATE_2H: $TAG skipped $(date +%H:%M:%S)" | tee -a "$LOG"; continue; fi
    if [ $(( $(date +%s) - TLRN )) -ge 2400 ]; then echo "RS_LEARNER_GATE_40MIN: $TAG skipped $(date +%H:%M:%S)" | tee -a "$LOG"; continue; fi
    if [ "$RESUME" = "1" ] && [ -f "$OUT" ]; then echo "--- $TAG already on disk (resume); skipped" | tee -a "$LOG"; continue; fi
    rm -f "$OUT"
    echo "--- $TAG ns=[64 128 256 512] R=24 timeout=300s start $(date +%H:%M:%S)" | tee -a "$LOG"
    T0=$(date +%s)
    PYTHONPATH=$PP timeout 300 "$PYICL" scripts/exp/variance_vs_n.py --model classical --classical "$LEARNER" --dataset "$DS" \
      --ns 64 128 256 512 --reps 24 --n-query 50 --store-probs --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a "$LOG"
    RC=${PIPESTATUS[0]}
    echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date +%H:%M:%S)" | tee -a "$LOG"
    [ "$RC" -eq 0 ] || echo "DATASET_FAILED_OR_GATED $TAG rc=$RC" | tee -a "$LOG"
    if [ -f "$OUT" ]; then manifest "$OUT" "$TAG" scripts/exp/variance_vs_n.py; fi
  done
done
echo "RS_DONE $(date)" | tee -a "$LOG"
