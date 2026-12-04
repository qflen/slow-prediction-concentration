#!/bin/bash
# Arm MA (preregister_c10_magic_anchor_2026-08-23.md): the magic logreg
# anchor at controlled regularization -- variance_vs_n --model classical
# --classical logreg with --logreg-c 1e6 and --logreg-c n, ns 64..4096,
# R = 48, CPU only (no --device). Per-invocation timeout 2700 s. RESUME=1
# skips configurations already on disk. Modeled on run_sb.sh. Score
# afterwards with scripts/exp/ma_score.py.
cd <REPO_ROOT> || exit 1
set -a
# shellcheck disable=SC1091
. ./.env 2>/dev/null
set +a
export HF_HUB_OFFLINE=1
RESUME=${RESUME:-0}
PP=".:scripts/exp"
PYICL=.venv/bin/python
LOG=scripts/exp/ma_queue.log
REG="preregister_c10_magic_anchor_2026-08-23.md"

manifest () {  # manifest <json> <tag> <script>
  PYTHONPATH=$PP "$PYICL" scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script "$3" --note "$REG" || echo "MANIFEST_FAILED $2"
}

run_cfg () {  # run_cfg <logreg-c> <tag> <out>
  local C=$1 TAG=$2 OUT=$3 T0 RC
  if [ "$RESUME" = "1" ] && [ -f "$OUT" ]; then echo "--- $TAG already on disk (resume); skipped" | tee -a "$LOG"; return 0; fi
  rm -f "$OUT"
  echo "--- $TAG logreg-c=$C ns=[64 128 256 512 1024 2048 4096] R=48 timeout=2700s start $(date +%H:%M:%S)" | tee -a "$LOG"
  T0=$(date +%s)
  PYTHONPATH=$PP timeout 2700 "$PYICL" scripts/exp/variance_vs_n.py --model classical --classical logreg \
    --logreg-c "$C" --dataset magic --ns 64 128 256 512 1024 2048 4096 --reps 48 --n-query 50 \
    --store-probs --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a "$LOG"
  RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date +%H:%M:%S)" | tee -a "$LOG"
  [ "$RC" -eq 0 ] || echo "CONFIG_FAILED_OR_GATED $TAG rc=$RC" | tee -a "$LOG"
  if [ -f "$OUT" ]; then manifest "$OUT" "$TAG" scripts/exp/variance_vs_n.py; fi
}

echo "=== MA queue start $(date) ===" | tee -a "$LOG"
echo "registration sha256: $(shasum -a 256 "registrations/$REG")" | tee -a "$LOG"
echo "git HEAD: $(git rev-parse HEAD)" | tee -a "$LOG"
{
  echo "machine idle check: $(date)"
  memory_pressure | grep -i "free percentage" || echo "  memory_pressure unavailable"
  echo "python processes (any using the MPS?):"
  # shellcheck disable=SC2009  # the registered idle check names ps aux | grep
  ps aux | grep -i python | grep -v grep || echo "  none"
} | tee -a "$LOG"
run_cfg 1e6 ma-c1e6-magic scripts/exp/ma_c1e6_magic.json
run_cfg n ma-cn-magic scripts/exp/ma_cn_magic.json
echo "MA_DONE $(date)" | tee -a "$LOG"
