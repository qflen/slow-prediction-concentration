#!/bin/bash
# RH1: TabPFN v3
# support-draw spread on magic, the protocol of ask4-v3-higgs-var with the
# dataset changed. Registered: registrations/preregister_rh1_v3_magic_spread_2026-09-05.md.
# Scorer committed before any cell: scripts/exp/rh_spread_score.py.
# Machine: the macOS system's MPS (see the registration for why not the instance).
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
export HF_HUB_OFFLINE=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.8}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.7}
PY=.venv-tabpfn/bin/python
REG=registrations/preregister_rh1_v3_magic_spread_2026-09-05.md
echo "REGISTRATION_RH1_SHA256=$(shasum -a 256 $REG | cut -d' ' -f1)"
echo "REGISTRATION_RH1_MTIME=$(stat -f '%Sm' -t '%Y-%m-%dT%H:%M:%S' $REG)"
echo "GIT_HEAD=$(git rev-parse HEAD)"
echo "QUEUE_START=$(date '+%Y-%m-%dT%H:%M:%S')"
T0=$(date +%s)
rm -f scripts/exp/rh_v3_magic_var.json scripts/exp/rh_v3_magic_var.log
PYTHONPATH=. timeout 1200 $PY scripts/exp/k10b_tabpfn.py --dataset magic --ns 64 128 256 512 1024 \
  --reps 24 --order-reps 6 --n-query 50 --device mps --store-probs \
  --ckpt tabpfn-v3-classifier-v3_default.ckpt \
  --out scripts/exp/rh_v3_magic_var.json --tag rh-v3-magic-var || echo "RH1_FAILED rc=$?"
echo "RH1_ELAPSED=$(( $(date +%s) - T0 ))"
PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json scripts/exp/rh_v3_magic_var.json \
  --tag rh-v3-magic-var --script scripts/exp/k10b_tabpfn.py \
  --note "RH1 v3 magic spread (priority 1 of the 2026-09-05 registrations), preregister_rh1_v3_magic_spread_2026-09-05.md" \
  || echo "MANIFEST_RH1_FAILED"
PYTHONPATH=. $PY scripts/exp/rh_spread_score.py --arms rh-v3-magic-var || echo "RH1_SCORE_HALTED rc=$?"
echo "QUEUE_END=$(date '+%Y-%m-%dT%H:%M:%S')"
echo "RH1_ALL_DONE"
