#!/bin/bash
# G8: full-scope shuffled TabICLv2 variance arm + CPU consistency arms.
# Registration: registrations/preregister_g8_tabicl_shuffle_2026-08-05.md
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PY=.venv/bin/python
until grep -q "T9_LADDER_ALL_DONE" scripts/exp/t9l_queue.log 2>/dev/null; do sleep 60; done
NSV="64 128 256 512 1024"

echo "=== G8-full (full-scope shuffle, PRIMARY) ==="
PYTHONPATH=. $PY scripts/exp/variance_vs_n.py --model tabicl --dataset higgs \
  --ns $NSV --reps 24 --order-reps 8 --n-query 50 --device cpu \
  --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt \
  --out scripts/exp/g8_full_higgs.json --tag g8-full || echo "G8_FULL_FAILED"

echo "=== G8-trunk-cpu (consistency) ==="
PYTHONPATH=. $PY scripts/exp/variance_vs_n.py --model tabicl --dataset higgs \
  --ns $NSV --reps 24 --order-reps 8 --n-query 50 --device cpu \
  --model-path scripts/exp/tabicl_v2_shuffled_trunk.ckpt \
  --out scripts/exp/g8_trunk_cpu_higgs.json --tag g8-trunk-cpu || echo "G8_TRUNK_FAILED"

echo "=== G8-trained-cpu (consistency) ==="
PYTHONPATH=. $PY scripts/exp/variance_vs_n.py --model tabicl --dataset higgs \
  --ns $NSV --reps 24 --order-reps 8 --n-query 50 --device cpu \
  --out scripts/exp/g8_trained_cpu_higgs.json --tag g8-trained-cpu || echo "G8_TRAINED_FAILED"

echo "=== G8 label-flip (descriptive) ==="
PYTHONPATH=. $PY scripts/exp/control_validity.py --model tabicl --dataset higgs \
  --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt --device cpu \
  --out scripts/exp/g8_labelflip_full.json || echo "G8_LABELFLIP_FAILED"

echo "=== manifests ==="
for J in g8_full_higgs g8_trunk_cpu_higgs g8_trained_cpu_higgs; do
  PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json scripts/exp/$J.json \
    --tag ${J//_/-} --script scripts/exp/variance_vs_n.py \
    --note "G8, preregister_g8_tabicl_shuffle_2026-08-05.md" || echo "MANIFEST_${J}_FAILED"
done
PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json scripts/exp/g8_labelflip_full.json \
  --tag g8-labelflip-full --script scripts/exp/control_validity.py \
  --note "G8 descriptive label-flip, preregister_g8_tabicl_shuffle_2026-08-05.md" \
  || echo "MANIFEST_LABELFLIP_FAILED"
echo "G8_ALL_DONE"
