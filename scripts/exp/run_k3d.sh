#!/bin/bash
# K3d: extend decision arms to n=1024,2048 so the registered n>=256 window is a
# 4-point fit. Registration: registrations/preregister_k3d_extension_2026-08-02.md
cd <REPO_ROOT>
NS="1024 2048"; K=32; SEEDS="0 1 2 3 4 5"
echo "=== [1/2] TabICL comparison column, n=1024,2048 (MPS, cheap) ==="
for DS in higgs magic; do
  .venv/bin/python scripts/exp/influence_decay.py --dataset $DS --ns $NS --k $K --n-query 50 --seeds $SEEDS \
    --out scripts/exp/k3d_${DS}_tabicl.json --tag k3d-$DS-tabicl
  .venv/bin/python scripts/exp/influence_decay.py --dataset $DS --ns $NS --k $K --n-query 50 --seeds $SEEDS \
    --model-path scripts/exp/tabicl_v2_shuffled_trunk.ckpt \
    --out scripts/exp/k3d_${DS}_tabicl_shuf.json --tag k3d-$DS-tabicl-shuf
done
echo "=== override gate before any shuffled Mitra arm ==="
PYTHONPATH=.:scripts/exp .venv-mitra/bin/python scripts/exp/verify_state_dict_override.py || { echo "OVERRIDE GATE FAILED"; exit 1; }
echo "=== [2/2] Mitra arms, n=1024,2048 (CPU, deterministic fp32) ==="
for DS in higgs magic; do
  PYTHONPATH=. .venv-mitra/bin/python scripts/exp/influence_decay_mitra.py --dataset $DS --ns $NS --k $K --n-query 50 --seeds $SEEDS \
    --deterministic --out scripts/exp/k3d_${DS}_mitra.json --tag k3d-$DS-mitra
  PYTHONPATH=. .venv-mitra/bin/python scripts/exp/influence_decay_mitra.py --dataset $DS --ns $NS --k $K --n-query 50 --seeds $SEEDS \
    --deterministic --state-dict scripts/exp/mitra_shuffled_trunk.safetensors \
    --out scripts/exp/k3d_${DS}_mitra_shuf.json --tag k3d-$DS-mitra-shuf
done
echo "K3D ALL DONE"
