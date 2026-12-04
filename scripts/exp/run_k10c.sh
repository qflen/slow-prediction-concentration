#!/bin/bash
# K10c: full-scale Thm 6.2 quantity for the TabPFN lineage.
# Registration: registrations/preregister_k10c_tabpfn_fullscale_2026-08-04.md
cd <REPO_ROOT>
NS="64 128 256 512 1024"
echo "=== C1: v2.5 higgs R=48 ==="
PYTHONPATH=. .venv-tabpfn/bin/python scripts/exp/k10b_tabpfn.py --dataset higgs --ns $NS \
  --reps 48 --order-reps 8 --device mps --tag k10c-v25-higgs \
  --out scripts/exp/k10c_v25_higgs.json
echo "=== C2: v2.5 magic R=48 ==="
PYTHONPATH=. .venv-tabpfn/bin/python scripts/exp/k10b_tabpfn.py --dataset magic --ns $NS \
  --reps 48 --order-reps 8 --device mps --tag k10c-v25-magic \
  --out scripts/exp/k10c_v25_magic.json
echo "=== C3: v3 higgs R=24 (exploratory) ==="
PYTHONPATH=. .venv-tabpfn/bin/python scripts/exp/k10b_tabpfn.py --dataset higgs --ns $NS \
  --reps 24 --order-reps 6 --device mps --tag k10c-v3-higgs \
  --ckpt tabpfn-v3-classifier-v3_default.ckpt \
  --out scripts/exp/k10c_v3_higgs.json
echo "K10C_ALL_DONE"
