#!/bin/bash
# K6b: localize the carrier (trunk+columns shuffle, higgs) + replicate K6 (full shuffle, magic).
# Registration: registrations/preregister_k6b_localize_2026-08-02.md
cd <REPO_ROOT>
W=$1
if [ -n "$W" ]; then while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
NS="64 128 256 512 1024 2048"; SEEDS="0 1 2 3 4 5"
echo "=== [1/2] trunk+columns shuffle, higgs ==="
PYTHONPATH=. .venv-tabfm/bin/python scripts/exp/influence_decay_tabfm.py --dataset higgs \
  --ns $NS --k 32 --n-query 50 --seeds $SEEDS --shuffle-columns \
  --out scripts/exp/k6b_higgs_colshuf.json --tag k6b-higgs-colshuf
echo "=== [2/2] full shuffle, magic ==="
PYTHONPATH=. .venv-tabfm/bin/python scripts/exp/influence_decay_tabfm.py --dataset magic \
  --ns $NS --k 32 --n-query 50 --seeds $SEEDS --shuffle-full \
  --out scripts/exp/k6b_magic_fullshuf.json --tag k6b-magic-fullshuf
echo "K6B ALL DONE"
