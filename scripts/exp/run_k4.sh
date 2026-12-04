#!/bin/bash
# K4d: TabFM influence grid, testing the registered prediction alpha(Q_mean) = -1.06 +/- 0.25.
# Registration: registrations/preregister_k4_tabfm_2026-08-02.md
cd <REPO_ROOT>
NS="64 128 256 512 1024 2048"; K=32; SEEDS="0 1 2 3 4 5"
for DS in higgs magic; do
  echo "=== TabFM trained, $DS ==="
  PYTHONPATH=. .venv-tabfm/bin/python scripts/exp/influence_decay_tabfm.py --dataset $DS \
    --ns $NS --k $K --n-query 50 --seeds $SEEDS \
    --out scripts/exp/k4_${DS}_tabfm.json --tag k4-$DS-tabfm
  echo "=== TabFM shuffled trunk, $DS ==="
  PYTHONPATH=. .venv-tabfm/bin/python scripts/exp/influence_decay_tabfm.py --dataset $DS \
    --ns $NS --k $K --n-query 50 --seeds $SEEDS --shuffle-trunk \
    --out scripts/exp/k4_${DS}_tabfm_shuf.json --tag k4-$DS-tabfm-shuf
done
echo "K4 ALL DONE"
