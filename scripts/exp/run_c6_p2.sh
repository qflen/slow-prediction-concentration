#!/bin/bash
# TabFM support-draw spread arms (K10 row; R = 24, order-reps
# 8, 50 queries, ns 64-1024, mps, single-view fp32; store-probs).
# Registration: registrations/preregister_c6_tabfm_spread_2026-08-18.md
# (runner branch + scorer committed before any cell).
# Magic tier runs after higgs unless the higgs arm
# exceeded 30 min wall-clock (registered contention descope).
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PYTFM=.venv-tabfm/bin/python
PYTAB=.venv-tabpfn/bin/python
PP=".:scripts/exp"
echo "REGISTRATION_SHA256=$(shasum -a 256 registrations/preregister_c6_tabfm_spread_2026-08-18.md | cut -d' ' -f1)"
echo "QUEUE_START=$(date '+%Y-%m-%dT%H:%M:%S')"
manifest () {
  PYTHONPATH=. $PYTAB scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script scripts/exp/variance_vs_n.py \
    --note "P2 TabFM spread arm, preregister_c6_tabfm_spread_2026-08-18.md" \
    || echo "MANIFEST_FAILED $2"
}
T0=$(date +%s)
echo "=== tfs tabfm higgs (mps, R=24) ==="
rm -f scripts/exp/tfs_tabfm_higgs.json scripts/exp/tfs_tabfm_higgs.log
PYTHONPATH=$PP $PYTFM scripts/exp/variance_vs_n.py --model tabfm --dataset higgs \
  --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50 --device mps --store-probs \
  --out scripts/exp/tfs_tabfm_higgs.json --tag tfs-tabfm-higgs || echo "TFS_HIGGS_FAILED rc=$?"
manifest scripts/exp/tfs_tabfm_higgs.json tfs-tabfm-higgs
T1=$(date +%s); echo "TFS_HIGGS_WALL_S=$((T1-T0))"
if [ $((T1-T0)) -gt 1800 ]; then
  echo "TFS_MAGIC_TIER_DESCOPED: higgs arm exceeded the registered 30 min gate"
else
  echo "=== tfs tabfm magic (mps, R=24, tier) ==="
  rm -f scripts/exp/tfs_tabfm_magic.json scripts/exp/tfs_tabfm_magic.log
  PYTHONPATH=$PP $PYTFM scripts/exp/variance_vs_n.py --model tabfm --dataset magic \
    --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50 --device mps --store-probs \
    --out scripts/exp/tfs_tabfm_magic.json --tag tfs-tabfm-magic || echo "TFS_MAGIC_FAILED rc=$?"
  manifest scripts/exp/tfs_tabfm_magic.json tfs-tabfm-magic
fi
echo "QUEUE_END=$(date '+%Y-%m-%dT%H:%M:%S')"
echo "TFS_ALL_DONE"
