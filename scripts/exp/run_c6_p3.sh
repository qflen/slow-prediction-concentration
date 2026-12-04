#!/bin/bash
# Vendor-default seeded 8-member ensemble on higgs (R2 magic
# row transposed; scheme B, k=32, 6 seeds, ns 64-512, mps, both scales).
# Registration: registrations/preregister_c6_ensemble_higgs_2026-08-18.md
# (runner unchanged; scorer committed before any cell).
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PY=.venv-tabpfn/bin/python
echo "REGISTRATION_SHA256=$(shasum -a 256 registrations/preregister_c6_ensemble_higgs_2026-08-18.md | cut -d' ' -f1)"
echo "QUEUE_START=$(date '+%Y-%m-%dT%H:%M:%S')"
echo "=== ENS pre-gate: default-ensemble repeat determinism, higgs n=256 ==="
PYTHONPATH=.:scripts/exp $PY - <<'PYEOF'
import numpy as np, torch
from tabpfn import TabPFNClassifier
from scripts.exp._loaders import get_loader
ds = get_loader('higgs')()
Xtr, ytr = ds.X_train.reset_index(drop=True).values, ds.y_train.reset_index(drop=True).values
Xq = ds.X_test.reset_index(drop=True).values[:50]
rng = np.random.default_rng(0); si = rng.choice(len(Xtr), 256, replace=False)
ps = []
for rep in range(2):
    clf = TabPFNClassifier(model_path='tabpfn-v2.5-classifier-v2.5_default.ckpt',
                           n_estimators=8, device='mps', random_state=0,
                           inference_precision=torch.float32,
                           ignore_pretraining_limits=True)
    clf.fit(Xtr[si], ytr[si]); ps.append(clf.predict_proba(Xq))
d = float(np.abs(ps[0]-ps[1]).max())
print(f'ENS_PREGATE max|dp| = {d:.2e}', 'PASS' if d < 1e-6 else 'FAIL')
raise SystemExit(0 if d < 1e-6 else 3)
PYEOF
GATE=$?
if [ "$GATE" -ne 0 ]; then echo "ENS_PREGATE_FAILED: arm NOT run per registration"; echo "ENS_ALL_DONE"; exit 0; fi
T0=$(date +%s)
echo "=== ENS: TabPFN v2.5 higgs, vendor-default n_estimators=8, scheme B ==="
rm -f scripts/exp/ens_tabpfn_default_higgs.json scripts/exp/ens_tabpfn_default_higgs.log
PYTHONPATH=.:scripts/exp $PY scripts/exp/influence_decay_tabpfn.py --dataset higgs \
  --ns 64 128 256 512 --k 32 --seeds 0 1 2 3 4 5 --n-query 50 --position-clean --n-estimators 8 --device mps \
  --out scripts/exp/ens_tabpfn_default_higgs.json --tag ens-tabpfn-default-higgs || echo "ENS_FAILED rc=$?"
echo "ENS_WALL_S=$(( $(date +%s) - T0 ))"
PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json scripts/exp/ens_tabpfn_default_higgs.json \
  --tag ens-tabpfn-default-higgs --script scripts/exp/influence_decay_tabpfn.py \
  --note "P3 vendor-default ensemble on higgs, preregister_c6_ensemble_higgs_2026-08-18.md" \
  || echo "MANIFEST_FAILED"
echo "QUEUE_END=$(date '+%Y-%m-%dT%H:%M:%S')"
echo "ENS_ALL_DONE"
