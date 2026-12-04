#!/bin/bash
# Small closures (preregister_c5_smallclosures_2026-08-11.md).
# (a) shuffled-arm reruns with stored probabilities -> support CIs;
# (b) pol link-term accounting, analysis-only.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PYTAB=.venv-tabpfn/bin/python
PYICL=.venv/bin/python
PYMIT=.venv-mitra/bin/python
PP=".:scripts/exp"

echo "=== registration sha256 ==="
shasum -a 256 registrations/preregister_c5_smallclosures_2026-08-11.md

manifest () {
  PYTHONPATH=$PP $PYTAB scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script "$3" --note "preregister_c5_smallclosures_2026-08-11.md" \
    || echo "MANIFEST_FAILED $2"
}

echo "=== sc1 mitra-shuf rerun (cpu, R=24, store-probs) ==="
rm -f scripts/exp/sc1_mitra_shuf_var.json scripts/exp/sc1_mitra_shuf_var.log
PYTHONPATH=$PP $PYMIT scripts/exp/variance_vs_n.py --model mitra --dataset higgs \
  --state-dict scripts/exp/mitra_shuffled_trunk.safetensors \
  --reps 24 --order-reps 8 --n-query 50 --store-probs \
  --out scripts/exp/sc1_mitra_shuf_var.json --tag sc1-mitra-shuf-var \
  || echo "SC1_MITRA_FAILED"
manifest scripts/exp/sc1_mitra_shuf_var.json sc1-mitra-shuf-var scripts/exp/variance_vs_n.py

echo "=== sc1 tabicl-trunk-shuf rerun (cpu, R=24, store-probs) ==="
rm -f scripts/exp/sc1_tabicl_shuf_var.json scripts/exp/sc1_tabicl_shuf_var.log
PYTHONPATH=$PP $PYICL scripts/exp/variance_vs_n.py --model tabicl --dataset higgs \
  --model-path scripts/exp/tabicl_v2_shuffled_trunk.ckpt --device cpu \
  --reps 24 --order-reps 8 --n-query 50 --store-probs \
  --out scripts/exp/sc1_tabicl_shuf_var.json --tag sc1-tabicl-shuf-var \
  || echo "SC1_TABICL_FAILED"
manifest scripts/exp/sc1_tabicl_shuf_var.json sc1-tabicl-shuf-var scripts/exp/variance_vs_n.py

echo "=== reproduction gates vs production ==="
$PYTAB - <<'EOF'
import json
pairs = [("scripts/exp/sc1_mitra_shuf_var.json", "scripts/exp/k10_mitra_shuf.json"),
         ("scripts/exp/sc1_tabicl_shuf_var.json", "scripts/exp/k10_tabicl_shuf.json")]
worst = 0.0
for new, old in pairs:
    nb = {r["n"]: r for r in json.load(open(new))}
    ob = {r["n"]: r for r in json.load(open(old))}
    for n in sorted(ob):
        rel = abs(nb[n]["sd_mean"] - ob[n]["sd_mean"]) / max(abs(ob[n]["sd_mean"]), 1e-30)
        worst = max(worst, rel)
        print(f"{new.split('/')[-1]} n={n}: rel {rel:.2e}")
print("SC1_REPRO_GATE=" + ("PASS" if worst <= 1e-3 else f"FAIL {worst:.2e}"))
EOF

echo "=== support CIs (registered scorer) ==="
PYTHONPATH=$PP $PYMIT scripts/exp/spread_support_ci.py scripts/exp/sc1_mitra_shuf_var.json \
  --tag sc1-mitra-shuf || echo "SC1_CI_MITRA_FAILED"
PYTHONPATH=$PP $PYICL scripts/exp/spread_support_ci.py scripts/exp/sc1_tabicl_shuf_var.json \
  --tag sc1-tabicl-shuf || echo "SC1_CI_TABICL_FAILED"

echo "=== pol link-term accounting (analysis-only) ==="
PYTHONPATH=$PP $PYTAB scripts/exp/pol_link_score.py || echo "POL_LINK_FAILED"
echo "SC1_ALL_DONE"
