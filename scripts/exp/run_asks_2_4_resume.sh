#!/bin/bash
# Resume of the asks 1-4 queue after the 2026-08-09 pause
# (interrupted execution). Continues run_asks_1_4.sh from ask 2; ask 1 is
# complete, scored, and manifested, and the ask-2 device-consistency gate
# already passed (rel 8.94e-07, recorded in asks_1_4_queue.log), so
# neither is repeated. Registration:
# registrations/preregister_asks_1_4_2026-08-09.md (sha256 echoed
# below; the ask-1 AMENDMENT arms in that file run last, per their
# registered "after ASKS_1_4_QUEUE_DONE" slot).
#
# Post-reboot reproduction check runs FIRST: the stored CPU gate cell is
# recomputed and must reproduce bit-close (deterministic CPU path), which
# validates the whole restored environment before any registered cell.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PY=.venv-tabpfn/bin/python
PYV1=.venv-tabpfn-v1/bin/python
SEEDS="0 1 2 3 4 5"
NS4="64 128 256 512"
NS5="64 128 256 512 1024"
NS8="64 128 256 512 1024 2048 4096 8192"

echo "=== registration sha256 ==="
shasum -a 256 registrations/preregister_asks_1_4_2026-08-09.md

manifest () {
  PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script "$3" --note "preregister_asks_1_4_2026-08-09.md" \
    || echo "MANIFEST_FAILED $2"
}

echo "=== post-reboot reproduction check (cpu gate cell) ==="
rm -f scripts/exp/ask2_repro_cpu.json scripts/exp/ask2_repro_cpu.log
PYTHONPATH=. $PY scripts/exp/influence_decay_tabpfn.py --dataset higgs \
  --ns 64 --k 512 --n-query 50 --seeds 0 --position-clean --device cpu \
  --out scripts/exp/ask2_repro_cpu.json --tag ask2-repro-cpu \
  || echo "ASK2_REPRO_RUN_FAILED"
$PY - << 'EOF' || { echo "ASK2_REPRO_FAILED: environment does not reproduce the pre-pause cell; HALTING"; exit 1; }
import json
a = json.load(open("scripts/exp/ask2_cons_cpu.json"))[0]
b = json.load(open("scripts/exp/ask2_repro_cpu.json"))[0]
worst = 0.0
for k in ("Q_pair_max", "Q_pair", "Q_mean", "Q_max"):
    rel = abs(a[k] - b[k]) / max(abs(a[k]), 1e-30)
    worst = max(worst, rel)
    print(f"[repro] {k}: pre={a[k]:.9f} post={b[k]:.9f} rel={rel:.2e}")
assert worst <= 1e-9, f"post-reboot reproduction rel {worst:.2e} > 1e-9"
print(f"[repro] PASS worst rel {worst:.2e}")
EOF

echo "=== ASK 2: exact-max k=n arms (gate already passed pre-pause) ==="
for DS in higgs magic; do
  echo "--- ask2 v2.5 shipped exact-max $DS (mps)"
  rm -f scripts/exp/ask2_exact_v25_${DS}.json scripts/exp/ask2_exact_v25_${DS}.log
  PYTHONPATH=. $PY scripts/exp/influence_decay_tabpfn.py --dataset $DS \
    --ns $NS4 --k 512 --n-query 50 --seeds $SEEDS --position-clean \
    --device mps --out scripts/exp/ask2_exact_v25_${DS}.json \
    --tag ask2-exact-v25-${DS} || echo "ASK2_V25_${DS}_FAILED"
  manifest scripts/exp/ask2_exact_v25_${DS}.json ask2-exact-v25-${DS} scripts/exp/influence_decay_tabpfn.py
done
echo "--- ask2 v2.5 arm-A exact-max magic (rider, mps)"
rm -f scripts/exp/ask2_exact_v25A_magic.json scripts/exp/ask2_exact_v25A_magic.log
PYTHONPATH=. $PY scripts/exp/influence_decay_tabpfn.py --dataset magic \
  --ns $NS4 --k 512 --n-query 50 --seeds $SEEDS --position-clean \
  --device mps --t9-arm A --out scripts/exp/ask2_exact_v25A_magic.json \
  --tag ask2-exact-v25A-magic || echo "ASK2_V25A_MAGIC_FAILED"
manifest scripts/exp/ask2_exact_v25A_magic.json ask2-exact-v25A-magic scripts/exp/influence_decay_tabpfn.py
for DS in higgs magic; do
  echo "--- ask2 TabICLv2 exact-max $DS"
  rm -f scripts/exp/ask2_exact_tabicl_${DS}.json scripts/exp/ask2_exact_tabicl_${DS}.log
  PYTHONPATH=. $PY scripts/exp/influence_decay.py --dataset $DS \
    --ns $NS4 --k 512 --n-query 50 --seeds $SEEDS \
    --out scripts/exp/ask2_exact_tabicl_${DS}.json \
    --tag ask2-exact-tabicl-${DS} || echo "ASK2_TABICL_${DS}_FAILED"
  manifest scripts/exp/ask2_exact_tabicl_${DS}.json ask2-exact-tabicl-${DS} scripts/exp/influence_decay.py
done
echo "ASK2_ALL_DONE"

echo "=== ASK 3: Mitra-magic variance (cpu) ==="
rm -f scripts/exp/ask3_mitra_magic_var.json scripts/exp/ask3_mitra_magic_var.log
PYTHONPATH=. $PY scripts/exp/variance_vs_n.py --model mitra --dataset magic \
  --reps 24 --order-reps 8 --n-query 50 --store-probs \
  --out scripts/exp/ask3_mitra_magic_var.json --tag ask3-mitra-magic-var \
  || echo "ASK3_FAILED"
manifest scripts/exp/ask3_mitra_magic_var.json ask3-mitra-magic-var scripts/exp/variance_vs_n.py
echo "ASK3_ALL_DONE"

echo "=== ASK 4: spread reruns with stored probabilities ==="
for DS in higgs magic; do
  echo "--- ask4 v2.5 $DS (mps, R=48)"
  rm -f scripts/exp/ask4_v25_${DS}_var.json scripts/exp/ask4_v25_${DS}_var.log
  PYTHONPATH=. $PY scripts/exp/k10b_tabpfn.py --dataset $DS --ns $NS5 \
    --reps 48 --order-reps 8 --n-query 50 --device mps --store-probs \
    --out scripts/exp/ask4_v25_${DS}_var.json --tag ask4-v25-${DS}-var \
    || echo "ASK4_V25_${DS}_FAILED"
  manifest scripts/exp/ask4_v25_${DS}_var.json ask4-v25-${DS}-var scripts/exp/k10b_tabpfn.py
done
echo "--- ask4 v3 higgs (mps, R=24, exploratory)"
rm -f scripts/exp/ask4_v3_higgs_var.json scripts/exp/ask4_v3_higgs_var.log
PYTHONPATH=. $PY scripts/exp/k10b_tabpfn.py --dataset higgs --ns $NS5 \
  --reps 24 --order-reps 6 --n-query 50 --device mps --store-probs \
  --ckpt tabpfn-v3-classifier-v3_default.ckpt \
  --out scripts/exp/ask4_v3_higgs_var.json --tag ask4-v3-higgs-var \
  || echo "ASK4_V3_HIGGS_FAILED"
manifest scripts/exp/ask4_v3_higgs_var.json ask4-v3-higgs-var scripts/exp/k10b_tabpfn.py
echo "--- ask4 mitra higgs (cpu, R=24)"
rm -f scripts/exp/ask4_mitra_higgs_var.json scripts/exp/ask4_mitra_higgs_var.log
PYTHONPATH=. $PY scripts/exp/variance_vs_n.py --model mitra --dataset higgs \
  --reps 24 --order-reps 8 --n-query 50 --store-probs \
  --out scripts/exp/ask4_mitra_higgs_var.json --tag ask4-mitra-higgs-var \
  || echo "ASK4_MITRA_HIGGS_FAILED"
manifest scripts/exp/ask4_mitra_higgs_var.json ask4-mitra-higgs-var scripts/exp/variance_vs_n.py
echo "--- ask4 tabicl higgs trained (cpu, R=24)"
rm -f scripts/exp/ask4_tabicl_higgs_var.json scripts/exp/ask4_tabicl_higgs_var.log
PYTHONPATH=. $PY scripts/exp/variance_vs_n.py --model tabicl --dataset higgs \
  --reps 24 --order-reps 8 --n-query 50 --device cpu --store-probs \
  --out scripts/exp/ask4_tabicl_higgs_var.json --tag ask4-tabicl-higgs-var \
  || echo "ASK4_TABICL_HIGGS_FAILED"
manifest scripts/exp/ask4_tabicl_higgs_var.json ask4-tabicl-higgs-var scripts/exp/variance_vs_n.py
echo "--- ask4 g8-full shuffled TabICLv2 (cpu, R=24, rider)"
rm -f scripts/exp/ask4_g8full_higgs_var.json scripts/exp/ask4_g8full_higgs_var.log
PYTHONPATH=. $PY scripts/exp/variance_vs_n.py --model tabicl --dataset higgs \
  --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt --device cpu \
  --reps 24 --order-reps 8 --n-query 50 --store-probs \
  --out scripts/exp/ask4_g8full_higgs_var.json --tag ask4-g8full-higgs-var \
  || echo "ASK4_G8FULL_FAILED"
manifest scripts/exp/ask4_g8full_higgs_var.json ask4-g8full-higgs-var scripts/exp/variance_vs_n.py
echo "ASK4_ALL_DONE"

echo "=== ASK 1 AMENDMENT: v1 spread extended to n=8192 (cpu, v1 venv) ==="
for DS in higgs magic; do
  echo "--- amendment spread $DS (R=48, ns to 8192)"
  rm -f scripts/exp/amd1_v1_var_${DS}.json scripts/exp/amd1_v1_var_${DS}.log
  $PYV1 scripts/exp/tabpfn_v1_arms.py --mode spread --dataset $DS \
    --ns $NS8 --reps 48 --order-reps 8 --n-query 50 \
    --out scripts/exp/amd1_v1_var_${DS}.json --tag amd1-v1-var-${DS} \
    || echo "AMD1_VAR_${DS}_FAILED"
  manifest scripts/exp/amd1_v1_var_${DS}.json amd1-v1-var-${DS} scripts/exp/tabpfn_v1_arms.py
done
echo "--- amendment spread synthetic (R=200, ns to 8192)"
rm -f scripts/exp/amd1_v1_var_synthetic.json scripts/exp/amd1_v1_var_synthetic.log
$PYV1 scripts/exp/tabpfn_v1_arms.py --mode spread --dataset synthetic \
  --ns $NS8 --reps 200 --order-reps 8 \
  --out scripts/exp/amd1_v1_var_synthetic.json --tag amd1-v1-var-synthetic \
  || echo "AMD1_VAR_SYNTHETIC_FAILED"
manifest scripts/exp/amd1_v1_var_synthetic.json amd1-v1-var-synthetic scripts/exp/tabpfn_v1_arms.py
echo "AMD1_ALL_DONE"
echo "ASKS_RESUME_QUEUE_DONE"
