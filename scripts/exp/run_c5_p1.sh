#!/bin/bash
# Extended-window spread arms
# (preregister_c5_extwindow_2026-08-11.md; R = 48 for the v2.5 arms per
# the pre-data addendum). Serial; the MPS is owned by
# one arm at a time. Tier arms are CPU and run after the v2.5 arms
# behind the registered 5 h gate. The mitra tier arm runs in two
# invocations (64..2048, then 4096 behind the 40-min descope gate);
# per-cell rng is independent across cells (fresh default_rng per rep
# and per floor permutation), so the merged file is bit-identical to a
# single-invocation run.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PYTAB=.venv-tabpfn/bin/python
PYICL=.venv/bin/python
PYMIT=.venv-mitra/bin/python
PP=".:scripts/exp"
NS8="64 128 256 512 1024 2048 4096 8192"
NS7="64 128 256 512 1024 2048 4096"
T_START=$(date +%s)

echo "=== registration sha256 ==="
shasum -a 256 registrations/preregister_c5_extwindow_2026-08-11.md

manifest () {
  PYTHONPATH=$PP $PYTAB scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script "$3" --note "preregister_c5_extwindow_2026-08-11.md" \
    || echo "MANIFEST_FAILED $2"
}

for DS in higgs magic; do
  echo "=== ext1 v2.5 $DS (mps, R=48, ns to 8192) ==="
  rm -f scripts/exp/ext1_v25_${DS}.json scripts/exp/ext1_v25_${DS}.log
  PYTHONPATH=$PP $PYTAB scripts/exp/k10b_tabpfn.py --dataset $DS --ns $NS8 \
    --reps 48 --order-reps 8 --n-query 50 --device mps --store-probs \
    --out scripts/exp/ext1_v25_${DS}.json --tag ext1-v25-${DS} \
    || echo "EXT1_V25_${DS}_FAILED"
  manifest scripts/exp/ext1_v25_${DS}.json ext1-v25-${DS} scripts/exp/k10b_tabpfn.py
done
echo "EXT1_V25_DONE"

T_V25=$(date +%s)
ELAPSED=$((T_V25 - T_START))
if [ $ELAPSED -gt 18000 ]; then
  echo "TIER_DESCOPED elapsed=${ELAPSED}s exceeds registered 5h gate"
else
  echo "=== ext1 tabicl higgs (cpu, R=24, ns to 4096) ==="
  rm -f scripts/exp/ext1_tabicl_higgs.json scripts/exp/ext1_tabicl_higgs.log
  PYTHONPATH=$PP $PYICL scripts/exp/variance_vs_n.py --model tabicl --dataset higgs \
    --ns $NS7 --reps 24 --order-reps 8 --n-query 50 --device cpu --store-probs \
    --out scripts/exp/ext1_tabicl_higgs.json --tag ext1-tabicl-higgs \
    || echo "EXT1_TABICL_FAILED"
  manifest scripts/exp/ext1_tabicl_higgs.json ext1-tabicl-higgs scripts/exp/variance_vs_n.py

  echo "=== ext1 mitra higgs stage 1 (cpu, R=24, ns to 2048) ==="
  rm -f scripts/exp/ext1_mitra_higgs_part1.json scripts/exp/ext1_mitra_higgs_part1.log
  rm -f scripts/exp/ext1_mitra_higgs_part2.json scripts/exp/ext1_mitra_higgs_part2.log
  rm -f scripts/exp/ext1_mitra_higgs.json scripts/exp/ext1_mitra_higgs.log
  T_M1=$(date +%s)
  PYTHONPATH=$PP $PYMIT scripts/exp/variance_vs_n.py --model mitra --dataset higgs \
    --ns 64 128 256 512 1024 2048 --reps 24 --order-reps 8 --n-query 50 --store-probs \
    --out scripts/exp/ext1_mitra_higgs_part1.json --tag ext1-mitra-higgs \
    || echo "EXT1_MITRA_P1_FAILED"
  # 40-min descope gate on the n=2048 cell (registered): the cell's own
  # "sec" field is authoritative.
  GATE=$($PYTAB - <<'EOF'
import json
try:
    rows = json.load(open("scripts/exp/ext1_mitra_higgs_part1.json"))
    c = [r for r in rows if r["n"] == 2048]
    print("RUN4096" if c and c[0]["sec"] <= 2400 else "DROP4096")
except Exception:
    print("DROP4096")
EOF
)
  echo "MITRA_4096_GATE=$GATE"
  if [ "$GATE" = "RUN4096" ]; then
    echo "=== ext1 mitra higgs stage 2 (cpu, n=4096) ==="
    PYTHONPATH=$PP $PYMIT scripts/exp/variance_vs_n.py --model mitra --dataset higgs \
      --ns 4096 --reps 24 --order-reps 8 --n-query 50 --store-probs \
      --out scripts/exp/ext1_mitra_higgs_part2.json --tag ext1-mitra-higgs \
      || echo "EXT1_MITRA_P2_FAILED"
  fi
  $PYTAB - <<'EOF'
import json, os
rows = json.load(open("scripts/exp/ext1_mitra_higgs_part1.json"))
if os.path.exists("scripts/exp/ext1_mitra_higgs_part2.json"):
    rows += json.load(open("scripts/exp/ext1_mitra_higgs_part2.json"))
rows.sort(key=lambda r: r["n"])
json.dump(rows, open("scripts/exp/ext1_mitra_higgs.json", "w"), indent=2)
print(f"merged {len(rows)} cells -> scripts/exp/ext1_mitra_higgs.json")
EOF
  cat scripts/exp/ext1_mitra_higgs_part1.log scripts/exp/ext1_mitra_higgs_part2.log \
    > scripts/exp/ext1_mitra_higgs.log 2>/dev/null
  manifest scripts/exp/ext1_mitra_higgs.json ext1-mitra-higgs scripts/exp/variance_vs_n.py
fi
echo "EXT1_ALL_DONE"
