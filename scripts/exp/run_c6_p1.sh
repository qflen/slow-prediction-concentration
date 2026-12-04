#!/bin/bash
# Stage b: disjoint-partition spread arms
# (preregister_c6_overlap_2026-08-18.md; runner ovl_disjoint.py and scorer
# ovl_score.py committed before any cell). Serial: v2.5 magic (mps), v1
# magic (cpu, pinned 0.1.8 env), then the higgs secondary arms behind the
# registered 3.0 h contention gate. Reproduction gates halt an arm before
# any partition cell. Stage a (analysis-only) is computed by the scorer
# AFTER every cell of this queue completes (same-day scoring, no mid-run
# scoring).
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PYTAB=.venv-tabpfn/bin/python
PYV1=.venv-tabpfn-v1/bin/python
T_START=$(date +%s)
echo "REGISTRATION_SHA256=$(shasum -a 256 registrations/preregister_c6_overlap_2026-08-18.md | cut -d' ' -f1)"
echo "QUEUE_START=$(date '+%Y-%m-%dT%H:%M:%S')"

manifest () {
  PYTHONPATH=. $PYTAB scripts/exp/make_run_manifest.py --json "$1" --tag "$2" \
    --script scripts/exp/ovl_disjoint.py \
    --note "P1 stage-b disjoint-partition arm, preregister_c6_overlap_2026-08-18.md" \
    || echo "MANIFEST_FAILED $2"
}

MAGIC_CELLS="512:4 1024:7 2048:14 4096:32"
HIGGS_CELLS="2048:6 4096:11 8192:12"

echo "=== ovl v2.5 magic (mps) ==="
rm -f scripts/exp/ovl_v25_magic.json scripts/exp/ovl_v25_magic.log
PYTHONPATH=. $PYTAB scripts/exp/ovl_disjoint.py --model v25 --dataset magic \
  --cells $MAGIC_CELLS --ref scripts/exp/ext1_v25_magic.json --device mps \
  --out scripts/exp/ovl_v25_magic.json --tag ovl-v25-magic || echo "OVL_V25_MAGIC_FAILED rc=$?"
manifest scripts/exp/ovl_v25_magic.json ovl-v25-magic

echo "=== ovl v1 magic (cpu, .venv-tabpfn-v1) ==="
rm -f scripts/exp/ovl_v1_magic.json scripts/exp/ovl_v1_magic.log
$PYV1 scripts/exp/ovl_disjoint.py --model v1 --dataset magic \
  --cells $MAGIC_CELLS --ref scripts/exp/amd1_v1_var_magic.json \
  --out scripts/exp/ovl_v1_magic.json --tag ovl-v1-magic || echo "OVL_V1_MAGIC_FAILED rc=$?"
manifest scripts/exp/ovl_v1_magic.json ovl-v1-magic

ELAPSED=$(( $(date +%s) - T_START ))
if [ $ELAPSED -gt 10800 ]; then
  echo "HIGGS_SECONDARY_DESCOPED elapsed=${ELAPSED}s exceeds registered 3.0 h gate: 8192 cells only"
  HIGGS_CELLS="8192:12"
fi

echo "=== ovl v2.5 higgs (mps) ==="
rm -f scripts/exp/ovl_v25_higgs.json scripts/exp/ovl_v25_higgs.log
PYTHONPATH=. $PYTAB scripts/exp/ovl_disjoint.py --model v25 --dataset higgs \
  --cells $HIGGS_CELLS --ref scripts/exp/ext1_v25_higgs.json --device mps \
  --out scripts/exp/ovl_v25_higgs.json --tag ovl-v25-higgs || echo "OVL_V25_HIGGS_FAILED rc=$?"
manifest scripts/exp/ovl_v25_higgs.json ovl-v25-higgs

echo "=== ovl v1 higgs (cpu) ==="
rm -f scripts/exp/ovl_v1_higgs.json scripts/exp/ovl_v1_higgs.log
$PYV1 scripts/exp/ovl_disjoint.py --model v1 --dataset higgs \
  --cells $HIGGS_CELLS --ref scripts/exp/amd1_v1_var_higgs.json \
  --out scripts/exp/ovl_v1_higgs.json --tag ovl-v1-higgs || echo "OVL_V1_HIGGS_FAILED rc=$?"
manifest scripts/exp/ovl_v1_higgs.json ovl-v1-higgs

echo "QUEUE_END=$(date '+%Y-%m-%dT%H:%M:%S') elapsed=$(( $(date +%s) - T_START ))s"
echo "OVL_ALL_DONE"
