#!/bin/bash
# RH3: TabPFN v3 on the
# deletion instrument on the cloud platform NVIDIA A100. Registered:
# registrations/preregister_rh3_v3_deletion_2026-09-05.md (payload copy's
# sha256 echoed below). Scorer committed before any cell: scripts/exp/rh_inf_score.py.
# Order: the four k = 32 arms (higgs shipped, higgs supported, magic shipped,
# magic supported), then the two all-deletion magic arms with stored matrices.
# Usage: run_rh3.sh [k32|exact|all]     (RESUME=1 skips arms whose JSON exists)
set -uo pipefail
W=/workspace; L=/opt/ticp-local
cd $W/ticp
# CPU thread cap: the container exposes the host's 128 cores while the instance has 16 vCPUs, and
# torch's default pool oversubscribes them (6 s per call instead of under 1 s, found 2026-09-05 10:25).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-6}
export TICP_PIN_NUMERICS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TICP_GIT_SHA=$(cat $W/ticp/.code_sha | sed 's/ticp_code_\(.*\)\.tar\.gz/\1/')  # added 11:38 after the RH2/RH3 manifests recorded an empty git_sha (filled post hoc, manifest_fixes.md)
export HF_HOME=$W/caches/hf HF_HUB_OFFLINE=1 TABPFN_MODEL_CACHE_DIR=$W/caches/tabpfn
RESUME=${RESUME:-0}
WHAT=${1:-all}
PP=".:scripts/exp"
PY=$L/venvs/tabpfn/bin/python
REG=$W/payload/registrations/preregister_rh3_v3_deletion_2026-09-05.md
LOG=scripts/exp/rh3_queue.log
CK="--ckpt tabpfn-v3-classifier-v3_default.ckpt"
COMMON="--ns 64 128 256 512 --n-query 50 --seeds 0 1 2 3 4 5 --position-clean --device cuda"

manifest () {  # manifest <json> <tag> <note>
  PYTHONPATH=$PP $PY scripts/exp/make_run_manifest.py --json "$1" --tag "$2" --script scripts/exp/influence_decay_tabpfn.py \
    --note "RH3 (the 2026-09-05 registrations priorities 3 and 6): $3; preregister_rh3_v3_deletion_2026-09-05.md; the cloud platform NVIDIA A100 80GB PCIe, cuda, fp32, TF32 off, deterministic algorithms" \
    || echo "MANIFEST_FAILED $2" | tee -a $LOG
}
arm () {  # arm <tag> <json> <timeout s> <note> <extra args...>
  local TAG=$1 OUT=$2 T=$3 NOTE=$4; shift 4
  if [ "$RESUME" = "1" ] && [ -f "$OUT" ]; then echo "--- $TAG already on disk (resume); skipped" | tee -a $LOG; return 0; fi
  rm -f "$OUT" "${OUT%.json}.log"; rm -rf "${OUT%.json}_mats"
  echo "--- $TAG start $(date -u '+%Y-%m-%dT%H:%M:%SZ') timeout=${T}s args: $*" | tee -a $LOG
  local T0=$(date +%s)
  PYTHONPATH=$PP timeout "$T" $PY scripts/exp/influence_decay_tabpfn.py --dataset ${TAG##*-} $CK $COMMON "$@" \
    --out "$OUT" --tag "$TAG" 2>&1 | grep -v Warning | tee -a $LOG
  local RC=${PIPESTATUS[0]}
  echo "--- $TAG rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date -u '+%H:%M:%S')" | tee -a $LOG
  [ -f "$OUT" ] && manifest "$OUT" "$TAG" "$NOTE"
  [ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED $TAG rc=$RC (cells completed before the cap stay in $OUT)" | tee -a $LOG
}

echo "=== RH3 queue ($WHAT) start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
echo "registration sha256: $(sha256sum $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "code: $(cat $W/ticp/.code_sha)" | tee -a $LOG
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a $LOG

if [ "$WHAT" = "k32" ] || [ "$WHAT" = "all" ]; then
  arm rh-v3-inf-higgs   scripts/exp/rh_v3_inf_higgs.json   5400 "D1 shipped v3, higgs, k = 32, scheme B" --k 32
  arm rh-v3A-inf-higgs  scripts/exp/rh_v3A_inf_higgs.json  5400 "D2 supported v3 (FINGERPRINT_FEATURE=False), higgs, k = 32, scheme B" --k 32 --t9-arm A
  arm rh-v3-inf-magic   scripts/exp/rh_v3_inf_magic.json   5400 "D3 shipped v3, magic, k = 32, scheme B (k12 protocol rerun on the instance; priority 6)" --k 32
  arm rh-v3A-inf-magic  scripts/exp/rh_v3A_inf_magic.json  5400 "D4 supported v3, magic, k = 32, scheme B (v3defp protocol rerun on the instance)" --k 32 --t9-arm A
fi
if [ "$WHAT" = "exact" ] || [ "$WHAT" = "all" ]; then
  arm rh-v3-exact-magic  scripts/exp/rh_v3_exact_magic.json  10800 "D5 shipped v3, magic, k = n, scheme B, stored matrices" --k 512 --store-matrix
  arm rh-v3A-exact-magic scripts/exp/rh_v3A_exact_magic.json 10800 "D6 supported v3, magic, k = n, scheme B, stored matrices" --k 512 --t9-arm A --store-matrix
fi
echo "=== RH3 queue ($WHAT) end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ===" | tee -a $LOG
