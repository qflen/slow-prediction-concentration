#!/bin/bash
# RH4 conditional addendum: Mitra on higgs at k = n with stored matrices on
# the macOS system's CPU, the whole grid 64 to 256, six seeds, 6 h cap.
# Registration: registrations/preregister_rh4b_mitra_exact_higgs_laptop_2026-09-05.md (conditional; references RH4 units F6a, F6b, F7).
set -uo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
PY=.venv-mitra/bin/python
OUT=scripts/exp/rh_mitra_exact_higgs_laptop.json; LOG=scripts/exp/rh4_laptop_queue.log
REG=registrations/preregister_rh4b_mitra_exact_higgs_laptop_2026-09-05.md
echo "=== RH4 laptop F6 start $(date '+%Y-%m-%dT%H:%M:%S%z') ===" | tee -a $LOG
echo "registration sha256: $(shasum -a 256 $REG | cut -d' ' -f1)  $(basename $REG)" | tee -a $LOG
echo "GIT_HEAD=$(git rev-parse HEAD)" | tee -a $LOG
rm -f "$OUT" "${OUT%.json}.log"; rm -rf "${OUT%.json}_mats"
echo "--- rh-mitra-exact-higgs-laptop start $(date '+%Y-%m-%dT%H:%M:%S%z') timeout=21600s" | tee -a $LOG
T0=$(date +%s)
PYTHONPATH=.:scripts/exp timeout 21600 $PY scripts/exp/influence_decay_mitra.py --ns 64 128 256 --k 512 --store-matrix --dataset higgs --n-query 50 --seeds 0 1 2 3 4 5 --deterministic --out "$OUT" --tag rh-mitra-exact-higgs-laptop 2>&1 | grep -v Warning | tee -a $LOG
RC=${PIPESTATUS[0]}
echo "--- rh-mitra-exact-higgs-laptop rc=$RC wall=$(( $(date +%s) - T0 ))s end $(date '+%H:%M:%S')" | tee -a $LOG
[ -f "$OUT" ] && PYTHONPATH=.:scripts/exp $PY scripts/exp/make_run_manifest.py --json "$OUT" --tag rh-mitra-exact-higgs-laptop --script scripts/exp/influence_decay_mitra.py --note "RH4 conditional addendum: Mitra higgs k = n, 64 to 256, stored matrices, deterministic harness, laptop CPU (the instance's capped attempt stays in S11 as the first); preregister_rh4b_mitra_exact_higgs_laptop_2026-09-05.md" | tee -a $LOG
[ $RC -eq 0 ] || echo "ARM_FAILED_OR_CAPPED rh-mitra-exact-higgs-laptop rc=$RC" | tee -a $LOG
