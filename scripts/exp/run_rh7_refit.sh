#!/bin/bash
# RH7, the macOS system part: the k = n
# refit calibration (logistic regression and 5-NN, higgs and magic) rerun with
# stored deletion matrices, so Table 11's Q_pair_rms column fills for the three
# refit rows. Same machine and protocol as kn-refit-* (A4(a)), so
# the rerun must reproduce those artifacts' statistics exactly (the scorer halts
# otherwise). Registered: registrations/preregister_rh7_rms_2026-09-05.md.
cd <REPO_ROOT> || exit 1
set -a; . ./.env 2>/dev/null; set +a
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
REG=registrations/preregister_rh7_rms_2026-09-05.md
LOG=scripts/exp/rh7_refit_queue.log
echo "=== RH7 refit queue start $(date '+%Y-%m-%dT%H:%M:%S') ===" | tee -a $LOG
echo "REGISTRATION_RH7_SHA256=$(shasum -a 256 $REG | cut -d' ' -f1)  mtime $(stat -f '%Sm' -t '%Y-%m-%dT%H:%M:%S' $REG)" | tee -a $LOG
echo "GIT_HEAD=$(git rev-parse HEAD)" | tee -a $LOG
for DS in higgs magic; do
  OUT=scripts/exp/rh_refit_kn_${DS}_rms.json; rm -f $OUT ${OUT%.json}.log; rm -rf ${OUT%.json}_mats
  T0=$(date +%s)
  PYTHONPATH=. timeout 1800 $PY scripts/exp/influence_decay_refit.py --models logreg knn --dataset $DS \
    --ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --store-matrix --out $OUT 2>&1 | grep -v Warning | tee -a $LOG
  echo "--- rh-refit-kn-$DS-rms rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - T0 ))s" | tee -a $LOG
  [ -f $OUT ] && PYTHONPATH=. $PY scripts/exp/make_run_manifest.py --json $OUT --tag rh-refit-kn-$DS-rms --script scripts/exp/influence_decay_refit.py \
    --note "RH7 (priority 7 of the 2026-09-05 registrations) refit k = n rerun with stored matrices (A4(a) protocol), preregister_rh7_rms_2026-09-05.md; laptop CPU" | tee -a $LOG
done
echo "=== RH7 refit queue end $(date '+%Y-%m-%dT%H:%M:%S') ===" | tee -a $LOG
echo "RH7_REFIT_DONE" | tee -a $LOG
