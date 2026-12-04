#!/bin/bash
# Queue chain: the MPS chain waits for the DH MPS queue, then runs SA, VE (v2.5), RMS;
# the CPU chain waits for the DH Mitra arm, then runs VE (Mitra vendor stack).
# Usage: run_c9_chain.sh mps | cpu
cd <REPO_ROOT>
LOG=scripts/exp/c9_chain_$1.log
echo "=== chain $1 start $(date) ===" | tee -a $LOG
if [ "$1" = "mps" ]; then
  until grep -q "DH_MPS_QUEUE_DONE" scripts/exp/dh_queue_mps.log 2>/dev/null; do sleep 60; done
  echo "DH MPS queue done; SA GO $(date)" | tee -a $LOG
  bash scripts/exp/run_sa_ve.sh sa >> scripts/exp/sa_ve_queue_sa.out 2>&1
  echo "SA done; VE v2.5 GO $(date)" | tee -a $LOG
  bash scripts/exp/run_sa_ve.sh ve_v25 >> scripts/exp/sa_ve_queue_ve_v25.out 2>&1
  echo "VE v2.5 done; RMS GO $(date)" | tee -a $LOG
  bash scripts/exp/run_rms.sh >> scripts/exp/rms_queue.out 2>&1
  echo "RMS done $(date)" | tee -a $LOG
fi
if [ "$1" = "cpu" ]; then
  until grep -q "DH_MITRA_DONE" scripts/exp/dh_queue_mitra.log 2>/dev/null; do sleep 60; done
  echo "DH Mitra arm done; VE Mitra GO $(date)" | tee -a $LOG
  bash scripts/exp/run_sa_ve.sh ve_mitra >> scripts/exp/sa_ve_queue_ve_mitra.out 2>&1
  echo "VE Mitra done $(date)" | tee -a $LOG
fi
echo "=== chain $1 end $(date) ===" | tee -a $LOG
