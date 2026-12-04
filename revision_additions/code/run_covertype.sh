#!/bin/zsh
cd <REVISION_DIR>/experiments
( for m in logreg knnsqrt hgb rf; do python covertype_disjoint.py --model $m --ns 1024 2048 4096 8192 16384 --out <REVISION_DIR>/results/cov_$m.npz; done; echo CPU_DONE ) > <REVISION_DIR>/logs/cov_cpu.log 2>&1 &
( python covertype_disjoint.py --model v25 --ns 1024 2048 4096 8192 --out <REVISION_DIR>/results/cov_v25.npz; python covertype_disjoint.py --model tabicl --ns 1024 2048 4096 8192 --out <REVISION_DIR>/results/cov_tabicl.npz; echo MPS_DONE ) > <REVISION_DIR>/logs/cov_mps.log 2>&1 &
wait
echo ALL_DONE
