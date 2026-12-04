#!/bin/zsh
# R3 influence -> R4 -> R3 spread, sequential (one MPS job at a time).
W=<CODE_ROOT>
PFN=python; ICL=python; SK=python
D=<REVISION_DIR>; cd $D/experiments; R=$D/results
$PFN r3_noise.py --part influence --model v25A   --datasets magic pol --out $R/r3_infl_v25A.npz
$PFN r3_noise.py --part influence --model v25    --datasets magic pol --out $R/r3_infl_v25.npz
$ICL r3_noise.py --part influence --model tabicl --datasets magic pol --out $R/r3_infl_tabicl.npz
$SK  r3_noise.py --part influence --model logreg --datasets magic pol --out $R/r3_infl_logreg.npz
$PFN r4_remove.py --model v25A   --out $R/r4_v25A.npz
$PFN r4_remove.py --model v25    --out $R/r4_v25.npz
$ICL r4_remove.py --model tabicl --out $R/r4_tabicl.npz
$SK  r4_remove.py --model logreg --out $R/r4_logreg.npz
for m in v25 v25A; do $PFN r3_noise.py --part spread --model $m --datasets magic pol wilt higgs --out $R/r3_spread_$m.npz; done
$ICL r3_noise.py --part spread --model tabicl --datasets magic pol wilt higgs --out $R/r3_spread_tabicl.npz
$SK  r3_noise.py --part spread --model logreg --datasets magic pol wilt higgs --out $R/r3_spread_logreg.npz
$SK  r3_noise.py --part spread --model rf     --datasets magic pol wilt higgs --out $R/r3_spread_rf.npz
echo ALL_DONE
