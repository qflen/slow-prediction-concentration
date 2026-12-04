#!/bin/zsh
# R1 (14 datasets, stored draws) then R2 (disjoint higgs, first 24 supports, 1024-16384). CPU only.
PY=python
D=<REVISION_DIR>
cd $D/experiments
$PY fit_adaptive.py --dataset higgs_full --ref dh-v25-higgs --gate dh-logreg-higgs --reps 24 --nmin 1024 --nmax 16384 --out $D/results/r2_dh_higgs.npz
$PY fit_adaptive.py --dataset higgs --ref ask4-v25-higgs-var --gate ca-logreg-higgs --reps 48 --out $D/results/r1_higgs.npz
$PY fit_adaptive.py --dataset magic --ref ask4-v25-magic-var --gate ca-logreg-magic --reps 48 --out $D/results/r1_magic.npz
for ds in electricity jm1 phoneme numerai churn wilt credit_gmsc covertype_b pol house_16h miniboone eye_movements; do
  $PY fit_adaptive.py --dataset $ds --ref sa-$ds --gate rs-logreg-$ds --reps 24 --out $D/results/r1_$ds.npz
done
echo ALL_DONE
