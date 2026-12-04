# Original TabICLv2 RMS matrices

The 48 NPZ files in `scripts/exp/rms_tabicl_{higgs,magic}_mats/` are the original
outputs of the 22 August 2026 `rms-tabicl-higgs` and `rms-tabicl-magic` runs.
Each dataset has four support sizes (64, 128, 256, 512) and six seeds. The run
used `influence_decay.py --store-matrix` at recorded git revision
`31604d3a4490e8ca9daf3006b3d23b976721458a`; the runner's recorded SHA-256
is `47cb44202e1e6a53f967bd1c37aa5b1236ebd5b23d0b3247e3f38a0c4a3a1968`.
The original local matrix directories were omitted from earlier packages because
they were untracked. No model inference was used to replace them.

Each file holds `D`, `DP`, `base`, `basep`, `ki`, `si` and `sel` without Python
objects. The original `rms_tabicl_{higgs,magic}.json` records, the earlier
`ask2_exact_tabicl_{higgs,magic}.json` comparison records, and `rms_score.json`
are included. All 48 file hashes appear in the code manifest.

From the extracted code root, with the analysis requirements installed, run:

    python scripts/exp/verify_recovered_rms.py --code . \
      --matrices scripts/exp --out rms_verification.json

This independently computes pair mean, maximum and RMS from the matrices,
refits all eight margin/probability exponents, and compares them with the
original cell and score records. It verifies support/deletion draws and derives
the selected query row IDs from the saved query positions and the published
input split. Selected query labels agree with the clean-correct criterion.
It does not reconstruct predictions for rejected candidate queries.

The margin RMS exponents are 0.961536 (higgs) and 0.829435 (magic); probability
RMS exponents are 0.978186 and 1.045105. These are the values already reported
in the paper after rounding. The local run log and file times support the
recorded execution sequence but do not supply an independent registration
timestamp. The historical checkpoint binary is not included or hashed.

Other historical deletion matrices were also located and checked during the
release audit, but this ZIP's 100 MB limit does not permit the full recovered
set alongside the previous evidence. Only the 48 matrices named above are
distributed in this submission. The principal August fingerprint ladder did
not store raw deletion matrices.
