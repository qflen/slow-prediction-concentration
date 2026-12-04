# Pre-registration: A4(b), paired accuracy under the defingerprinted flag on higgs and magic

Date 2026-09-04. Status: registered before any cell runs. Author: the authors, executing
the 2026-09-04 decision record item A4(b) (the critique's weakness 2:
the abstract attaches "at no measured accuracy cost" to magic, where the
paired accuracy arm never ran; Table 15 covers the twelve strip datasets
only). Wall-clock stated in the 2026-09-04 run record before launch: about two
minutes CPU.

## Protocol (fixed now)

Everything is the priority-4 protocol
(preregister_c6_defp_accuracy_2026-08-18.md) verbatim, with the dataset
list replaced by the two production datasets. Runner:
scripts/exp/accuracy_vs_n.py, UNCHANGED, --model tabpfn (TabPFN v2.5
default checkpoint, n_estimators 1, fp32, package 8.2.0), --device cpu (the
strip arm's device), 200 fixed test queries (the first 200 test rows,
unfiltered), seeds 0-5, n in {64, 128, 256, 512}, two configurations per
dataset: shipped (no arm) and arm A (FINGERPRINT_FEATURE=False through the
ladder's constructor-level override, with the k10b gates: exact repeat
determinism of the arm and a nonzero effect against the unmodified
configuration; halt on failure). Datasets: higgs (the production loader,
50,000-row cap) and magic. 2 datasets x 4 n x 6 seeds x 2 configurations =
96 fit-plus-predict calls in four runner invocations, each manifested
(tags dacc-higgs-0, dacc-higgs-A, dacc-magic-0, dacc-magic-A). Scorer:
scripts/exp/dacc_prod_score.py (the scorer with the dataset list and the
per-dataset interval as the primary unit), committed with this file before
any cell. Queue: scripts/exp/run_a4.sh, which echoes this file's sha256 at
launch.

## Statistics (fixed now)

Paired delta per (dataset, n, seed): d = acc_defp - acc_shipped (positive
= defingerprinted more accurate). Per dataset: mean d over its 24 cells,
SE over cells, 95% CI by t on 23 df; per n within dataset: mean over the
six seeds. All-cells mean over the 48 cells with SE over cells,
descriptive. Shipped and defingerprinted accuracy per dataset per n
reported beside.

## Predictions (honest priors, decided now; 4 units)

- B1: for each of higgs and magic, the per-dataset paired delta is >=
  -0.010 and its 95% CI contains 0 ("no measured cost"). Prior 0.70 (the
  strip's twelve deltas ran -0.4 to +1.0 pp, none past 1.8 SE; the
  feature is a duplicate-row disambiguator, and neither dataset carries
  duplicate rows of note).
- B2: no dataset with a paired drop worse than -0.020 at >= 3 SE. Prior
  0.80.
- B3: at n = 512, the per-dataset delta is >= -0.010 on both datasets.
  Prior 0.75.
- B4: both k10b gates pass on both datasets. Prior 0.90.

## Outcome mapping, binding wording (decided now; either branch lands)

HOLD (B1 and B2 hit on both datasets): the strip-scoped qualifier that
the 2026-09-04 drafts carry ("at no measured accuracy cost on twelve
further datasets"; Section 4.5's "on the twelve strip datasets"; Section
5's "(twelve datasets, 288 cells, ...)") reverts to the plain "at no
measured accuracy cost" at every site, Table 15 gains two rows (higgs,
magic: delta, SE, shipped and defingerprinted accuracy at 512) with the
pooled line restated over fourteen datasets, Section 4.5's per-dataset
range is restated over fourteen, and S10 gains the four run tags. Noted
in the 2026-09-04 results record for us.

REAL COST (B1 or B2 miss on the negative side on either dataset): the
qualifier stays, Section 4.5 gains "on higgs and magic themselves the
paired change is X and Y", and the practice paragraph names the dataset
with the cost. Significant POSITIVE delta (CI above 0 and >= +0.010): "a
small measured accuracy cost of the shipped default (X)" at the same
sites. B4 MISS: the failing dataset is reported unmeasured with its gate
value.

## Cost cap and deviation policy

Cap: 15 minutes wall-clock for the four invocations (projected about
two). Deviations logged in the deviations log and disclosed at scoring; no
scoring before all four invocations complete.
