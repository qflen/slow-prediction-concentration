# Pre-registration: priority 5, small closures (shuffled-arm support CIs; pol link-term accounting)

Date 2026-08-11. Status: registered before any cell runs (the pol item
is analysis-only over stored artifacts; registered before the analysis
runs). Author: the authors, executing priority 5 of the schedule as
ONE bundled registration. Post-closure rule: integration reopens the critique.

## (a) Support-resampled CIs for the two shuffled arms that lack them

Motivation: the critique's q2 ("will you publish support-resampled
CIs for the Mitra-shuffled and trunk-shuffled arms? does 'one
comfortably' survive support resampling?"); tab:spread's two dashes;
the evidential-standard asymmetry item (the randomized side of the
central contrast held to a weaker uncertainty standard).

Protocol: rerun BOTH arms with stored probabilities, everything else
matched to production (R = 24, cpu, same seeds 10_000+r; order-reps 8
added per the ask-4 convention so the cells gain floors):

- sc1-mitra-shuf: variance_vs_n.py --model mitra --dataset higgs
  --state-dict scripts/exp/mitra_shuffled_trunk.safetensors --reps 24
  --order-reps 8 --n-query 50 --store-probs (production:
  k10-mitra-shuf, slope -0.5458).
- sc1-tabicl-shuf: variance_vs_n.py --model tabicl --dataset higgs
  --model-path scripts/exp/tabicl_v2_shuffled_trunk.ckpt --device cpu
  --reps 24 --order-reps 8 --n-query 50 --store-probs (production:
  k10-tabicl-shuf, slope -0.335).

REPRODUCTION GATE (halt -> diagnosis): each rerun cell's sd_mean must
match its production twin (k10_mitra_shuf.json / k10_tabicl_shuf.json)
at relative difference <= 1e-3 (cpu arms; ask-4 measured 0.0 exactly
for mitra/cpu and 1.18e-6 for the tabicl wrapper).

Scorer: spread_support_ci.py, ALREADY COMMITTED, the registered ask-4
statistic verbatim (paired-by-rep-index, B = 10_000, rng(0), 95
percent percentile CI, P(slope <= -0.5), fixed unconfounded cell set).

Registered cells: 2 arms x 5 ns. Predictions (honest priors):

- S1: sc1-mitra-shuf support CI vs -0.5, three-way: entirely below
  (attainment survives) / contains / entirely above. Priors 45 / 50 /
  5 (modal branch: contains; R = 24 support resampling widened every
  ask-4 CI to ~0.07-0.19, and the point slope -0.546 sits within
  ~0.05 of the bar).
- S2: sc1-tabicl-shuf support CI entirely ABOVE -0.5 (the
  trunk-shuffled arm is non-attaining at -0.335 and stays so under
  support resampling). Prior 80 percent.
- S3: both reproduction gates pass at <= 1e-3. Prior 80 percent.

Outcome mapping, binding: tab:spread's two support-CI dashes are
REPLACED by the measured intervals; the "-0.55" citations gain the
support CI at every site; S1 "entirely below" -> "attains, resolved
under support resampling"; S1 "contains" -> the G8 wording ("at the
bar / not resolved by support resampling", P(attain) printed), and
the abstract/intro/conclusion sentences that currently distinguish
the -0.55 arm from the even-odds G8 arm are re-worded to whatever the
measured interval supports (if both attaining controls are now
straddles, the "one comfortably, one at even odds" contrast collapses
to "both at/near the bar under support resampling" and every site
updates); S1 "entirely above" (surprise) -> the Mitra-shuffled
attainment claim is WITHDRAWN with the miss named, and the controls
passage is reworded (the G8 arm becomes the only attaining-at-the-bar
control). S2 MISS -> the non-attainment wording for the trunk arm is
scoped to the query CI with the straddle stated. The
evidential-asymmetry disclosure sentence is RETIRED in every branch
(both sides then carry support CIs).

## (b) pol link-term accounting (analysis-only)

Motivation: the critique's q3 ("pol's probability-scale exponent
(1.005 +/- 0.119) sits 0.64 above its margin twin (0.367 +/- 0.055),
far beyond the +0.07/+0.17 link-term accounting validated on the
primary datasets. What carries pol's gap?").

Protocol: the t6-0 0a statistic VERBATIM, applied to the stored
strip-pol influence artifact (scripts/exp/strip_pol_inf.json, 24
cells; ZERO model calls): per seed, gamma = -dlogJ/dlogn with J =
mean_q p_q(1-p_q) from stored base_p; delta = alpha(Q_mean_p) -
alpha(Q_mean); r = delta - gamma; identity iff |mean r| < 2 SE(r).
Share reported as gamma_mean / delta_mean. Scorer:
scripts/exp/pol_link_score.py, committed before the analysis runs.

- S4: the link identity does NOT close pol's gap (|mean r| >= 2
  SE(r)). Prior 60 percent (pol's 0.64 sits far beyond the validated
  +0.07/+0.17 link terms; something else likely carries part of it).

Outcome mapping: the strip passage (and Appendix L's pol note) gains
one sentence reporting the measured share: S4 MISS (identity holds)
-> "pol's probability-margin gap is carried by the sigmoid link term
(share X, residual r = Y +/- Z)", and pol stops being an outlier to
the margin-scale-privileging discussion; S4 HIT -> "the link term
carries share X of pol's gap; the residual R +/- SE is not accounted
by the identity", reported as an open item in the same sentence.
The critique's q3 is answered either way.

## RESULTS, scored 2026-08-11 same-day (registered counts met: 2 arms
## x 5 cells; scorers spread_support_ci.py (pre-committed) and
## pol_link_score.py (committed before the analysis ran))

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| S1 | mitra-shuf support CI three-way (45 below / 50 contains / 5 above) | point -0.546, CI [-0.682, -0.436] CONTAINS -1/2, P(attain) 0.800 | HIT (modal branch) |
| S2 | tabicl-trunk-shuf CI entirely above -1/2 | [-0.386, -0.282], P(attain) 0.000 | HIT |
| S3 | both reproduction gates <= 1e-3 | mitra 0.0 exactly; tabicl <= 1.06e-6 | HIT |
| S4 | link identity does NOT close pol's gap | identity HOLDS: r = +0.026 +/- 0.017 (\|r\| < 2 SE), share 0.96 | MISS |

Ledger: 3 HIT + 1 MISS.

THE CONSEQUENCE (S1, and it is the biggest wording change of this work): BOTH attaining randomized copies are now unresolved under
support resampling. Mitra-shuffled, which the draft cites as attaining
"at -0.55", has support CI [-0.682, -0.436] containing -1/2 at
P(attain) = 0.80; the full-scope TabICLv2 shuffle was already at
P(attain) = 0.51. The registered mapping fires as written: the "one
comfortably / one at the bar at even odds" contrast COLLAPSES to
"both reach the bar, neither resolved by support resampling", and
every site carrying it (abstract, intro finding 1, 4.1, conclusion)
is reworded. The trained side is unaffected and remains the resolved
half of the contrast: all eight trained support CIs lie entirely above
-1/2. The evidential-asymmetry disclosure is RETIRED: every arm in
tab:spread now carries a support interval.

POL (S4 MISS, informative): the sigmoid link identity ACCOUNTS for
pol's probability-versus-margin gap on the registered mean-type
statistic: gamma = 0.639 against delta = 0.665, share 0.96, residual
r = +0.026 +/- 0.017 (inside 2 SE, so the identity holds). SCOPE,
stated wherever cited: this is the t6-0 0a statistic verbatim, defined
on Q_mean/Q_mean_p (pol's mean-type alphas are 0.238 margin, 0.902
probability); the critique's 0.64 figure is the pair-max gap, whose
own link accounting the identity does not address. pol therefore stops
being an unexplained outlier at mean type, which is the half the
margin-scale-privileging discussion rests on.

## Queue and discipline

Run slot: strictly after priority 3 completes (serial). Queue:
scripts/exp/run_c5_p5.sh, committed before launch; manifests per arm;
deviations to the deviations log; same-day scoring after registered counts
complete; the queue echoes this file's sha256.
