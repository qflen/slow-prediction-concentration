# Pre-registration: priority 2, witness path (Mitra weight-space interpolation, higgs)

Date 2026-08-11. Status: registered before any cell runs. Author: the authors, executing priority 2 of the schedule.
Target: the deepest standing critique question (the critique's q2): "does any weight setting exist that both passes the label-flip
check and attains the guaranteed rate in-window?" The paper's current
witnesses split: trained checkpoints read context and do not attain;
the two attaining randomized copies are context-blind. This arm
measures constructed weight settings BETWEEN the sharpest pair.

NOT A TRAINING ARM, stated per the schedule: the construction is pure
per-tensor convex mixing of two existing checkpoints (no gradients, no
data, no optimization); it is in-bounds under the standing no-training
rule, which this registration states explicitly.

INTERFACE DISCIPLINE, binding: this arm is a pure measurement on
shipped/constructed checkpoints under the paper's own instruments. It
shares NO statement with the theory checkout's dossier (whose gate
reads "NOTHING enters the ICLR draft from this work"); no D3 or
companion language, no coupling/decomposition claims. The registered
claim shape below is a response-vs-attainment CURVE over constructed
weight settings, never a decomposition of anything into parts.

## The pair (the sharp case), fixed now

- Trained endpoint (a = 0): the shipped Mitra classifier (HF
  autogluon/mitra-classifier model.safetensors), higgs. Spread
  -0.056, support CI [-0.115, +0.016] (ask-4 artifact, R = 24):
  context-reading (label-flip response 1.184 at n = 512, acc 0.69;
  runs/2026-08-03T1212_control-validity-mitra) and clearly
  non-attaining.
- Shuffled endpoint (a = 1): scripts/exp/mitra_shuffled_trunk
  .safetensors (the paper's Mitra control: within-tensor permutation
  of all 384 layers.* tensors = the entire Tab2D trunk). Spread
  -0.546, query CI [-0.55, -0.54] (k10-mitra-shuf, R = 24):
  ATTAINING and context-blind (label-flip response 0.0557 at n = 512,
  21.3x below trained; acc 0.49).
- Dataset: higgs only (the attaining endpoint exists on higgs; magic
  has no shuffled spread arm). Device: cpu, deterministic Mitra
  harness as always.

## Construction (committed extension of make_shuffled_checkpoints.py)

theta(a) = (1 - a) * trained + a * shuffled, PER TENSOR, over the 384
layers.* floating tensors; every out-of-scope tensor is
bitwise-identical between the endpoints (enforced in-script; the build
HALTS if not) and passes through unchanged. Endpoint-reconstruction
gates enforced on every build (a = 0 and a = 1 reproduce the inputs
under torch.equal). Grid: a in {0.25, 0.5, 0.75}, files
scripts/exp/mitra_interp_a{250,500,750}.safetensors. The checkpoints
are NOT committed (deterministic products of committed code + the two
named sources; sha256s recorded in the run log and manifests).

## Protocol per point (both instruments, registered cell counts)

1. Label-flip diagnostic (control_validity.py, committed --mitra-
   state-dict extension): higgs, ns {64, 256, 512}, n_query 200.
   Output per point: R(a, n) = median |margin change| under flipping
   every support label, accuracy, median |margin|; the trained twin
   is recomputed in the same run (reproduction check below). 6 rows
   per point (3 ns x 2 arms).
2. Spread arm (K10 protocol verbatim, the instrument of every spread
   row in the paper): variance_vs_n.py --state-dict <point>, higgs,
   ns {64, 128, 256, 512, 1024}, R = 24, order-reps 8, n_query 50,
   --store-probs. 5 cells per point.

Registered counts before scoring: 3 points x (6 + 5) cells; plus at
most ONE refinement point (below) with the same counts.

## Registered definitions (fixed now)

- READS CONTEXT at a: R(a, 512) >= 0.5 * R(trained, 512), i.e. the
  label-flip response at n = 512 is within 2x of the trained
  response measured in the same run (the schedule's "within 2x").
- ATTAINS at a: OLS slope of log sd_mean on log n over the point's
  unconfounded (V >= 3F) cells <= -0.5 (the paper's attainment bar on
  the spread instrument, point estimate; the support-resampled CI
  (spread_support_ci.py, B = 10_000, rng(0)) is computed and printed
  beside every slope; a CI straddling -0.5 is reported in the G8
  "not resolved by support resampling" wording).
- TRAINED-TWIN REPRODUCTION CHECK (halt -> diagnosis, not a unit):
  each label-flip run's trained rows must reproduce
  runs/2026-08-03T1212's trained rows (R and acc) exactly at <= 1e-6
  relative (same seeds, same deterministic cpu harness).
- REFINEMENT RULE (at most one extra point, decided by rule, not
  taste): on the measured grid a in {0, 0.25, 0.5, 0.75, 1} (endpoint
  values from the production artifacts named above), find every
  adjacent pair whose ATTAINS status differs; refine at the
  arithmetic midpoint of the LOWEST-a such pair (the context-reading
  side is the informative side). If no adjacent pair differs (cannot
  happen unless a middle point fails to score: the endpoints differ),
  no refinement runs.

## Predictions (honest priors, decided now; 5 units)

- W1: NO measured point (the three interpolates plus any refinement
  point) both READS CONTEXT and ATTAINS. Prior 70 percent. (The
  paper's reading predicts this; a miss is the headline-adjacent
  branch, mapped below.)
- W2: R(a, 512) is monotone non-increasing along a over {0, 0.25,
  0.5, 0.75, 1}. Prior 65 percent (weight mixing between a trained
  net and a permuted net may destroy function non-monotonically).
- W3: every interpolated point's spread arm has >= 3 unconfounded
  cells (V >= 3F; Mitra floors have measured ~0 throughout the
  project, but a broken mixture could sit at the float floor). Prior
  85 percent.
- W4: the smallest measured a whose point ATTAINS is > 0.5 (attain-
  ment appears only deep in the path toward the shuffled endpoint;
  a = 1 attains, so the minimum exists). Prior 60 percent.
- W5: every ATTAINING measured point on the grid (including a = 1,
  acc 0.49 on record) has higgs accuracy < 0.6 at n = 512. Prior 60
  percent (attainment co-occurring with genuinely working
  discrimination would itself be notable, and is exactly what W1
  polices at the flip diagnostic).

## Outcome mapping, binding wording (decided now)

- W1 HIT (no point does both): sec:exp-spread's witness passage gains
  its strongest registered sentence, SCOPED TO THE PATH: "along a
  measured weight-space segment between the trained checkpoint and
  its shuffled copy (three constructed mixtures, pure tensor
  interpolation, no training), attainment appears only at points
  whose label-flip response has collapsed below half the trained
  response; over the measured range and the measured path, reading
  context and attaining the guaranteed rate do not co-occur." The critiques witness question is answered with a measured curve; the
  wording NEVER claims exhaustiveness over weight space ("the path
  measured", verbatim scope).
- W1 MISS (some point reads context AND attains): HEADLINE-ADJACENT.
  The witness language is REVISED everywhere it appears: 4.1's "both
  rate-attaining copies are context-blind" gains "a constructed
  interpolate at a = X reads context (flip response within 2x of
  trained) and attains (slope Y, support CI [..])"; the abstract's
  controls sentence gains the same qualifier; the limitations
  passage's witness sentence is rewritten to report the constructed
  witness; "reading context forfeits the rate over the measured
  range" is WITHDRAWN as stated and re-scoped to the trained
  checkpoints only. The miss is named in the ledger and the curve is
  reported in full.
- W2/W4 either way: the response-vs-attainment curve (R(a, 512),
  slope(a), acc(a, 512) for all measured a) is reported as a short
  table or in-prose series in the appendix, runref-tagged; wording
  "measurements of constructed weight settings on the segment
  between checkpoints", never "decomposition", never a mechanism
  claim.
- W3 MISS on any point: that point's slope is INCONCLUSIVE per the
  standing V >= 3F rule, stated; the curve is reported with the gap.
- W5 either way: the accuracy column accompanies the curve; if an
  attaining point has acc >= 0.6, that is stated plainly (it
  sharpens the critique's "trivial averager" concern in the paper's
  favor only if false; we report it regardless).

## RESULTS, scored 2026-08-11 same-day (registered counts met: 3
## points + the rule-fired refinement at a = 0.125, each 6 flip rows +
## 5 spread cells; trained-twin reproduction checks passed exactly in
## every flip run; scorer wit1_score.py)

The measured curve (slope = sd_mean OLS over unconfounded cells,
signed; R512 = label-flip response at n = 512, trained twin 1.184;
acc = higgs accuracy at n = 512):

| a | slope | support CI | R512 | reads | attains | acc |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (trained) | -0.056 | [-0.115, +0.016] | 1.184 | yes | no | 0.69 |
| 0.125 | -0.424 | [-0.467, -0.384] | 1.102 | yes | no | 0.72 |
| 0.25 | -0.546 | [-0.606, -0.490] | 0.844 | yes | YES | 0.54 |
| 0.5 | -0.546 | [-0.701, -0.422] | 1.110 | yes | YES | 0.51 |
| 0.75 | -0.542 | [-0.693, -0.429] | 0.303 | no | YES | 0.49 |
| 1 (shuffled) | -0.546 | (query [-0.55, -0.54]) | 0.056 | no | YES | 0.49 |

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| W1 | no point reads AND attains | a = 0.25 and a = 0.5 do both | MISS (headline-adjacent branch fires) |
| W2 | R(a,512) monotone non-increasing | 1.102 -> 0.844 -> 1.110 | MISS |
| W3 | every point >= 3 unconfounded cells | 5/5 all points | HIT |
| W4 | smallest attaining a > 0.5 | 0.25 | MISS |
| W5 | every attaining point acc512 < 0.6 | max 0.54 | HIT |

Ledger: 2 HIT + 3 MISS. The three misses are the informative branch.

READING, bound by the registered mapping and the registered
definitions: (1) The witness question (the critique's q2) now
has a measured YES under the registered flip bar: constructed
mixtures at a = 0.25 and 0.5 read context (label-flip within 2x of
trained) AND attain at the point estimate (both support CIs reach
-1/2; a = 0.25's upper bound 0.490 sits 0.01 from the bar). (2) The
accuracy column is the honest counterweight (W5 HIT): every attaining
point classifies near chance (<= 0.54 vs trained 0.69), and the one
point at trained-level accuracy (a = 0.125, acc 0.72) does NOT attain
(-0.424, CI excluding -1/2). On this path the label-flip bar and task
discrimination DISSOCIATE: attainment coexists with flip response,
never with trained-level accuracy. (3) The witness language is
REVISED per the mapping (the copies' context-blindness stands; the
universal reading is withdrawn and re-scoped); wording remains
"constructed weight settings on the segment", never a decomposition,
no mechanism claim. (4) Notable descriptive: every mix a >= 0.25
lands on the shuffled endpoint's slope (-0.54 to -0.55) while spread
LEVELS remain intermediate; reported as measurement only.

## Cost estimate

Per point: label-flip ~3-5 min (12 fits, n <= 512, n_query 200) +
spread ~16-20 min (32 calls/cell x 5 cells at Mitra cpu rates) ~= 20-25
min; 3 points + <= 1 refinement ~= 1.2-1.7 h CPU total, serial after
priority 1.

## Deviation policy

Standard: deviations to the deviations log same day, disclosed at scoring;
no scoring before the registered counts complete; manifests per arm;
the queue script echoes this file's sha256 at launch.
