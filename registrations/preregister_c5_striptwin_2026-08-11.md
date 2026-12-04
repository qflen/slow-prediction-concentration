# Pre-registration: priority 4, defingerprinted strip twin (conditional)

Date 2026-08-11. Status: registered before any cell runs; the GO GATE
below decides whether any cell runs at all. Author: the authors,
executing priority 4 of the schedule (standing top post-submission
hardening candidate, promoted into this conditional slot).
Target: the critique's question 3 ("why is shipped-default the
classification-bearing configuration for TabPFN when Mitra's stack
artifact was removed -- and what does a defingerprinted strip show?")
and the C3-vs-shipped-default asymmetry item; the draft's admitted "no
defingerprinted strip twin exists" disclosure.

## GO GATE (decided now; recorded in an addendum at decision time)

The twin runs ONLY if priorities 1-3 have completed AND scored with
their registered counts met, AND the projected twin wall-clock (~2 h
cpu) still leaves the same-day integration plus the reopened critique feasible before the day closes; the record notes the go or
no-go with its reasoning in the addendum. NO-GO leaves this file as
the registered plan for the post-submission slot (the status-note
recommendation stands).

## GO-GATE DECISION, recorded 2026-08-11 21:33: NO-GO

The gate's first condition is met: priorities 1-3 completed and scored
with their registered counts met (5+2+1, 2+3, 4+1). The second is NOT:
the twin needs ~2 h of CPU plus its own integration step, and with the reopened critique, the prose revision, and the mechanics re-stage still ahead. Running
it would displace the critique, which is the one thing the schedule forbids
trading away ("runs only if priorities 1-3 land with schedule to
spare"), and the critique is what makes the four integrated arms
defensible. Two further facts sharpen the call: the P3 result raised
the twin's value again (mean-type columns are the sup-robust half and
Mitra-magic's collapse confirms the pattern the twin would test at
scale), and this schedule was consumed by a 3.5 h
machine fault outside the schedule, not by the arms.

DECISION: NO-GO, exactly as decided for the same arm on the same
reasoning. This registration stands as the ready-to-run plan for the
post-submission slot: registered claim shapes, priors, outcome
mappings, and a committed scorer (dstrip_score.py, 665b119), so the
arm can run without re-deciding anything. It remains the top
post-submission hardening candidate.

## GO-GATE RE-DECISION, recorded 2026-08-15 15:30: GO

A new day (2026-08-15, the same schedule)
re-evaluates the gate. Both registered conditions HOLD: (1) priorities
1-3 are complete and scored with their registered counts met (5+2+1,
2+3, 4+1, scored 2026-08-11; nothing about their outcomes has changed
since); (2) the projected ~2 h CPU twin leaves same-day integration
plus the reopened critique trivially feasible: the machine carries load ~4 on 10 cores (the 08-11 NO-GO cited
an 11-hour-old schedule whose slack a 3.5 h machine fault had
consumed; neither obtains today), and the content deadline is
Sep 12, four weeks out. The schedule's priority-4 clause ("runs only if
priorities 1-3 land with schedule to spare") is therefore satisfied in
the direction that runs the arm. Shipped-strip artifact mtimes price
the twin at ~60-80 min serial CPU (probes are not rerun), inside the
registered ~2 h.

Pre-registration integrity: NO twin cell has ever run; the priors
D1-D4, the claim shapes, the outcome mapping, and the committed scorer
(dstrip_score.py, 665b119) are untouched since 2026-08-11, and no
measurement bearing on D1-D4 has occurred since. The registration
binds as filed. Scheme-reuse note, recorded before any cell: all
twelve shipped rows decided scheme B under the registered probe rule
(recomputed today from the stored probe artifacts), so every twin cell
runs --position-clean, which the runner independently requires under
--t9-arm; the queue re-asserts scheme B per dataset from the shipped
probe artifact and fails that dataset loudly on anything else. Queue:
scripts/exp/run_dstrip.sh, committed before launch, echoing this
file's sha256; artifacts scripts/exp/dstrip_<ds>_inf.json; manifests
per dataset; no scoring before all 288 rows; same-day scoring after.

## Protocol

The twelve strip datasets of preregister_strip_2026-08-05.md, SAME
protocol row: influence_decay_tabpfn.py, ns {64, 128, 256, 512},
k = 32, 6 seeds, n_query 50, cpu, v2.5 default checkpoint; the ONE
change is the supported configuration flag FINGERPRINT_FEATURE=False
via --t9-arm A (the committed _t9_arms.py plumbing; the T9/v3defp arm-A
lineage). SCHEME REUSE, registered: each dataset keeps the scheme its
shipped strip row used (recorded in the strip artifacts/logs); the
order-probe decision is a property of the preprocessing-order channel,
orthogonal to the fingerprint flag, and re-probing would only add
noise to the pairing. Windows identical; fits identical (per-seed OLS,
SE over 6 seeds, 3-SE classification).

Registered counts: 12 datasets x 24 rows. Artifacts
scripts/exp/dstrip_<ds>_inf.json; manifests per dataset; scorer
scripts/exp/dstrip_score.py committed before any cell.

## Registered aggregate claim shapes (fixed now, before any cell)

Same shape as the shipped strip, twin-scoped: "of 12 real datasets
under FINGERPRINT_FEATURE=False: y point-below on alpha(Q_pair_max)
(margin, SAMPLED-MAX marks as always), z at 3-SE below, w classifying
above; mean-type columns alpha(Q_mean)/alpha(Q_mean_p) are the
supremum-robust half and carry the cross-configuration comparison."
Per-dataset paired movements (defp - shipped, same seeds) are printed
per column; nothing is dropped; no crossing is absorbed silently.

## Predictions (honest priors, decided now; 4 units)

- D1: at least 6 of 12 point-below on alpha(Q_pair_max) margin (the
  shipped strip has 9; defingerprinting RAISED every measured max-type
  exponent where tested: v2.5-magic pair-max 0.30->0.73, v3-magic
  0.35->0.74, and the T9-ladder higgs arm-0 -> arm-A movements in the
  same direction). Prior 65 percent.
- D2: the 3-SE-below count does not exceed the shipped strip's 4.
  Prior 70 percent.
- D3: zero datasets classify ABOVE at 3 SE on alpha(Q_mean) margin.
  Prior 55 percent (mean-type levels drop under defingerprinting and
  six shipped rows sit at or above 1/2 point-estimate on at least one
  column; a 3-SE mean-type above would be the single most informative
  row and is reported by name).
- D4: the median over the 12 paired per-dataset movements of
  alpha(Q_pair_max) (defp - shipped) is POSITIVE. Prior 70 percent.

## Outcome mapping, binding wording (decided now)

Whatever lands: the hazards section's fingerprint passage extends its
evidence base from the two-dataset ladder + v3 replication to the
twelve-dataset strip with the twin table in Appendix L (or beside it);
the "we have not run a defingerprinted strip" disclosure is RETIRED;
the critique's q3 sentence is answered with measured counts; the strip
summary in main text gains one clause with the twin aggregate,
scoped "supported-configuration twin" (the shipped-default row remains
the primary strip, per the registered shipped-default scope of the
original). D3 MISS (a mean-type above-crossing): named wherever the
strip summary appears and added to the spectrum discussion (the
registered treatment of the original P-strip-3). D4 either way: the
direction sentence reports the measured median movement with its
sign. No cross-model claims; TabPFN-only, as the original.

## Deviation policy

Standard: same-day deviations to the deviations log; no scoring before all
288 rows; manifests per dataset; queue echoes this file's sha256.

---

## RESULTS, scored 2026-08-15 16:29 (registered scorer dstrip_score.py,
## 665b119, run only after all 288 rows; queue run_dstrip.sh, 18dce26;
## artifacts dstrip_<ds>_inf.json + 12 manifested run dirs
## runs/2026-08-15T*_dstrip-*-inf; zero queue failures; total wall
## 3389 s ~ 56 min CPU, inside the ~2 h estimate)

Scheme reuse held: all twelve datasets re-decided scheme B from their
stored shipped probes (the queue asserted per dataset). Arm-A gates:
repeat determinism exactly 0.0 on all twelve; effect-vs-unmodified
nonzero on all twelve (range 0.070 eye_movements to 1.91 pol).
Independent spot recompute (phoneme, numerai, pol, electricity;
pair-max and mean) matches the scorer to the third decimal.

THE FINDING: the twin REVERSES the strip's majority pattern. Under
FINGERPRINT_FEATURE=False, margin scale, production window: 1 of 12
point-below on alpha(Q_pair_max) (pol, 0.421 +/- 0.107), ZERO at 3-SE
below, SEVEN classifying above at 3 SE (electricity 0.694, jm1 0.731,
phoneme 0.747, credit/GMSC 0.904, covertype-b 0.809, eye_movements
0.756, numerai 1.109); every one of the twelve paired per-dataset
movements (defp - shipped, same seeds) is POSITIVE, range +0.055 (pol)
to +0.579 (numerai), median +0.332. On the supremum-robust mean-type
half: alpha(Q_mean) has NINE of twelve above at 3 SE (all but churn,
pol, miniboone), 1 point-below (pol), movements all positive, median
+0.483. Probability scale: alpha(Q_pair_max_p) is above at 3 SE on ALL
TWELVE datasets; alpha(Q_mean_p) on eleven (churn +2.9 SE). The
shipped-default scope qualifier the draft carries everywhere is now
measured at strip scale: the below-boundary majority pattern of the
shipped strip is a property of the fingerprint channel's presence, and
the supported defingerprinted configuration sits at or above 1/2
nearly everywhere, consistent with (and generalizing) the two-dataset
ladder movements and the v3 replication.

Ledger: D1 (>= 6/12 point-below): MISS (1). D2 (3-SE-below <= 4): HIT
(0). D3 (zero 3-SE mean-type above): MISS (9; the registered
single-most-informative branch, at nine rows rather than one). D4
(median pair-max movement positive): HIT (+0.332). 2 HIT + 2 MISS;
both misses are the informative branches and both are named in the
draft per the outcome mapping.

Outcome-mapping execution (registered above, executed 2026-08-15): the
hazards fingerprint passage extends its evidence base to the
twelve-dataset strip; the twin table enters Appendix L beside
tab:strip with per-dataset paired movements per column, sampled-max
marks on the max-type columns; the "no defingerprinted strip twin"
disclosure is retired at both its sites; the critique's q3's second half is
answered with the measured counts; the main-text strip summary gains
the supported-configuration-twin clause; the D3 miss (mean-type
above-crossings) is named wherever the strip summary appears and the
spectrum discussion gains the finding; the D4 direction sentence
reports the median movement with its sign; the shipped-default rows
remain the primary strip; TabPFN-only, no cross-model claims.
