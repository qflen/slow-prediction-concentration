# AP4 addendum 1: two cells closed by a model limit, and the rules of the 2026-09-06 decision record read against L3 and L4

Written 2026-09-06 (filing stamp at the end, from `date`). L3 (Mitra magic at the exact supremum,
n = 512) started on the laptop and is running; L4 has not started; L1 and L2 cannot
run. Nothing here changes a unit of a cell that has started: L3's units stand as registered (L3b at
0.05); what this addendum adds is a disclosure, the L1/L2 cause, and the pre-worded branches
the 2026-09-06 decision record asks for.

## 1. L1 and L2: not runnable under the harness (found before this addendum)

The laptop's L1 cell raised at its first fit: "deterministic mode requires n_support <=
max_samples_support". Mitra's shipped inference stack sets max_samples_support = 8192 (the installed
autogluon 1.5.0, sklearn_interface.py, tool output), and the vendor path samples 8192 rows of a
larger support per predict, so a 16,384-row context is not a measurement Mitra can make; the
deterministic harness, which forbids that subsampling, cannot run the cell. L1a to L1c and L2a to
L2c are UNEVALUABLE with that cause (rh_ledger.py carries them so). Consequence for the paper, a
true-making edit (our decision): Table 1's caption says the Mitra and Mitra-copy grids
end at 8192 "by their registered cost gates"; the limit is also the model's, and the caption should
say so ("Mitra's inference stack caps the support at 8192 rows"). instance 1's CPU queue, which held L2,
holds AP5 instead.

## 2. L3: the disclosure the 2026-09-06 decision record names

the 2026-09-06 decision record section 2 (AP4) sets the k-invariance band at 0.04; the registration set 0.05 before
that file was read, and L3's cell had started when it was. L3b is scored at 0.05 as registered, and
the scorer's printed delta is read against 0.04 in the results record as well, both stated. When L3 lands, the
matched window of Table 2's and Table 11's Mitra magic row becomes 64 to 512 with the k = 32 column
recomputed on it, and the captions' "for Mitra, 64--256" clause applies to higgs only (the
registration's mapping, restated).

## 3. L4: the pre-worded branch

Section 4.3's sentence (Appendix G, main.tex: "its deletion cell is unrun, so the exponent table's
control reads trunk-scoped") changes on L4's landing to print the full-scope copy's alpha(Q_mean) and
alpha(Q_pair) with their SEs on both datasets: on L4a HIT, "the full-scope copy's deletion exponent
reads <alpha> (<SE>) on higgs and <alpha> (<SE>) on magic, above 1/2 at <t> SE on both, so the
exponent table's control reading does not depend on the shuffle scope"; on a MISS, the same numbers
with "below 1/2 on <dataset>" or "unclassified" as measured. Table 18's two "not run" cells fill,
marked p. Drafted in the paper's voice in the results record when the numbers exist.

## 4. Caps in seconds

L3 50400 s (14 h, the queue's timeout); L4 3600 s per arm.

## Filing stamp

Filed 2026-09-06T00:44:22 local time (appended by `date` at filing; the file's stat carries the same second).
