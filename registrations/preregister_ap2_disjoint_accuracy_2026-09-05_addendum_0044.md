# AP2 addendum 1 (pre-cell for the checkpoint arms): the rules of the 2026-09-06 decision record applied to the disjoint-accuracy registration

Written 2026-09-06 (filing stamp at the end, from `date`) after reading the 2026-09-06 decision record
(mtime 2026-09-05, predating the registration's 00:07:19 filing) and before any
checkpoint cell of AP2 (the instances are still building their environments). The four laptop refit arms
(ap-acc-dh-logreg, -logreg-c1e6, -knnsqrt, -xgb) ran at 00:23 and their values are on disk, so no new
unit is registered on them: their gains from 1024 to the window's top print as descriptives. The
registration file is unchanged; this addendum adds units on the arms that have not run.

## 1. Units added (the 2026-09-06 decision record section 2, AP2)

- A9: every checkpoint's mean accuracy at the top of its window (32,768 for v2.5, v3, TabICLv2 and
  TabFM; 8192 for Mitra) exceeds its 1024-row value by more than two binomial standard errors of a
  2000-query accuracy near 0.7 (2 x sqrt(0.7 x 0.3 / 2000) = 0.0205). Prior 0.75 (the accuracy-side
  measurement of Appendix D shows every model improving with n to 1024; the question is whether the
  gain past 1024 clears the query noise).
- A10: the paired gap v2.5 minus default-penalty logistic regression at 16,384 lies inside
  [0.03, 0.12]. Prior 0.70 (the r1-accuracy-all record has v2.5 0.701 against logistic regression
  0.666 at 1024 on 200 queries, a gap of 0.035; logistic regression's accuracy on these draws is
  0.639 at 16,384 (the laptop arm, on disk), so the band asks whether v2.5 sits between 0.67 and
  0.76 there).
- A11a, A11b, A11c: the same band [0.02, 0.12] for v3, TabICLv2 and TabFM at 16,384, priors 0.65 each.
- A12: the paired gap Mitra minus logistic regression at 8192 lies inside [0.02, 0.10], prior 0.60
  (the harness read 0.709 at 4096 on 2000 queries in the pricing run against logistic regression's
  0.633 there).

## 2. Statements (the 2026-09-06 decision record section 2, AP2)

- The 2000 queries are the first 2000 rows of the higgs test split; the spread instrument's 50 fixed
  queries are the first 50 of them, so the query sets differ, and the table caption says so.
- Log loss and the Brier score print beside accuracy in every cell.
- Printing: the table goes to Appendix D, not Section 4.1 (the page budget), with intervals, p marks
  on the platform cells and the query count in the caption; Section 4.1 cites it in one clause where
  the 0.074-against-0.019 sentence lives. Every cell on one machine; the paired gap pairs by draw,
  stated in the notes as the registration says.

## 3. Caps in seconds, equal to the queues' timeouts

GPU cells 3600 s; Mitra cells 7200 s and the conditional 16,384 cell 14400 s (launched only if the
8192 cell took under 3600 s); the laptop refit arms 10800 s per arm (already complete).

## 4. Scorer entries committed with this addendum

ap_acc_score.py: A9 to A12; run_ap2.sh echoes this file's hash and the registration-plus-addendum
hash before the first cell.

## Filing stamp

Filed 2026-09-06T00:44:22 local time (appended by `date` at filing; the file's stat carries the same second).
