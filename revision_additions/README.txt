Revision additions (analyses and experiments added during the discussion period)

specification/  Written specification of experiments R1-R4 with their decision criteria, and
                one addendum, both fixed before the experiments were run.
code/           Runners and scoring for R1-R4 and the covertype experiment (covertype_disjoint.py,
                analyze_covertype.py), runners and scoring for R1-R4 (fit_adaptive.py, r3_noise.py, r4_remove.py,
                models.py, analyze.py, make_tables.py, fig_*.py, run_*.sh) and, in posthoc/,
                the analyses of predictions stored at submission time.
outputs/scored  Scored results (JSON) behind the new tables and figures. Per-octave drift and
                local slopes (Figure 3, Section 4.2, Appendix A.2) are in fig_drift_points.json,
                produced by code/fig_p1p2.py. A few numbers quoted only in the text, such as the
                covertype median absolute log-odds, are computed from the raw predictions, which
                the runners regenerate (see below).
outputs/logs    Run and analysis logs.

Paths in the scripts are written as placeholders:
  <CODE_ROOT>   the code tree (tabular_influence_audit/ after unpack_evidence.py)
  <RUNS>        the stored run directories (runref_bundle/runs/)
  <CQ_EVIDENCE> tabular_influence_audit/followup/common_query/gpu/evidence
  <QUERY_IDENTITIES_CSV>  query identities of the stored all-deletion matrices
Raw per-support predictions of the new fits (about 12 MB) are omitted for the size limit;
the runners regenerate them (classical fits are exact; TabPFN and TabICLv2 need their weights).
The all-deletion matrices used by R4 and the influential-row analysis are, except for the 48
TabICLv2 matrices included in this supplement, not in this archive, as stated in the paper.
