# Supporting studies and validation

This directory separates later experiments and audits from the historical
stored result reproduction:

- common_query/ — completed matched query CUDA study, raw predictions, protocol
  history, analysis, and licenses.
- evidence_audit/ — independent inventory and arithmetic checks of historical
  evidence.
- robustness/ — post hoc query/support and context window sensitivities.
- independent_validation/ — separate direct recomputation of central
  common query and spread results.
- manuscript_assets/ — generation source and reference files for a manuscript
  figure and the evidence index.

These directories have different evidentiary status. See
[the evidence guide](../docs/EVIDENCE_GUIDE.md) before treating a post hoc
analysis, local receipt, or stored summary as prediction level evidence.
