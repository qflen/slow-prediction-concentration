# Data sources and attribution

Public-source verification date: 2026-09-21. This notice is intended to accompany the input feature/label arrays, support/query subsets, and split indices in the anonymous scientific supplement. It names the original data creators, not the submission authors. The archive's manifest should identify which files contain inputs versus model generated predictions and record their hashes and actual transformations.

## HIGGS: OpenML 23512, version 2

- Source identity: OpenML dataset **23512**, `higgs`, version **2**. The public API records **98,050 instances**, 29 attributes including the target, and nine missing values. Preparation drops rows with missing selected features/target, then takes the first 50,000 remaining rows. It converts the 28 recorded features to float64, lexicographically encodes labels, and makes a stratified 80/20 split with random_state=0. Original cached parquet row ordinals are retained.
- Public metadata: https://www.openml.org/api/v1/json/data/23512
- Public size/quality record: https://www.openml.org/api/v1/json/data/qualities/23512
- Recorded source parquet: https://data.openml.org/datasets/0002/23512/dataset_23512.pq
- OpenML credits Daniel Whiteson and identifies the UCI HIGGS source. Its license field is `Public`. This is not an explicit CC0 designation.
- UCI source and current published license: https://archive.ics.uci.edu/dataset/280/higgs — **CC BY 4.0**. Dataset attribution: **Whiteson, D. (2014). HIGGS [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5V312.**
- Associated paper requested by OpenML: **Baldi, P., Sadowski, P., and Whiteson, D. (2014). Searching for exotic particles in high-energy physics with deep learning. Nature Communications 5, 4308. https://doi.org/10.1038/ncomms5308.**

The full UCI HIGGS record describes **11,000,000 instances**. The 98,050-row OpenML record, this experiment's 50,000-row working input, and any separate large context HIGGS pool must not be described as the same file or split. The public metadata does not establish row-by-row correspondence with the full UCI download. The archived manifest establishes the exact experiment inputs.

## MAGIC: OpenML 1120, version 1

- Source identity: OpenML dataset **1120**, `MagicTelescope`, version **1**, **19,020 instances**. Its extra ID column is identified as a row identifier. The underlying UCI data contain ten predictive features and the class label. Preparation excludes ID from predictors, retains it separately, drops any rows missing selected features/target, lexicographically encodes labels, and makes the same stratified 80/20 split. Features are stored as float64. Original row ordinals are retained.
- Public metadata: https://www.openml.org/api/v1/json/data/1120
- Public size/quality record: https://www.openml.org/api/v1/json/data/qualities/1120
- Recorded source parquet: https://data.openml.org/datasets/0000/1120/dataset_1120.pq
- OpenML credits R. K. Bock and the MAGIC project, and records donation by P. Savicky. Its license field is `Public`.
- UCI source and current published license: https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope — **CC BY 4.0**. Dataset attribution: **Bock, R. (2004). MAGIC Gamma Telescope [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52C8B.**
- Associated paper requested by OpenML: **Bock, R. K., et al. (2004). Methods for multidimensional event classification: a case study using images from a Cherenkov gamma-ray telescope. Nuclear Instruments and Methods in Physics Research A 516(2–3), 511–528. https://doi.org/10.1016/j.nima.2003.08.157.**

## Redistribution notice

Both current UCI source pages publish CC BY 4.0 terms. Those terms permit sharing and adaptation with appropriate credit, a license link, and an indication of changes. They prohibit implying endorsement and imposing additional restrictions on the licensed material. Retain this attribution with the redistributed input arrays and document row selection, missing value handling, dropped ID columns, label encoding, split construction, dtype conversion, and scaling actually performed. Source creators and UCI/OpenML do not endorse this study.

License: https://creativecommons.org/licenses/by/4.0/
Legal text: https://creativecommons.org/licenses/by/4.0/legalcode

No source published dataset redistribution prohibition was found for this use. Do not describe the whole supplementary archive as unrestricted merely because these input datasets use CC BY 4.0.

## TabPFN-2.5 outputs and weights

No model weights are included. The current official model card identifies **TabPFN-2.5 License v1.1**, revised 9 December 2025. It permits non-commercial research/evaluation subject to its terms. Section 2(d) also limits model generated outputs to non-commercial purposes and excludes their use to train a competitive model. These are separate from the input data license above. Prediction arrays should retain this provenance and license link rather than being labeled as CC BY input data.

Model card: https://huggingface.co/Prior-Labs/tabpfn_2_5
License: https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/LICENSE

The distributed evidence does not establish the acquisition or licence history
of a checkpoint. The experiment manifest records the checkpoint identifier and
hash. The checkpoint itself is not included.
