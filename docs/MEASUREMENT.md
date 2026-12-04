# Running measurements

The portable `reproduce.py` interface reads completed results. The commands below run new measurements and may download data or checkpoints. They are not required to inspect the reported results.

## Environments and data

Use a separate Python environment for each model family. `environments/` contains the ARM64 macOS package freezes. `environments_platform/` contains the Linux CUDA freezes. Their filenames retain the original dates and identifiers to match the records. They describe the producing environments, rather than promising that every platform specific dependency can be installed unchanged on another operating system. `pyproject.toml` describes the shared package. Its dependency ranges do not replace these recorded versions. Install the local helpers with `python -m pip install --no-deps --no-build-isolation .` after installing the appropriate recorded dependencies and `hatchling`.

The historical CUDA configuration uses an NVIDIA A100 80 GB, fp32, TF32 disabled, and deterministic algorithms unless the relevant configuration says otherwise. ARM64 macOS measurements use CPU or MPS as recorded per model. The separate common query study used four H100 GPUs, with each cell measured on one device. Its recorded environment and configuration are under `followup/common_query/gpu/`. The two historical Linux environment groups P1 and P2 differ in numerical checks despite matching driver versions. The paper reports those differences. Bitwise equality across machines is not assumed.

`ticp/data/` and `scripts/exp/_loaders.py` define the OpenML dataset IDs and processing. The full HIGGS loader constructs the 3,440,379-row pool used for the disjoint experiments. It has different requirements from the small initial HIGGS pool. Consult its module documentation before downloading the full dataset. Stored configurations and support indices specify the rows used in the reported experiments.

## Checkpoints

Obtain checkpoints from their original distributors. No model weights, authentication tokens, or cached credentials are bundled. TabPFN v2.5 and v3 require vendor account licence acceptance. Their reported measurements retain default preprocessing but normally use one estimator in fp32. Vendor ensemble comparisons are separately labelled.

The recorded model cards name tabpfn-2.5-license-v1.1, tabpfn-3-license-v1.0, BSD-3-Clause for TabICLv2, Apache-2.0 for Mitra, and tabfm-non-commercial-v1.0 for TabFM. The TabPFN v1 checkpoint licence remains unresolved: its repository tag contains an empty licence file, its README names Apache-2.0, and installed package metadata names MIT. The release does not infer a weights licence from either software statement.

Mitra's influence and primary spread measurements use the deterministic configuration with fine-tuning disabled. Its fine-tuning accuracy comparison is a separate arm. TabPFN v1's 1,024-row package limit and Mitra's 8,192-row support limit must be respected unless a reported experiment explicitly uses the documented v1 override.

## Commands and outputs

Run from the code archive root, with the relevant environment activated. The commands below expose the supported arguments without running a measurement:

```sh
PYTHONPATH=. python scripts/exp/variance_vs_n.py --help
PYTHONPATH=. python scripts/exp/k10b_tabpfn.py --help
PYTHONPATH=. python scripts/exp/influence_decay.py --help
PYTHONPATH=. python scripts/exp/influence_decay_tabpfn.py --help
PYTHONPATH=. python scripts/exp/influence_decay_mitra.py --help
PYTHONPATH=. python scripts/exp/influence_decay_tabfm.py --help
```

Each run's `config.json` and its queue invocation together specify the original command. Select the matching dataset, checkpoint, context grid, seed list, precision, query count, deletion count, and output scale. Order sensitive TabPFN uses position-clean base comparisons. This does not remove order sensitivity from deleted pair statistics.

The historical queue scripts contain machine specific interpreter and storage paths, resume logic, and output removal commands. Inspect and adapt them before use. Prefer invoking a single runner with a new `--out` path. The exact original producing command is evidence. It is not an installation recipe for another system.

The archive includes exact tree spread, classical all-deletion influence and the completed common query CUDA experiment as separately documented additions. The offline reproduction runs stored result analyses and small synthetic tool tests. It performs no checkpoint inference. Large context inference and all-deletion grids can require substantial accelerator time. The recorded logs provide timings where available. A small scalar mean example is provided by `python reproduce.py smoke` for checking the statistics without downloading a model.
