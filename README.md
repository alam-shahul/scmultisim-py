# scmultisim

Pure-Python MVP port of `scMultiSim` for single-cell multi-omics simulation.

This repository currently keeps the original R implementation under
`scMultiSim/` as a behavioral reference. The Python package lives at
`scmultisim/` and can be installed from the repository root.

## MVP Scope

The current Python MVP implements a nonspatial, nonvelocity simulation slice:

- AnnData-centered `sim_true_counts`
- `sim_example`
- `Phyla1`, `Phyla3`, and `Phyla5` example trees
- RNA and ATAC count simulation
- GRN effects with a Python-native bundled `GRN_params_100` dataset
- technical noise and batch-effect helpers

Spatial CCI, RNA velocity, dynamic GRNs, Shiny, and full R numeric parity are
deferred and raise explicit `NotImplementedError` where exposed.

## Quick Start

```python
import scmultisim as scm

adata = scm.sim_example(ncells=10)
print(adata)
```

## Configured Experiments

Hydra/OmegaConf experiment configs live under `config/`. Run the default
continuous Phyla3 experiment from the repository root:

```bash
uv run python scripts/simulate.py overwrite=true
```

Run the spatial CCI discrete experiment:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_discrete_phyla3 overwrite=true
```

Override simulation options from the command line:

```bash
uv run python scripts/simulate.py experiment=discrete_phyla3 experiment.options.num_cells=90 experiment.options.discrete_pop_size='[30,30,30]' overwrite=true
```

## Development

From the repository root:

```bash
uv run --group dev pytest -q
uvx nox -s flake8
uvx nox -s unittests
uv build
```
