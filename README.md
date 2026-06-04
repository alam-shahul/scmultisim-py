# scmultisim-py

Pure-Python port of [`scMultiSim`](https://github.com/ZhangLabGT/scMultiSim) for single-cell and spatial
transcriptomics simulation.

## Current Status

Implemented:

- AnnData-centered `sim_true_counts`
- `sim_example`
- `Phyla1`, `Phyla3`, and `Phyla5` example trees
- continuous CIFs along tree branches
- discrete CIFs/populations for Phyla3 and Phyla5
- true RNA counts using kinetic parameters and beta-Poisson-style sampling
- ATAC signal/count simulation
- static GRN effects with Python-native bundled `GRN_params_100`
- discrete spatial CCI for spatial layouts
- CCI radius support for layered layouts, including `radius: gaussian:<sigma>`
- technical-noise helpers for observed counts and batch effects
- Hydra/OmegaConf configured simulations
- automatic H5AD, UMAP, and spatial plot output from `scripts/simulate.py`

Still incomplete relative to the full R package:

- RNA velocity and spliced/unspliced outputs
- dynamic GRNs
- full chromatin accessibility parity with all R assets
- complete technical-noise model parity
- all plotting and benchmark helpers
- full R numeric parity
- `start.layer` is parsed and stored for CCI configs, but the Python port
  currently simulates the final spatial state directly rather than replaying
  every layer.

## Quick Start

```python
import scmultisim as scm

adata = scm.sim_example(ncells=10)
print(adata)
```

The returned object is an `anndata.AnnData` with cells as observations and genes
as variables. Internal simulator arrays still generally follow the R package's
gene-by-cell convention, but public AnnData output follows Python single-cell
conventions.

Important AnnData fields:

- `adata.X`: true RNA counts, cells by genes
- `adata.obs["cell_type"]`: simulated population or terminal tree label
- `adata.obs["cell_type_idx"]`: numeric encoding of the cell type
- `adata.obsm["atacseq_data"]`: clean ATAC signal
- `adata.obsm["atac_counts"]`: ATAC counts
- `adata.obsm["spatial"]`: spatial coordinates when CCI is enabled
- `adata.obsp["spatial_connectivities"]`: spatial neighbor graph
- `adata.obsp["cci_connectivities"]`: weighted CCI graph
- `adata.varp["grn_effects"]`: square gene-by-gene GRN effect matrix
- `adata.varp["cci_effects"]`: square gene-by-gene CCI effect matrix
- `adata.uns["options"]`, `adata.uns["grn"]`, `adata.uns["cci"]`: metadata

## Configured Experiments

Hydra/OmegaConf experiment configs live under `config/experiment/`.

Available configs:

- `continuous_phyla3`
- `discrete_phyla3`
- `discrete_phyla5`
- `spatial_cci_discrete_phyla3`
- `spatial_cci_phyla5_layers_gaussian1`
- `spatial_cci_phyla5_layers_gaussian3`

Run the default continuous Phyla3 experiment:

```bash
uv run python scripts/simulate.py overwrite=true
```

Run the spatial CCI Phyla3 experiment:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_discrete_phyla3 output_dir=outputs output_name=spatial_cci_discrete_phyla3 overwrite=true
```

Run the Phyla5 layered CCI examples adapted from the upstream spatial CCI
vignette:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_layers_gaussian1 output_dir=outputs output_name=spatial_cci_phyla5_layers_gaussian1 overwrite=true
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_layers_gaussian3 output_dir=outputs output_name=spatial_cci_phyla5_layers_gaussian3 overwrite=true
```

The simulation script writes:

- `<output_name>.h5ad`
- `<output_name>_umap.png`
- `<output_name>_spatial.png` when spatial coordinates are present

Override simulation options from the command line:

```bash
uv run python scripts/simulate.py experiment=discrete_phyla3 experiment.options.num_cells=90 'experiment.options.discrete_pop_size=[30,30,30]' overwrite=true
```

## Spatial CCI Notes

Spatial CCI currently requires `discrete_cif: true`.

Supported CCI options include:

- `params`
- `max.neighbors`
- `layout`: `enhanced` or `layers`
- `cell.type.interaction`: `random` or all-on behavior
- `cell.type.lr.pairs`
- `step.size`
- `grid.size`
- `radius`
- `start.layer`

Radius behavior:

- `radius: 1` uses the four grid-adjacent neighbors.
- numeric `radius > 1` samples up to `max.neighbors` cells within Euclidean
  radius.
- `radius: gaussian:<sigma>` samples up to `max.neighbors` cells using Gaussian
  distance weights.
- long-distance radius is currently supported for `layout: layers`.

## Development

From the repository root:

```bash
uv run --group dev pytest -q
uv build
```

`nox` sessions are available, but not required for every local change:

```bash
uvx nox -s flake8
uvx nox -s unittests
```
