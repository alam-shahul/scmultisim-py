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
- multi-replicate biological simulations with per-sample overrides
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
- `adata.layers["cci_signal"]`: CCI contribution to each cell/gene before count sampling
- `adata.varp["grn_effects"]`: square gene-by-gene GRN effect matrix
- `adata.varp["cci_effects"]`: square gene-by-gene CCI effect matrix
- `adata.uns["options"]`, `adata.uns["grn"]`, `adata.uns["cci"]`: metadata

## Multi-Replicate Simulation

Use `sim_replicates` when evaluating methods that consume multiple biological
samples or fields of view. This is separate from technical batch-effect
simulation: each replicate can have its own CCI, spatial layout, tree,
population sizes, and seed.

```python
datasets = scm.sim_replicates(
    base_options={
        "GRN": None,
        "num_genes": 200,
        "num_cells": 500,
        "num_cifs": 50,
        "tree": scm.Phyla5(),
        "discrete_cif": True,
        "discrete_pop_size": [110, 80, 140, 40, 130],
    },
    replicates=[
        {
            "name": "sample_a",
            "condition": "compact_cci",
            "options": {
                "rand_seed": 1,
                "cci": {"params": [...], "layout": "layers", "radius": "gaussian:1"},
            },
        },
        {
            "name": "sample_b",
            "condition": "broad_cci",
            "options": {
                "rand_seed": 2,
                "cci": {"params": [...], "layout": "layers", "radius": "gaussian:3"},
            },
        },
    ],
)
```

By default this returns `list[AnnData]`, which is convenient for Popari. Use
`merge=True` to return one concatenated AnnData with `obs["sample"]`,
`obs["condition"]`, block-diagonal pairwise graphs, and per-sample truth under
`uns["replicates"]`.

Set `share_cell_types=True` when replicates should have aligned discrete
cell-type programs but different sampled cells, spatial layouts, and CCI
interactions:

```python
datasets = scm.sim_replicates(
    base_options=base_options,
    replicates=replicates,
    share_cell_types=True,
)
```

For Hydra multisample configs, use:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_multisample experiment.share_cell_types=true overwrite=true
```

This currently supports `discrete_cif=True` only. The first replicate is used as
the reference cell-type program source; later replicates reuse its CIF/GIV/RIV
and region-to-gene programs while keeping their own seeds, population sizes,
spatial layouts, CCI tensors, and count sampling.

## Configured Experiments

Hydra/OmegaConf experiment configs live under `config/experiment/`.

Available configs:

- `continuous_phyla3`
- `discrete_phyla3`
- `discrete_phyla5`
- `spatial_cci_discrete_phyla3`
- `spatial_cci_phyla5_multisample`
- `spatial_cci_phyla5_multisample_differential`
- `spatial_cci_phyla5_multisample_explicit_pairs`
- `spatial_cci_phyla5_multisample_explicit_pairs_spatial_mixing`
- `spatial_cci_phyla5_multisample_shared_seed`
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

Run the two-sample Phyla5 CCI benchmark:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_multisample output_dir=outputs output_name=spatial_cci_phyla5_multisample overwrite=true
```

Run the short-term shared-program sanity check, where both samples use the same
seed, tree, population sizes, and CCI pairs, and only the Gaussian CCI radius
changes:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_multisample_shared_seed output_dir=outputs output_name=spatial_cci_phyla5_multisample_shared_seed overwrite=true
```

Run a two-slide differential CCI benchmark with shared cell-type expression
programs but different cell proportions, spatial neighborhoods, and randomized
R-style cell-type CCI programs:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_multisample_differential output_dir=outputs output_name=spatial_cci_phyla5_multisample_differential overwrite=true
```

Run a two-slide benchmark with explicit cell-type CCI pairs. The first replicate
enables `4<->5`; the second enables `8<->9`:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_multisample_explicit_pairs output_dir=outputs output_name=spatial_cci_phyla5_multisample_explicit_pairs overwrite=true
```

Run the same explicit-pairs benchmark with spatial pair mixing, so the active
cell-type pairs become spatial neighbors more often while expression programs
remain distinct:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_multisample_explicit_pairs_spatial_mixing output_dir=outputs output_name=spatial_cci_phyla5_multisample_explicit_pairs_spatial_mixing overwrite=true
```

For multisample configs, the script writes a directory by default:

- `<output_name>/replicates.json`
- `<output_name>/<sample>.h5ad`
- `<output_name>/<sample>_umap.png`
- `<output_name>/<sample>_spatial.png` when spatial coordinates are present.
  For CCI simulations, this plot colors cells by cell type and overlays
  ground-truth CCI edges.
- `<output_name>/joint_umap.png` with side-by-side `cell_type` and `sample`
  panels
- `<output_name>/joint_spatial.png` with side-by-side `cell_type` and `sample`
  spatial plots when spatial coordinates are present

This is the preferred output for Popari because it can consume a list of
replicate AnnData objects and replicate names.

To write one merged multisample H5AD instead:

```bash
uv run python scripts/simulate.py experiment=spatial_cci_phyla5_multisample experiment.merge_replicates=true output_dir=outputs output_name=spatial_cci_phyla5_multisample_merged overwrite=true
```

For single-sample configs, the simulation script writes:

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
- `cell.type.interaction`: `random`, all-on behavior, an explicit
  receiver-type x sender-type x LR tensor, or compact `active_pairs`
- `cell.type.lr.pairs`
- `del.lr.pair`
- `step.size`
- `grid.size`
- `radius`
- `start.layer`

Use `scm.cci_cell_type_params()` to generate a discrete cell-type LR tensor that
can be passed to `cell.type.interaction`. Active cell-type/LR ground truth is
stored in `adata.uns["cci"]["cell_type_interaction"]` and summarized in
`adata.uns["cci"]["cell_type_param"]`.

For configs, the compact explicit-pair form is easier to read than a full
tensor:

```yaml
cell.type.interaction:
  type_map: ["4", "5", "7", "8", "9"]
  active_pairs:
    - receiver: "4"
      sender: "5"
      lr_pairs: [0, 1]
    - receiver: "5"
      sender: "4"
      lr_pairs: [0, 1]
```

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
