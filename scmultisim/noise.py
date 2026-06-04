"""Technical-noise helpers for the MVP."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd


def true2observed_counts(
    true_counts: np.ndarray,
    meta_cell: pd.DataFrame | None = None,
    protocol: str = "UMI",
    randseed: int = 0,
    alpha_mean: float = 0.1,
    alpha_sd: float = 0.002,
    depth_mean: float = 1e5,
    depth_sd: float = 3e3,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Simulate observed RNA counts from true gene-by-cell counts."""
    rng = np.random.default_rng(randseed)
    counts = np.asarray(true_counts)
    if counts.ndim != 2:
        raise ValueError(
            "true_counts must be a two-dimensional gene-by-cell matrix.",
        )
    n_cells = counts.shape[1]
    capture = np.clip(rng.normal(alpha_mean, alpha_sd, size=n_cells), 0, 1)
    depth = np.maximum(rng.normal(depth_mean, depth_sd, size=n_cells), 1)
    expected = counts * capture[None, :]
    col_sums = np.maximum(expected.sum(axis=0), 1)
    expected = expected * (depth / col_sums)[None, :]
    observed = rng.poisson(np.clip(expected, 0, None)).astype(np.int64)
    meta = pd.DataFrame(index=range(n_cells)) if meta_cell is None else meta_cell.copy()
    meta["capture_rate"] = capture
    meta["sequencing_depth"] = depth
    meta["protocol"] = protocol
    return observed, meta


def true2observed_atac(
    atacseq_data: np.ndarray,
    randseed: int = 0,
    observation_prob: float = 0.3,
    sd_frac: float = 0.1,
) -> np.ndarray:
    """Simulate observed ATAC counts from true region-by-cell signal."""
    rng = np.random.default_rng(randseed)
    data = np.asarray(atacseq_data)
    observed = rng.binomial(
        np.maximum(np.rint(data).astype(int), 0),
        observation_prob,
    )
    noise = rng.normal(0, np.abs(data) * sd_frac)
    return np.clip(np.rint(observed + noise), 0, None).astype(np.int64)


def add_expr_noise(
    adata: ad.AnnData,
    randseed: int = 0,
    **kwargs: object,
) -> ad.AnnData:
    """Add observed RNA/ATAC layers to an AnnData result in place."""
    obs_counts, meta = true2observed_counts(
        adata.X.T,
        adata.obs,
        randseed=randseed,
        **kwargs,
    )
    adata.layers["counts_obs"] = obs_counts.T
    for col in meta.columns:
        adata.obs[col] = meta[col].to_numpy()
    if "atacseq_data" in adata.obsm:
        adata.obsm["atac_counts_obs"] = true2observed_atac(
            adata.obsm["atacseq_data"].T,
            randseed=randseed,
        ).T
    return adata


def divide_batches(
    adata: ad.AnnData,
    nbatch: int = 2,
    effect: float = 3.0,
    randseed: int = 0,
) -> ad.AnnData:
    """Add a batch-effect layer to an AnnData object in place."""
    if nbatch <= 0:
        raise ValueError("nbatch must be positive.")
    rng = np.random.default_rng(randseed)
    source = adata.layers["counts_obs"] if "counts_obs" in adata.layers else adata.X
    batches = rng.integers(0, nbatch, size=adata.n_obs)
    multipliers = rng.lognormal(
        mean=0.0,
        sigma=effect / 10.0,
        size=(nbatch, adata.n_vars),
    )
    adjusted = np.asarray(source).copy().astype(float)
    for batch in range(nbatch):
        adjusted[batches == batch, :] *= multipliers[batch, :]
    adata.layers["counts_with_batches"] = np.rint(adjusted).astype(np.int64)
    adata.obs["batch"] = pd.Categorical([f"batch_{i + 1}" for i in batches])
    return adata


True2ObservedCounts = true2observed_counts
True2ObservedATAC = true2observed_atac
