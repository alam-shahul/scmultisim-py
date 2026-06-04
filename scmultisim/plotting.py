"""Basic nonspatial plotting and summary helpers."""

from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


def plot_tsne(
    data: np.ndarray,
    labels: np.ndarray | pd.Series | list[object] | None = None,
    perplexity: float = 30,
    rand_seed: int = 0,
    ax: plt.Axes | None = None,
    **scatter_kwargs: object,
) -> plt.Axes:
    """Plot a t-SNE embedding for a cells-by-features matrix."""
    arr = np.asarray(data)
    if arr.shape[0] <= 1:
        raise ValueError("At least two cells are required for t-SNE.")
    perpl = min(perplexity, max(1, arr.shape[0] - 1))
    emb = TSNE(
        n_components=2,
        perplexity=perpl,
        random_state=rand_seed,
        init="random",
        learning_rate="auto",
    ).fit_transform(arr)
    ax = ax or plt.subplots()[1]
    if labels is None:
        ax.scatter(emb[:, 0], emb[:, 1], s=12, **scatter_kwargs)
    else:
        codes = pd.Categorical(labels).codes
        ax.scatter(emb[:, 0], emb[:, 1], c=codes, s=12, **scatter_kwargs)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    return ax


def gene_corr_regulator(adata: ad.AnnData, regulator: int | str) -> pd.DataFrame:
    """Return target-gene correlations for a regulator in the stored GRN."""
    grn = adata.uns.get("grn")
    grn_effects = adata.varp.get("grn_effects")
    if not grn or grn_effects is None:
        raise ValueError("No GRN metadata is available.")

    regulator_idx = _resolve_gene_index(adata, grn, regulator)
    targets = np.flatnonzero(np.asarray(grn_effects)[:, regulator_idx] != 0)
    if len(targets) < 2:
        return pd.DataFrame()
    expr = np.asarray(adata.X)[:, targets]
    corr = np.corrcoef(expr.T)
    target_names = adata.var_names[targets]
    return pd.DataFrame(corr, index=target_names, columns=target_names)


def _resolve_gene_index(
    adata: ad.AnnData,
    grn: dict[str, object],
    gene: int | str,
) -> int:
    if isinstance(gene, str):
        if gene not in grn["name_map"]:
            raise KeyError(f"Unknown GRN gene: {gene}")
        return int(grn["name_map"][gene])
    if gene < 0 or gene >= adata.n_vars:
        raise IndexError(f"Gene index out of bounds: {gene}")
    return int(gene)


def plot_gene_module_cor_heatmap(
    adata: ad.AnnData,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot a simple gene-gene correlation heatmap."""
    corr = np.corrcoef(np.asarray(adata.X).T)
    ax = ax or plt.subplots()[1]
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.figure.colorbar(image, ax=ax)
    ax.set_xlabel("Gene")
    ax.set_ylabel("Gene")
    return ax
