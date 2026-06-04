"""Run a configured scmultisim experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import hydra
import matplotlib
from omegaconf import DictConfig, OmegaConf

import scmultisim as scm

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402
import scanpy as sc  # noqa: E402
import squidpy as sq  # noqa: E402

TREE_BUILDERS = {
    "phyla1": scm.Phyla1,
    "phyla3": scm.Phyla3,
    "phyla5": scm.Phyla5,
}


def build_options(cfg: DictConfig) -> dict[str, Any]:
    """Convert a Hydra config into ``sim_true_counts`` options."""
    exp = cfg.experiment
    options = OmegaConf.to_container(exp.get("options", {}), resolve=True)
    if not isinstance(options, dict):
        raise TypeError("experiment.options must resolve to a mapping.")

    tree_name = str(exp.get("tree", "phyla5")).lower()
    if tree_name not in TREE_BUILDERS:
        raise ValueError(f"Unknown experiment tree: {tree_name}")
    options["tree"] = TREE_BUILDERS[tree_name]()

    if bool(exp.get("use_grn_params_100", False)):
        options["GRN"] = scm.grn_params_100()
    return options


def output_path(cfg: DictConfig) -> Path:
    """Return the configured output H5AD path."""
    name = cfg.get("output_name") or cfg.experiment.name
    path = Path(str(cfg.output_dir)) / f"{name}.h5ad"
    if path.exists() and not bool(cfg.get("overwrite", False)):
        raise FileExistsError(
            f"Output already exists: {path}. Set overwrite=true to replace it.",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_outputs(adata, path: Path) -> dict[str, Path]:
    """Write UMAP and spatial plots next to the H5AD output."""
    paths = {"umap": path.with_name(f"{path.stem}_umap.png")}
    color = "cell_type" if "cell_type" in adata.obs else None

    plot_adata = adata.copy()
    sc.pp.normalize_total(plot_adata, target_sum=1e4)
    sc.pp.log1p(plot_adata)
    n_comps = min(50, plot_adata.n_obs - 1, plot_adata.n_vars - 1)
    if n_comps >= 2:
        sc.pp.pca(plot_adata, n_comps=n_comps)
        sc.pp.neighbors(
            plot_adata,
            n_neighbors=min(15, plot_adata.n_obs - 1),
            n_pcs=n_comps,
        )
    else:
        sc.pp.neighbors(plot_adata, n_neighbors=min(15, plot_adata.n_obs - 1))
    sc.tl.umap(plot_adata)
    adata.obsm["X_umap"] = plot_adata.obsm["X_umap"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sc.pl.umap(plot_adata, color=color, ax=ax, show=False)
    fig.savefig(paths["umap"], dpi=200, bbox_inches="tight")
    plt.close(fig)

    if "spatial" in adata.obsm:
        paths["spatial"] = path.with_name(f"{path.stem}_spatial.png")
        fig, ax = plt.subplots(figsize=(6, 5))
        sq.pl.spatial_scatter(
            adata,
            color=color,
            shape=None,
            img=False,
            ax=ax,
        )
        fig.savefig(paths["spatial"], dpi=200, bbox_inches="tight")
        plt.close(fig)

    return paths


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint."""
    adata = scm.sim_true_counts(build_options(cfg))
    path = output_path(cfg)
    plot_paths = plot_outputs(adata, path)
    adata.write_h5ad(path)
    print(f"saved: {path}")
    for plot_type, plot_path in plot_paths.items():
        print(f"saved {plot_type}: {plot_path}")
    print(f"shape: {adata.n_obs} cells x {adata.n_vars} genes")
    if "cell_type" in adata.obs:
        print("cell_type counts:")
        print(adata.obs["cell_type"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
