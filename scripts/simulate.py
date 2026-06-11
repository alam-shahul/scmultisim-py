"""Run a configured scmultisim experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import hydra
import matplotlib
import numpy as np
from matplotlib.collections import LineCollection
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


def build_replicates(cfg: DictConfig) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert a Hydra config into ``sim_replicates`` options."""
    exp = cfg.experiment
    base_options = build_options(cfg)
    replicates = []
    for raw_replicate in exp.get("replicates", []):
        replicate = OmegaConf.to_container(raw_replicate, resolve=True)
        if not isinstance(replicate, dict):
            raise TypeError("Each experiment.replicates entry must resolve to a mapping.")
        options = dict(replicate.get("options", {}))

        tree_name = replicate.get("tree")
        if tree_name is not None:
            tree_name = str(tree_name).lower()
            if tree_name not in TREE_BUILDERS:
                raise ValueError(f"Unknown replicate tree: {tree_name}")
            options["tree"] = TREE_BUILDERS[tree_name]()

        if "use_grn_params_100" in replicate:
            if bool(replicate["use_grn_params_100"]):
                options["GRN"] = scm.grn_params_100()
            else:
                options["GRN"] = None

        replicates.append(
            {
                "name": replicate["name"],
                "condition": replicate.get("condition", replicate["name"]),
                "options": options,
            },
        )
    return base_options, replicates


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


def output_dir(cfg: DictConfig) -> Path:
    """Return the configured output directory for per-replicate files."""
    name = cfg.get("output_name") or cfg.experiment.name
    path = Path(str(cfg.output_dir)) / str(name)
    if path.exists() and any(path.iterdir()) and not bool(cfg.get("overwrite", False)):
        raise FileExistsError(
            f"Output directory already exists and is not empty: {path}. Set overwrite=true to replace files.",
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_outputs(
    adata,
    path: Path,
    include_spatial: bool = True,
    joint_spatial: bool = False,
) -> dict[str, Path]:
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

    if adata.obs.get("sample") is not None and adata.obs["sample"].nunique() > 1:
        fig = sc.pl.umap(
            plot_adata,
            color=["cell_type", "sample"] if "cell_type" in plot_adata.obs else ["sample"],
            show=False,
            return_fig=True,
        )
        fig.savefig(paths["umap"], dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(6, 5))
        sc.pl.umap(plot_adata, color=color, ax=ax, show=False)
        fig.savefig(paths["umap"], dpi=200, bbox_inches="tight")
        plt.close(fig)

    if include_spatial and "spatial" in adata.obsm:
        paths["spatial"] = path.with_name(f"{path.stem}_spatial.png")
        if joint_spatial and "sample" in adata.obs and adata.obs["sample"].nunique() > 1:
            sq.pl.spatial_scatter(
                adata,
                color=["cell_type", "sample"] if "cell_type" in adata.obs else ["sample"],
                shape=None,
                img=False,
                size=4.0,
            )
            plt.gcf().savefig(paths["spatial"], dpi=200, bbox_inches="tight")
            plt.close(plt.gcf())
        else:
            fig, ax = plt.subplots(figsize=(6, 5))
            if "cci_connectivities" in adata.obsp:
                _plot_cci_graph(adata, ax)
            else:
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


def _plot_cci_graph(adata, ax) -> None:
    """Plot CCI graph edges under cell-type-colored spatial points."""
    coords = np.asarray(adata.obsm["spatial"])
    graph = adata.obsp["cci_connectivities"].tocoo()
    keep = graph.data > 0
    rows = graph.row[keep]
    cols = graph.col[keep]
    weights = graph.data[keep]
    if len(weights) > 5000:
        strongest = np.argpartition(weights, -5000)[-5000:]
        rows = rows[strongest]
        cols = cols[strongest]
        weights = weights[strongest]

    if len(weights):
        segments = np.stack([coords[rows], coords[cols]], axis=1)
        scaled = weights / weights.max()
        lines = LineCollection(
            segments,
            colors="black",
            linewidths=0.25 + 1.25 * scaled,
            alpha=0.16,
            zorder=1,
        )
        ax.add_collection(lines)

    if "cell_type" in adata.obs:
        sq.pl.spatial_scatter(
            adata,
            color="cell_type",
            shape=None,
            img=False,
            ax=ax,
            size=4.0,
            legend_loc="right margin",
            title="Ground-truth CCI",
        )
    else:
        ax.scatter(coords[:, 0], coords[:, 1], c="#4c566a", s=14, edgecolors="none", zorder=2)
        ax.set_title("Ground-truth CCI")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("spatial x")
    ax.set_ylabel("spatial y")


def write_replicate_outputs(datasets, cfg: DictConfig) -> Path:
    """Write one H5AD and plot set per replicate."""
    path = output_dir(cfg)
    manifest = {"replicates": []}
    for adata in datasets:
        sample = str(adata.uns["sample"]["name"])
        sample_path = path / f"{sample}.h5ad"
        if sample_path.exists() and not bool(cfg.get("overwrite", False)):
            raise FileExistsError(
                f"Output already exists: {sample_path}. Set overwrite=true to replace it.",
            )
        plot_paths = plot_outputs(adata, sample_path)
        adata.write_h5ad(sample_path)
        manifest["replicates"].append(
            {
                "name": sample,
                "condition": str(adata.uns["sample"]["condition"]),
                "h5ad": sample_path.name,
                "umap": plot_paths["umap"].name,
                "spatial": plot_paths["spatial"].name if "spatial" in plot_paths else None,
            },
        )
        print(f"saved {sample}: {sample_path}")
        for plot_type, plot_path in plot_paths.items():
            print(f"saved {sample} {plot_type}: {plot_path}")
    joint = _merge_for_joint_plots(datasets)
    joint_path = path / "joint.h5ad"
    joint_plot_paths = plot_outputs(joint, joint_path, include_spatial=True, joint_spatial=True)
    manifest["joint"] = {
        "umap": joint_plot_paths["umap"].name,
        "spatial": joint_plot_paths["spatial"].name if "spatial" in joint_plot_paths else None,
    }
    for plot_type, plot_path in joint_plot_paths.items():
        print(f"saved joint {plot_type}: {plot_path}")
    manifest_path = path / "replicates.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"saved manifest: {manifest_path}")
    return path


def _merge_for_joint_plots(datasets):
    names = [str(dataset.uns["sample"]["name"]) for dataset in datasets]
    return ad.concat(
        datasets,
        label="sample",
        keys=names,
        index_unique=None,
        merge="same",
        uns_merge=None,
        pairwise=True,
    )


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint."""
    run_config(cfg)


def run_config(cfg: DictConfig) -> None:
    """Run a composed simulation config."""
    progress = bool(cfg.get("progress", False))
    if cfg.experiment.get("replicates") is not None:
        base_options, replicates = build_replicates(cfg)
        merge_replicates = bool(cfg.experiment.get("merge_replicates", cfg.get("merge_replicates", True)))
        share_cell_types = bool(cfg.experiment.get("share_cell_types", cfg.get("share_cell_types", False)))
        result = scm.sim_replicates(
            base_options,
            replicates,
            merge=merge_replicates,
            share_cell_types=share_cell_types,
            progress=progress,
        )
        if not merge_replicates:
            write_replicate_outputs(result, cfg)
            return
        adata = result
    else:
        options = build_options(cfg)
        if progress:
            options["progress"] = True
        adata = scm.sim_true_counts(options)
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
    if "sample" in adata.obs:
        print("sample counts:")
        print(adata.obs["sample"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
