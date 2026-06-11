from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
from hydra import compose, initialize_config_dir

import scmultisim as scm
import scripts.simulate as simulate
from scripts.simulate import build_options, build_replicates, run_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def compose_config(*overrides: str):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="config", overrides=list(overrides))


def stub_plot_outputs(monkeypatch) -> None:
    def fake_plot_outputs(
        adata,
        path: Path,
        include_spatial: bool = True,
        joint_spatial: bool = False,
    ) -> dict[str, Path]:
        paths = {"umap": path.with_name(f"{path.stem}_umap.png")}
        paths["umap"].write_text("umap\n")
        if include_spatial and "spatial" in adata.obsm:
            paths["spatial"] = path.with_name(f"{path.stem}_spatial.png")
            paths["spatial"].write_text("spatial\n")
        return paths

    monkeypatch.setattr(simulate, "plot_outputs", fake_plot_outputs)


def test_all_experiment_configs_compose() -> None:
    for experiment in [
        "continuous_phyla3",
        "discrete_phyla3",
        "discrete_phyla5",
        "spatial_cci_discrete_phyla3",
        "spatial_cci_phyla5_multisample",
        "spatial_cci_phyla5_multisample_differential",
        "spatial_cci_phyla5_multisample_explicit_pairs",
        "spatial_cci_phyla5_multisample_explicit_pairs_spatial_mixing",
        "spatial_cci_phyla5_multisample_shared_seed",
        "spatial_cci_phyla5_layers_gaussian1",
        "spatial_cci_phyla5_layers_gaussian3",
    ]:
        cfg = compose_config(f"experiment={experiment}")
        assert cfg.experiment.name == experiment


def test_build_options_injects_tree_and_grn() -> None:
    cfg = compose_config("experiment=discrete_phyla3")
    options = build_options(cfg)

    assert len(options["tree"].tips) == 3
    assert "GRN" in options
    assert options["discrete_cif"] is True


def test_top_level_progress_override_composes() -> None:
    cfg = compose_config("experiment=spatial_cci_phyla5_layers_gaussian1", "progress=true")

    assert cfg.progress is True


def test_build_options_for_phyla5_gaussian_cci_config() -> None:
    cfg = compose_config("experiment=spatial_cci_phyla5_layers_gaussian1")
    options = build_options(cfg)

    assert len(options["tree"].tips) == 5
    assert "GRN" not in options
    assert options["num_genes"] == 200
    assert options["cci"]["radius"] == "gaussian:1"
    assert options["cci"]["layout"] == "layers"


def test_build_replicates_for_multisample_config() -> None:
    cfg = compose_config("experiment=spatial_cci_phyla5_multisample")
    base_options, replicates = build_replicates(cfg)

    assert cfg.experiment.share_cell_types is False
    assert len(base_options["tree"].tips) == 5
    assert base_options["num_genes"] == 200
    assert len(replicates) == 2
    assert [replicate["name"] for replicate in replicates] == ["gaussian1", "gaussian3"]
    assert replicates[0]["options"]["cci"]["radius"] == "gaussian:1"
    assert replicates[1]["options"]["cci"]["radius"] == "gaussian:3"


def test_explicit_pairs_multisample_config_targets_selected_cell_types() -> None:
    cfg = compose_config("experiment=spatial_cci_phyla5_multisample_explicit_pairs")
    base_options, replicates = build_replicates(cfg)

    assert cfg.experiment.share_cell_types is True
    assert base_options["num_genes"] == 200
    assert [replicate["name"] for replicate in replicates] == ["cci_pair_45", "cci_pair_89"]
    assert [replicate["options"]["rand_seed"] for replicate in replicates] == [1, 2]
    first = replicates[0]["options"]["cci"]["cell.type.interaction"]
    second = replicates[1]["options"]["cci"]["cell.type.interaction"]
    assert first["type_map"] == ["4", "5", "7", "8", "9"]
    assert first["active_pairs"] == [
        {"receiver": "4", "sender": "5", "lr_pairs": [0, 1]},
        {"receiver": "5", "sender": "4", "lr_pairs": [0, 1]},
    ]
    assert second["active_pairs"] == [
        {"receiver": "8", "sender": "9", "lr_pairs": [2, 3]},
        {"receiver": "9", "sender": "8", "lr_pairs": [2, 3]},
    ]


def test_spatial_mixing_explicit_pairs_config_enables_mixing() -> None:
    cfg = compose_config("experiment=spatial_cci_phyla5_multisample_explicit_pairs_spatial_mixing")
    base_options, replicates = build_replicates(cfg)

    assert cfg.experiment.name == "spatial_cci_phyla5_multisample_explicit_pairs_spatial_mixing"
    assert cfg.experiment.share_cell_types is True
    assert base_options["num_genes"] == 200
    assert [replicate["name"] for replicate in replicates] == ["cci_pair_45", "cci_pair_89"]
    assert replicates[0]["options"]["cci"]["spatial_pair_mixing"] == {
        "enabled": True,
        "swaps": 1000,
    }
    assert replicates[1]["options"]["cci"]["spatial_pair_mixing"] == {
        "enabled": True,
        "swaps": 1000,
    }


def test_simulate_script_writes_h5ad(tmp_path: Path, monkeypatch, capsys) -> None:
    stub_plot_outputs(monkeypatch)
    cfg = compose_config(
        "experiment=discrete_phyla3",
        f"output_dir={tmp_path}",
        "output_name=tiny",
        "overwrite=true",
        "experiment.options.num_cells=30",
        "experiment.options.discrete_pop_size=[10,10,10]",
        "experiment.options.num_cifs=8",
    )
    run_config(cfg)
    captured = capsys.readouterr()

    assert (tmp_path / "tiny.h5ad").exists()
    assert (tmp_path / "tiny_umap.png").exists()
    assert "shape: 30 cells x 110 genes" in captured.out
    assert "saved umap:" in captured.out


def test_simulate_script_writes_multisample_directory(tmp_path: Path, monkeypatch, capsys) -> None:
    stub_plot_outputs(monkeypatch)
    cfg = compose_config(
        "experiment=spatial_cci_phyla5_multisample",
        f"output_dir={tmp_path}",
        "output_name=tiny_multisample",
        "overwrite=true",
        "experiment.options.num_cells=30",
        "experiment.options.num_cifs=8",
        "experiment.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.0.options.num_cells=30",
        "++experiment.replicates.0.options.num_cifs=8",
        "++experiment.replicates.0.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.0.options.cci.start_layer=30",
        "++experiment.replicates.1.options.num_cells=30",
        "++experiment.replicates.1.options.num_cifs=8",
        "++experiment.replicates.1.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.1.options.cci.start_layer=30",
    )
    run_config(cfg)
    captured = capsys.readouterr()
    output_dir = tmp_path / "tiny_multisample"
    manifest = json.loads((output_dir / "replicates.json").read_text())
    adata = ad.read_h5ad(output_dir / "gaussian1.h5ad")

    assert [replicate["name"] for replicate in manifest["replicates"]] == ["gaussian1", "gaussian3"]
    assert manifest["joint"]["umap"] == "joint_umap.png"
    assert manifest["joint"]["spatial"] == "joint_spatial.png"
    assert adata.n_obs == 30
    assert adata.obs["sample"].unique().tolist() == ["gaussian1"]
    assert (output_dir / "gaussian1_umap.png").exists()
    assert (output_dir / "gaussian1_spatial.png").exists()
    assert not (output_dir / "gaussian1_cci.png").exists()
    assert (output_dir / "gaussian3.h5ad").exists()
    assert (output_dir / "joint_umap.png").exists()
    assert not (output_dir / "joint_batch_umap.png").exists()
    assert (output_dir / "joint_spatial.png").exists()
    assert not (output_dir / "joint_cci.png").exists()
    assert "saved manifest:" in captured.out


def test_simulate_script_can_share_cell_types(tmp_path: Path, monkeypatch) -> None:
    stub_plot_outputs(monkeypatch)
    cfg = compose_config(
        "experiment=spatial_cci_phyla5_multisample",
        f"output_dir={tmp_path}",
        "output_name=tiny_shared_cell_types",
        "overwrite=true",
        "experiment.share_cell_types=true",
        "experiment.options.num_cells=30",
        "experiment.options.num_cifs=8",
        "experiment.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.0.options.num_cells=30",
        "++experiment.replicates.0.options.num_cifs=8",
        "++experiment.replicates.0.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.0.options.cci.start_layer=30",
        "++experiment.replicates.1.options.num_cells=30",
        "++experiment.replicates.1.options.num_cifs=8",
        "++experiment.replicates.1.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.1.options.cci.start_layer=30",
    )
    run_config(cfg)
    adata_a = ad.read_h5ad(tmp_path / "tiny_shared_cell_types" / "gaussian1.h5ad")
    adata_b = ad.read_h5ad(tmp_path / "tiny_shared_cell_types" / "gaussian3.h5ad")

    assert adata_a.uns["sample"]["share_cell_types"] is True
    assert adata_b.uns["sample"]["shared_cell_type_source"] == "gaussian1"
    np.testing.assert_array_equal(adata_a.uns["giv"]["s"], adata_b.uns["giv"]["s"])
    np.testing.assert_array_equal(adata_a.uns["riv"], adata_b.uns["riv"])


def test_explicit_pairs_config_writes_selected_cell_type_truth(tmp_path: Path, monkeypatch) -> None:
    stub_plot_outputs(monkeypatch)
    cfg = compose_config(
        "experiment=spatial_cci_phyla5_multisample_explicit_pairs",
        f"output_dir={tmp_path}",
        "output_name=tiny_explicit_pairs",
        "overwrite=true",
        "experiment.options.num_cells=30",
        "experiment.options.num_cifs=8",
        "experiment.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.0.options.num_cells=30",
        "++experiment.replicates.0.options.num_cifs=8",
        "++experiment.replicates.0.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.0.options.cci.start_layer=30",
        "++experiment.replicates.1.options.num_cells=30",
        "++experiment.replicates.1.options.num_cifs=8",
        "++experiment.replicates.1.options.discrete_pop_size=[6,6,6,6,6]",
        "++experiment.replicates.1.options.cci.start_layer=30",
    )
    run_config(cfg)
    adata_a = ad.read_h5ad(tmp_path / "tiny_explicit_pairs" / "cci_pair_45.h5ad")
    adata_b = ad.read_h5ad(tmp_path / "tiny_explicit_pairs" / "cci_pair_89.h5ad")

    pairs_a = set(
        zip(
            adata_a.uns["cci"]["cell_type_param"]["receiver_type"],
            adata_a.uns["cci"]["cell_type_param"]["sender_type"],
        ),
    )
    pairs_b = set(
        zip(
            adata_b.uns["cci"]["cell_type_param"]["receiver_type"],
            adata_b.uns["cci"]["cell_type_param"]["sender_type"],
        ),
    )
    assert pairs_a == {("4", "5"), ("5", "4")}
    assert pairs_b == {("8", "9"), ("9", "8")}
    assert len(adata_a.uns["cci"]["params"]) == 6
    assert len(adata_b.uns["cci"]["params"]) == 6


def test_simulation_stores_metadata_in_anndata_slots() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": scm.grn_params_100(),
            "num_cells": 6,
            "rand_seed": 1,
        },
    )

    assert isinstance(adata.uns["options"], dict)
    assert "grn" not in adata.uns["options"]
    assert "grn_effects" in adata.varp
    assert adata.varp["grn_effects"].shape == (adata.n_vars, adata.n_vars)
