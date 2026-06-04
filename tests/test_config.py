from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir

import scmultisim as scm
from scripts.simulate import build_options

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def compose_config(*overrides: str):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="config", overrides=list(overrides))


def test_all_experiment_configs_compose() -> None:
    for experiment in [
        "continuous_phyla3",
        "discrete_phyla3",
        "discrete_phyla5",
        "spatial_cci_discrete_phyla3",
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


def test_build_options_for_phyla5_gaussian_cci_config() -> None:
    cfg = compose_config("experiment=spatial_cci_phyla5_layers_gaussian1")
    options = build_options(cfg)

    assert len(options["tree"].tips) == 5
    assert "GRN" not in options
    assert options["num_genes"] == 200
    assert options["cci"]["radius"] == "gaussian:1"
    assert options["cci"]["layout"] == "layers"


def test_simulate_script_writes_h5ad(tmp_path: Path) -> None:
    cmd = [
        sys.executable,
        "scripts/simulate.py",
        "experiment=discrete_phyla3",
        f"output_dir={tmp_path}",
        "output_name=tiny",
        "overwrite=true",
        "experiment.options.num_cells=30",
        "experiment.options.discrete_pop_size=[10,10,10]",
        "experiment.options.num_cifs=8",
    ]
    result = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
    )

    assert (tmp_path / "tiny.h5ad").exists()
    assert (tmp_path / "tiny_umap.png").exists()
    assert "shape: 30 cells x 110 genes" in result.stdout
    assert "saved umap:" in result.stdout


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
