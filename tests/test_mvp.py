from __future__ import annotations

import numpy as np
import pytest

import scmultisim as scm


def test_example_trees_match_documented_tip_counts() -> None:
    phyla3 = scm.Phyla3()
    phyla5 = scm.Phyla5()

    assert len(phyla3.edges) == 4
    assert len(phyla3.tips) == 3
    assert len(phyla5.edges) == 8
    assert len(phyla5.tips) == 5


def test_sim_example_returns_anndata_shapes() -> None:
    adata = scm.sim_example(ncells=12)

    assert adata.n_obs == 12
    assert adata.n_vars == 110
    assert adata.X.shape == (12, 110)
    assert adata.obsm["atac_counts"].shape[0] == 12
    assert adata.uns["region_to_gene"].shape[1] == 110
    assert {"pop", "cell_type", "depth", "cif_state"}.issubset(adata.obs.columns)


def test_fixed_seed_is_reproducible() -> None:
    opts = {
        "GRN": scm.grn_params_100(),
        "num.cells": 8,
        "num.cifs": 10,
        "rand.seed": 7,
        "tree": scm.Phyla3(),
    }
    a = scm.sim_true_counts(opts)
    b = scm.sim_true_counts(opts)

    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.obsm["atac_counts"], b.obsm["atac_counts"])
    assert a.obs["pop"].tolist() == b.obs["pop"].tolist()


def test_grn_disabled_requires_and_uses_num_genes() -> None:
    adata = scm.sim_true_counts({"GRN": None, "num_genes": 25, "num_cells": 6, "rand_seed": 1})

    assert adata.shape == (6, 25)
    assert adata.uns["grn"] == {}
    assert "grn_effects" not in adata.varp


def test_r_style_and_python_style_options_match() -> None:
    grn = scm.grn_params_100()
    r_style = scm.sim_true_counts({"GRN": grn, "num.cells": 5, "num.cifs": 8, "rand.seed": 9})
    py_style = scm.sim_true_counts({"grn": grn, "num_cells": 5, "num_cifs": 8, "rand_seed": 9})

    np.testing.assert_array_equal(r_style.X, py_style.X)


@pytest.mark.parametrize(
    "options",
    [
        {"do_velocity": True},
        {"dynamic_grn": {"num_steps": 2}},
    ],
)
def test_unsupported_mvp_options_raise(options: dict[str, object]) -> None:
    with pytest.raises(NotImplementedError):
        scm.sim_true_counts(options)


def test_technical_noise_and_batches() -> None:
    adata = scm.sim_example(ncells=10)
    scm.add_expr_noise(adata, randseed=3)
    scm.divide_batches(adata, nbatch=2, randseed=3)

    assert adata.layers["counts_obs"].shape == adata.X.shape
    assert adata.layers["counts_with_batches"].shape == adata.X.shape
    assert "batch" in adata.obs


def test_gene_corr_regulator_uses_varp_grn_effects() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": [
                {"target": 1, "regulator": 3, "effect": 2.0},
                {"target": 2, "regulator": 3, "effect": 3.0},
            ],
            "num_genes": 5,
            "num_cells": 20,
            "num_cifs": 10,
            "rand_seed": 5,
        },
    )
    regulator_idx = int(adata.uns["grn"]["name_map"]["3"])
    regulator_name = adata.var_names[regulator_idx]
    expected_targets = adata.var_names[np.flatnonzero(adata.varp["grn_effects"][:, regulator_idx] != 0)]

    corr_by_name = scm.gene_corr_regulator(adata, regulator_name)
    corr_by_index = scm.gene_corr_regulator(adata, regulator_idx)

    assert list(corr_by_name.index) == list(expected_targets)
    assert corr_by_name.equals(corr_by_index)


def test_continuous_cif_uses_tree_edges_and_depth() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": scm.grn_params_100(),
            "num_cells": 40,
            "num_cifs": 12,
            "rand_seed": 11,
            "tree": scm.Phyla3(),
        },
    )

    assert set(adata.obs["pop"]) == {"1_2", "1_3", "2_4", "2_5"}
    assert set(adata.obs["cell_type"]) == {"3", "4", "5"}
    assert adata.obs["depth"].min() >= 0
    assert adata.obs["depth"].max() <= 3
    assert adata.uns["cif"]["s"].shape == (40, 12)


def test_discrete_cif_uses_tip_populations() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": scm.grn_params_100(),
            "num_cells": 30,
            "num_cifs": 12,
            "rand_seed": 13,
            "tree": scm.Phyla3(),
            "discrete_cif": True,
            "discrete_pop_size": [5, 10, 15],
        },
    )

    assert adata.shape == (30, 110)
    assert adata.obs["pop"].value_counts().sort_index().to_dict() == {
        "3": 5,
        "4": 10,
        "5": 15,
    }
    assert adata.obs["cell_type"].equals(adata.obs["pop"])
    assert "depth" not in adata.obs
    assert adata.uns["cif"]["s"].shape == (30, 12)


def test_discrete_cif_default_population_sizes() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": None,
            "num_genes": 20,
            "num_cells": 150,
            "tree": scm.Phyla3(),
            "discrete_cif": True,
            "discrete_min_pop_size": 50,
            "discrete_min_pop_index": 1,
        },
    )

    assert adata.obs["pop"].value_counts().sort_index().to_dict() == {
        "3": 50,
        "4": 50,
        "5": 50,
    }


def test_discrete_cif_supports_phyla5_five_populations() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": None,
            "num_genes": 20,
            "num_cells": 150,
            "tree": scm.Phyla5(),
            "discrete_cif": True,
            "discrete_pop_size": [10, 20, 30, 40, 50],
        },
    )

    assert adata.obs["pop"].value_counts().sort_index().to_dict() == {
        "4": 10,
        "5": 20,
        "7": 30,
        "8": 40,
        "9": 50,
    }


def test_discrete_cif_rejects_wrong_pop_size_length() -> None:
    with pytest.raises(ValueError, match="one entry per tree tip"):
        scm.sim_true_counts(
            {
                "GRN": None,
                "num_genes": 20,
                "num_cells": 30,
                "tree": scm.Phyla3(),
                "discrete_cif": True,
                "discrete_pop_size": [10, 20],
            },
        )


def test_rna_uses_positive_kinetic_parameters_and_count_outputs() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": scm.grn_params_100(),
            "num_cells": 25,
            "num_cifs": 15,
            "rand_seed": 17,
            "intrinsic_noise": 0.5,
            "bimod": 0.2,
        },
    )

    counts = np.asarray(adata.X)
    assert np.issubdtype(counts.dtype, np.integer)
    assert counts.min() >= 0
    assert counts.sum() > 0
    for values in adata.uns["kinetic_params"].values():
        assert np.all(np.isfinite(values))
        assert values.min() > 0


def test_discrete_spatial_cci_outputs_anndata_graphs() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": scm.grn_params_100(),
            "num_cells": 45,
            "num_cifs": 15,
            "tree": scm.Phyla3(),
            "discrete_cif": True,
            "discrete_pop_size": [15, 15, 15],
            "rand_seed": 19,
            "cci": {
                "params": [
                    {"target": 101, "regulator": 103, "effect": 5.2},
                    {"target": 102, "regulator": 104, "effect": 5.9},
                ],
                "max.neighbors": 4,
                "cell.type.interaction": "random",
                "layout": "enhanced",
            },
        },
    )

    assert adata.obsm["spatial"].shape == (45, 2)
    assert adata.obsp["spatial_connectivities"].shape == (45, 45)
    assert adata.obsp["cci_connectivities"].shape == (45, 45)
    assert "cci_activity" in adata.obs
    assert "cci" in adata.uns
    assert adata.obs["cci_activity"].sum() > 0


def test_spatial_cci_changes_counts() -> None:
    base = {
        "GRN": scm.grn_params_100(),
        "num_cells": 45,
        "num_cifs": 15,
        "tree": scm.Phyla3(),
        "discrete_cif": True,
        "discrete_pop_size": [15, 15, 15],
        "rand_seed": 23,
    }
    no_cci = scm.sim_true_counts(base)
    with_cci = scm.sim_true_counts(
        base
        | {
            "cci": {
                "params": [
                    {"target": 101, "regulator": 103, "effect": 10.0},
                    {"target": 102, "regulator": 104, "effect": 10.0},
                ],
                "layout": "layers",
            },
        },
    )

    assert not np.array_equal(no_cci.X, with_cci.X)


def test_spatial_cci_requires_discrete_mode() -> None:
    with pytest.raises(NotImplementedError, match="discrete_cif=True"):
        scm.sim_true_counts(
            {
                "GRN": scm.grn_params_100(),
                "num_cells": 30,
                "tree": scm.Phyla3(),
                "cci": {
                    "params": [{"target": 101, "regulator": 103, "effect": 5.2}],
                },
            },
        )


def test_spatial_cci_rejects_invalid_gene_ids() -> None:
    with pytest.raises(ValueError, match="within simulated genes"):
        scm.sim_true_counts(
            {
                "GRN": None,
                "num_genes": 20,
                "num_cells": 30,
                "tree": scm.Phyla3(),
                "discrete_cif": True,
                "discrete_pop_size": [10, 10, 10],
                "cci": {
                    "params": [{"target": 21, "regulator": 2, "effect": 5.2}],
                },
            },
        )


@pytest.mark.parametrize("layout", ["enhanced", "layers"])
def test_spatial_layouts_have_unique_coordinates(layout: str) -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": None,
            "num_genes": 20,
            "num_cells": 30,
            "tree": scm.Phyla3(),
            "discrete_cif": True,
            "discrete_pop_size": [10, 10, 10],
            "rand_seed": 29,
            "cci": {
                "params": [{"target": 1, "regulator": 2, "effect": 3.0}],
                "layout": layout,
            },
        },
    )

    coords = adata.obsm["spatial"]
    assert len({tuple(coord) for coord in coords}) == adata.n_obs


def test_spatial_unit_radius_uses_grid_adjacent_neighbors() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": None,
            "num_genes": 20,
            "num_cells": 45,
            "tree": scm.Phyla3(),
            "discrete_cif": True,
            "discrete_pop_size": [15, 15, 15],
            "rand_seed": 31,
            "cci": {
                "params": [{"target": 1, "regulator": 2, "effect": 3.0}],
                "layout": "layers",
                "radius": 1,
            },
        },
    )

    rows, cols = adata.obsp["spatial_connectivities"].nonzero()
    distances = np.linalg.norm(adata.obsm["spatial"][rows] - adata.obsm["spatial"][cols], axis=1)
    assert np.allclose(distances, 1.0)


def test_spatial_numeric_radius_allows_non_adjacent_neighbors() -> None:
    adata = scm.sim_true_counts(
        {
            "GRN": None,
            "num_genes": 20,
            "num_cells": 45,
            "tree": scm.Phyla3(),
            "discrete_cif": True,
            "discrete_pop_size": [15, 15, 15],
            "rand_seed": 33,
            "cci": {
                "params": [{"target": 1, "regulator": 2, "effect": 3.0}],
                "layout": "layers",
                "radius": 4,
                "max.neighbors": 4,
            },
        },
    )

    rows, cols = adata.obsp["spatial_connectivities"].nonzero()
    distances = np.linalg.norm(adata.obsm["spatial"][rows] - adata.obsm["spatial"][cols], axis=1)
    assert distances.max() > 1.0
    assert distances.max() <= 4.0
    assert np.diff(adata.obsp["spatial_connectivities"].indptr).max() <= 4


def test_spatial_gaussian_radius_changes_sampled_neighbors() -> None:
    base = {
        "GRN": None,
        "num_genes": 20,
        "num_cells": 45,
        "tree": scm.Phyla3(),
        "discrete_cif": True,
        "discrete_pop_size": [15, 15, 15],
        "rand_seed": 35,
        "cci": {
            "params": [{"target": 1, "regulator": 2, "effect": 3.0}],
            "layout": "layers",
            "max.neighbors": 4,
        },
    }
    sigma1 = scm.sim_true_counts(base | {"cci": base["cci"] | {"radius": "gaussian:1"}})
    sigma3 = scm.sim_true_counts(base | {"cci": base["cci"] | {"radius": "gaussian:3"}})
    sigma1_repeat = scm.sim_true_counts(base | {"cci": base["cci"] | {"radius": "gaussian:1"}})

    np.testing.assert_array_equal(
        sigma1.obsp["spatial_connectivities"].toarray(),
        sigma1_repeat.obsp["spatial_connectivities"].toarray(),
    )
    assert not np.array_equal(
        sigma1.obsp["spatial_connectivities"].toarray(),
        sigma3.obsp["spatial_connectivities"].toarray(),
    )
    assert sigma1.uns["cci"]["options"]["radius"] == "gaussian:1"


def test_spatial_cci_rejects_invalid_radius() -> None:
    with pytest.raises(ValueError, match="radius must be >= 1"):
        scm.sim_true_counts(
            {
                "GRN": None,
                "num_genes": 20,
                "num_cells": 30,
                "tree": scm.Phyla3(),
                "discrete_cif": True,
                "discrete_pop_size": [10, 10, 10],
                "cci": {
                    "params": [{"target": 1, "regulator": 2, "effect": 3.0}],
                    "layout": "layers",
                    "radius": 0.5,
                },
            },
        )


def test_spatial_cci_rejects_long_radius_for_enhanced_layout() -> None:
    with pytest.raises(NotImplementedError, match="layout='layers'"):
        scm.sim_true_counts(
            {
                "GRN": None,
                "num_genes": 20,
                "num_cells": 30,
                "tree": scm.Phyla3(),
                "discrete_cif": True,
                "discrete_pop_size": [10, 10, 10],
                "cci": {
                    "params": [{"target": 1, "regulator": 2, "effect": 3.0}],
                    "layout": "enhanced",
                    "radius": "gaussian:1",
                },
            },
        )


def test_spatial_cci_rejects_unsupported_start_layer() -> None:
    with pytest.raises(NotImplementedError, match="start.layer"):
        scm.sim_true_counts(
            {
                "GRN": None,
                "num_genes": 20,
                "num_cells": 30,
                "tree": scm.Phyla3(),
                "discrete_cif": True,
                "discrete_pop_size": [10, 10, 10],
                "cci": {
                    "params": [{"target": 1, "regulator": 2, "effect": 3.0}],
                    "layout": "layers",
                    "start.layer": 10,
                },
            },
        )
