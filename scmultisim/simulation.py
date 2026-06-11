"""Core nonspatial MVP simulation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from scmultisim.datasets import grn_params_100
from scmultisim.options import SimOptions, normalize_options
from scmultisim.spatial import parse_cci_options, simulate_spatial_cci
from scmultisim.trees import phyla3, sample_subtree, terminal_descendants, tip_covariance


@dataclass
class _GRN:
    params: pd.DataFrame
    name_map: dict[str, int]
    gene_names: list[str]
    targets: np.ndarray
    regulators: np.ndarray
    geff: np.ndarray


@dataclass
class _CellTypeProgram:
    """Shared latent program for discrete multi-replicate cell types."""

    tree_tips: tuple[str, ...]
    num_cifs: int
    diff_cif: np.ndarray
    nd_cif: np.ndarray
    cif_pop_means: dict[str, np.ndarray | None]
    giv: dict[str, np.ndarray]
    riv: np.ndarray
    region_to_gene: np.ndarray


def sim_example(ncells: int = 10, velocity: bool = False) -> ad.AnnData:
    """Simulate a small nonspatial example dataset."""
    return sim_true_counts(
        {
            "rand_seed": 0,
            "GRN": grn_params_100(),
            "num_cells": ncells,
            "num_cifs": 20,
            "cif_sigma": 0.5,
            "tree": phyla3(),
            "diff_cif_fraction": 0.8,
            "do_velocity": velocity,
        },
    )


def sim_true_counts(options: dict[str, Any] | None = None) -> ad.AnnData:
    """Simulate nonspatial true RNA and ATAC counts.

    Internal arrays follow the R package's gene-by-cell or region-by-cell
    convention. The returned AnnData follows Python convention with cells as
    observations and genes as variables.

    """
    adata, _program = _sim_true_counts(options)
    return adata


def _sim_true_counts(
    options: dict[str, Any] | None = None,
    shared_program: _CellTypeProgram | None = None,
    return_program: bool = False,
) -> tuple[ad.AnnData, _CellTypeProgram | None]:
    opts = normalize_options(options)
    if shared_program is not None and not opts.discrete_cif:
        raise NotImplementedError("share_cell_types currently requires discrete_cif=True.")
    rng = np.random.default_rng(opts.rand_seed)
    grn = _normalize_grn(opts)
    numbers = _numbers(opts, grn)
    cci_opts = None
    if opts.cci is not None:
        if not opts.discrete_cif:
            raise NotImplementedError(
                "Spatial CCI MVP currently requires discrete_cif=True.",
            )
        cci_opts = parse_cci_options(opts.cci, numbers["genes"], opts.num_cells)

    if shared_program is not None:
        tips = tuple(str(tip) for tip in opts.tree.tips)
        if tips != shared_program.tree_tips:
            raise ValueError("share_cell_types requires all replicates to use the same tree tips.")
        if opts.num_cifs != shared_program.num_cifs:
            raise ValueError("share_cell_types requires all replicates to use the same num_cifs.")
        if not np.array_equal(numbers["diff_cif"], shared_program.diff_cif):
            raise ValueError("share_cell_types requires matching diff_cif settings.")
        if numbers["genes"] != shared_program.giv["s"].shape[0]:
            raise ValueError("share_cell_types requires all replicates to share the same gene universe.")

    cell_type_cif_means = None
    if opts.discrete_cif:
        cif, cell_meta, cell_type_cif_means = _discrete_cif(
            opts,
            numbers,
            rng,
            shared_program.cif_pop_means if shared_program is not None else None,
        )
    else:
        if return_program:
            raise NotImplementedError("share_cell_types currently requires discrete_cif=True.")
        cif, cell_meta = _continuous_cif(opts, numbers, rng)
    if shared_program is None:
        region_programs = _identity_vectors(
            numbers["regions"],
            opts.num_cifs,
            opts.riv_prob,
            opts.riv_mean,
            opts.riv_sd,
            rng,
        )
        gene_programs = _gene_identity_vectors(opts, numbers, grn, rng)
        region_gene_links = _region_to_gene(opts, numbers, rng)
    else:
        region_programs = shared_program.riv.copy()
        gene_programs = {name: values.copy() for name, values in shared_program.giv.items()}
        region_gene_links = shared_program.region_to_gene.copy()
    atac_clean, atac_counts = _simulate_atac(opts, cif["s"], region_programs, rng)
    kinetic_params = _kinetic_params(
        opts,
        cif,
        gene_programs,
        grn,
        atac_clean,
        region_gene_links,
        rng,
    )
    spatial_result = None
    if cci_opts is not None:
        spatial_result = simulate_spatial_cci(
            cci_opts,
            cell_meta["cell_type"],
            kinetic_params["s"],
            rng,
            progress=opts.progress,
        )
        log_s = np.log10(np.clip(kinetic_params["s"], 1e-8, None))
        log_s = np.clip(log_s + opts.grn_effect * spatial_result.cci_signal, -4.0, 4.0)
        kinetic_params["s"] = np.power(10.0, log_s)
    counts = _simulate_rna(opts, kinetic_params, rng)

    gene_names = grn.gene_names if grn is not None else [str(i + 1) for i in range(numbers["genes"])]
    var = pd.DataFrame(index=pd.Index(gene_names, name="gene_id"))
    var["is_grn_gene"] = np.arange(numbers["genes"]) < numbers["grn_genes"]
    obs = cell_meta.copy()
    obs.index = pd.Index(
        [f"cell_{i + 1}" for i in range(opts.num_cells)],
        name="cell_id",
    )

    adata = ad.AnnData(X=counts.T, obs=obs, var=var)
    adata.obsm["atacseq_data"] = atac_clean.T
    adata.obsm["atac_counts"] = atac_counts.T
    if spatial_result is not None:
        adata.obsm["spatial"] = spatial_result.coordinates
        adata.obsp["spatial_connectivities"] = spatial_result.spatial_connectivities
        adata.obsp["cci_connectivities"] = spatial_result.cci_connectivities
        adata.obs["cci_activity"] = spatial_result.cci_activity
        adata.layers["cci_signal"] = spatial_result.cci_signal.T
        cci_effects = np.zeros((numbers["genes"], numbers["genes"]), dtype=float)
        resolved_cci_params = spatial_result.uns["params"]
        for row in resolved_cci_params.itertuples(index=False):
            cci_effects[int(row.target), int(row.regulator)] = float(row.effect)
        adata.varp["cci_effects"] = cci_effects
        cci_options = asdict(cci_opts)
        cci_options.pop("params", None)
        cci_options = {key: value for key, value in cci_options.items() if value is not None}
        cci_options["cell_type_lr_pairs"] = np.asarray(
            cci_options["cell_type_lr_pairs"],
            dtype=int,
        )
        if not isinstance(cci_options.get("cell_type_interaction"), (str, type(None))):
            cci_options["cell_type_interaction"] = "explicit"
        adata.uns["cci"] = {
            "type_map": spatial_result.uns["type_map"],
            "cell_type_interaction": spatial_result.uns["cell_type_interaction"],
            "cell_type_param": spatial_result.uns["cell_type_param"],
            "regulators": spatial_result.uns["regulators"],
            "params": resolved_cci_params,
            "spatial_pair_mixing": spatial_result.uns["spatial_pair_mixing"],
            "param_columns": list(resolved_cci_params.columns),
            "options": cci_options,
        }
    adata.uns["region_to_gene"] = region_gene_links
    adata.uns["cif"] = cif
    adata.uns["giv"] = gene_programs
    adata.uns["riv"] = region_programs
    adata.uns["kinetic_params"] = kinetic_params
    if grn is not None:
        grn_effects = np.zeros((numbers["genes"], numbers["genes"]), dtype=float)
        for row in grn.params.itertuples(index=False):
            grn_effects[int(row.target), int(row.regulator)] = float(row.effect)
        adata.varp["grn_effects"] = grn_effects
        adata.uns["grn"] = {
            "name_map": grn.name_map,
            "regulators": grn.regulators,
            "targets": grn.targets,
            "param_columns": list(grn.params.columns),
        }
    else:
        adata.uns["grn"] = {}
    option_dict = asdict(opts)
    option_dict.pop("grn", None)
    option_dict.pop("cci", None)
    option_dict["region_distrib"] = np.asarray(option_dict["region_distrib"])
    if option_dict.get("discrete_pop_size") is not None:
        option_dict["discrete_pop_size"] = np.asarray(
            option_dict["discrete_pop_size"],
            dtype=int,
        )
    if opts.tree is not None:
        option_dict["tree"] = {
            "edges": np.asarray(opts.tree.edges, dtype=float),
            "root": int(opts.tree.root),
            "tips": np.asarray(opts.tree.tips, dtype=int),
        }
    adata.uns["options"] = option_dict
    adata.uns["n"] = numbers
    program = None
    if return_program:
        if cell_type_cif_means is None:
            raise NotImplementedError("share_cell_types currently requires discrete_cif=True.")
        program = _CellTypeProgram(
            tree_tips=tuple(str(tip) for tip in opts.tree.tips),
            num_cifs=opts.num_cifs,
            diff_cif=numbers["diff_cif"].copy(),
            nd_cif=numbers["nd_cif"].copy(),
            cif_pop_means={
                name: None if values is None else values.copy() for name, values in cell_type_cif_means.items()
            },
            giv={name: values.copy() for name, values in gene_programs.items()},
            riv=region_programs.copy(),
            region_to_gene=region_gene_links.copy(),
        )
        adata.uns["cell_type_program"] = {
            "source": "self",
            "tree_tips": np.asarray(program.tree_tips),
            "num_cifs": int(program.num_cifs),
        }
    elif shared_program is not None:
        adata.uns["cell_type_program"] = {
            "source": "shared",
            "tree_tips": np.asarray(shared_program.tree_tips),
            "num_cifs": int(shared_program.num_cifs),
        }
    return adata, program


def sim_replicates(
    base_options: dict[str, Any],
    replicates: list[dict[str, Any]],
    merge: bool = False,
    share_cell_types: bool = False,
    progress: bool = False,
) -> list[ad.AnnData] | ad.AnnData:
    """Simulate multiple biological samples from shared options plus
    overrides."""
    if not replicates:
        raise ValueError("replicates must contain at least one sample specification.")

    datasets = []
    shared_program = None
    shared_source = None
    for replicate in replicates:
        name = str(replicate["name"])
        condition = str(replicate.get("condition", name))
        options = deepcopy(base_options)
        for key, value in deepcopy(dict(replicate.get("options", {}) or {})).items():
            if isinstance(options.get(key), dict) and isinstance(value, dict):
                options[key].update(value)
            else:
                options[key] = value
        if progress:
            options["progress"] = True
        if share_cell_types and not bool(options.get("discrete_cif", options.get("discrete.cif", False))):
            raise NotImplementedError("share_cell_types currently requires discrete_cif=True.")
        if share_cell_types and shared_program is None:
            adata, shared_program = _sim_true_counts(options, return_program=True)
            shared_source = name
        elif share_cell_types:
            adata, _program = _sim_true_counts(options, shared_program=shared_program)
        else:
            adata = sim_true_counts(options)
        adata.obs["sample"] = name
        adata.obs["condition"] = condition
        adata.obs_names = pd.Index(
            [f"{name}:{obs_name}" for obs_name in adata.obs_names],
            name=adata.obs_names.name,
        )
        adata.uns["sample"] = {
            "name": name,
            "condition": condition,
            "share_cell_types": bool(share_cell_types),
        }
        if share_cell_types:
            adata.uns["sample"]["shared_cell_type_source"] = shared_source
        datasets.append(adata)

    reference_genes = datasets[0].var_names
    for dataset in datasets[1:]:
        if dataset.n_vars != len(reference_genes) or not dataset.var_names.equals(reference_genes):
            raise ValueError("All replicates must share the same gene universe to merge.")
    if not merge:
        return datasets
    names = [str(dataset.obs["sample"].iloc[0]) for dataset in datasets]
    merged = ad.concat(
        datasets,
        label="sample",
        keys=names,
        index_unique=None,
        merge="same",
        uns_merge=None,
        pairwise=True,
    )
    merged.uns["replicates"] = {
        name: {
            "sample": dataset.uns["sample"],
            "options": dataset.uns["options"],
            "grn": dataset.uns.get("grn", {}),
            "cci": dataset.uns.get("cci", {}),
            "n": dataset.uns.get("n", {}),
        }
        for name, dataset in zip(names, datasets)
    }
    for key in ("grn_effects", "cci_effects"):
        values = [dataset.varp[key] for dataset in datasets if key in dataset.varp]
        if not values:
            continue
        if len(values) == len(datasets) and all(np.array_equal(values[0], value) for value in values[1:]):
            merged.varp[key] = values[0]
        else:
            for name, dataset in zip(names, datasets):
                if key in dataset.varp:
                    merged.varp[f"{key}_{name}"] = dataset.varp[key]
    return merged


def _normalize_grn(opts: SimOptions) -> _GRN | None:
    if opts.grn is None:
        return None
    if isinstance(opts.grn, float) and np.isnan(opts.grn):
        return None

    params = pd.DataFrame(opts.grn).iloc[:, :3].copy()
    params.columns = ["target", "regulator", "effect"]
    params["effect"] = pd.to_numeric(params["effect"])
    if params[["target", "regulator"]].duplicated().any():
        raise ValueError("Duplicated edges found in the GRN.")

    gene_ids = sorted(
        {str(x) for x in params["target"]}.union(str(x) for x in params["regulator"]),
        key=_gene_sort_key,
    )
    name_map = {gene_id: idx for idx, gene_id in enumerate(gene_ids)}
    mapped = params.copy()
    mapped["target"] = mapped["target"].astype(str).map(name_map)
    mapped["regulator"] = mapped["regulator"].astype(str).map(name_map)

    targets = np.array(sorted(mapped["target"].unique()), dtype=int)
    regulators = np.array(sorted(mapped["regulator"].unique()), dtype=int)
    geff = np.zeros((len(gene_ids), len(regulators)), dtype=float)
    reg_index = {reg: i for i, reg in enumerate(regulators)}
    for row in mapped.itertuples(index=False):
        geff[int(row.target), reg_index[int(row.regulator)]] = float(row.effect)

    return _GRN(mapped, name_map, gene_ids, targets, regulators, geff)


def _gene_sort_key(value: str) -> tuple[int, int | str]:
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _numbers(opts: SimOptions, grn: _GRN | None) -> dict[str, Any]:
    if grn is None:
        if opts.num_genes is None:
            raise ValueError("num_genes is required when GRN is disabled.")
        grn_genes = 0
        genes = opts.num_genes
        regulators = 0
        targets = 0
        gene_names = [str(i + 1) for i in range(genes)]
    else:
        grn_genes = len(grn.gene_names)
        if opts.num_genes and opts.num_genes >= grn_genes:
            genes = opts.num_genes
        else:
            target_genes = grn_genes + grn_genes * opts.unregulated_gene_ratio
            genes = int(np.ceil((target_genes - 1e-9) / 10) * 10)
        regulators = len(grn.regulators)
        targets = len(grn.targets)
        gene_names = grn.gene_names + [str(i + 1) for i in range(grn_genes, genes)]
        extra = genes - grn_genes
        if extra > 0:
            grn.geff = np.vstack([grn.geff, np.zeros((extra, regulators), dtype=float)])
            grn.gene_names = gene_names

    diff = int(np.ceil(opts.num_cifs * opts.diff_cif_fraction))
    vary = {
        "all": (True, True, True),
        "kon": (True, False, False),
        "koff": (False, True, False),
        "s": (False, False, True),
        "except_kon": (False, True, True),
        "except_koff": (True, False, True),
        "except_s": (True, True, False),
    }[opts.vary]
    diff_cif = np.array([diff if flag else 0 for flag in vary], dtype=int)
    return {
        "cells": opts.num_cells,
        "genes": genes,
        "gene_names": gene_names,
        "grn_genes": grn_genes,
        "non_grn_genes": genes - grn_genes,
        "regulators": regulators,
        "targets": targets,
        "cifs": opts.num_cifs,
        "diff_cif": diff_cif,
        "nd_cif": opts.num_cifs - diff_cif,
        "regions": 3 * genes,
    }


def _continuous_cif(
    opts: SimOptions,
    numbers: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    neutral = sample_subtree(
        opts.tree,
        opts.num_cells,
        opts.cif_center,
        rng,
    )[: opts.num_cells, :]
    param_names = ("kon", "koff", "s")
    cif: dict[str, np.ndarray] = {}

    for iparam, name in enumerate(param_names):
        nd = numbers["nd_cif"][iparam]
        de = numbers["diff_cif"][iparam]
        cols = []
        if nd:
            cols.append(
                rng.normal(
                    opts.cif_center,
                    opts.cif_sigma,
                    size=(opts.num_cells, nd),
                ),
            )
        if de:
            diff_cols = [
                sample_subtree(
                    opts.tree,
                    opts.num_cells,
                    opts.cif_center,
                    rng,
                    neutral=neutral,
                )[: opts.num_cells, 3]
                for _idx in range(de)
            ]
            cols.append(np.column_stack(diff_cols))
        cif[name] = np.concatenate(cols, axis=1) if cols else np.empty((opts.num_cells, 0))

    terminal_by_edge = terminal_descendants(opts.tree)
    edge_labels = [f"{int(parent)}_{int(child)}" for parent, child in neutral[:, :2]]
    terminal_labels = [str(terminal_by_edge[(int(parent), int(child))]) for parent, child in neutral[:, :2]]
    meta = pd.DataFrame(
        {
            "pop": edge_labels,
            "cell_type": terminal_labels,
            "depth": neutral[:, 2],
            "cif_state": neutral[:, 3],
        },
    )
    return cif, meta


def _discrete_cif(
    opts: SimOptions,
    numbers: dict[str, Any],
    rng: np.random.Generator,
    shared_pop_means: dict[str, np.ndarray | None] | None = None,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, np.ndarray | None]]:
    pop_sizes = _discrete_pop_sizes(opts, rng)
    cov = tip_covariance(opts.tree)
    param_names = ("kon", "koff", "s")
    cif: dict[str, np.ndarray] = {}
    pop_means_by_param: dict[str, np.ndarray | None] = {}

    for iparam, name in enumerate(param_names):
        nd = numbers["nd_cif"][iparam]
        de = numbers["diff_cif"][iparam]
        cols = []
        if nd:
            cols.append(
                rng.normal(
                    opts.cif_center,
                    opts.cif_sigma,
                    size=(opts.num_cells, nd),
                ),
            )
        if de:
            if shared_pop_means is not None:
                pop_means = shared_pop_means[name]
                if pop_means is None or pop_means.shape != (de, len(opts.tree.tips)):
                    raise ValueError("Shared cell-type CIF means are incompatible with this replicate.")
            else:
                pop_means = rng.multivariate_normal(
                    mean=np.full(len(opts.tree.tips), opts.cif_center),
                    cov=cov,
                    size=de,
                )
            pop_means_by_param[name] = pop_means
            pop_blocks = []
            for pop_idx, size in enumerate(pop_sizes):
                pop_blocks.append(
                    rng.normal(
                        pop_means[:, pop_idx],
                        opts.cif_sigma,
                        size=(size, de),
                    ),
                )
            cols.append(np.vstack(pop_blocks))
        else:
            pop_means_by_param[name] = None
        cif[name] = np.concatenate(cols, axis=1) if cols else np.empty((opts.num_cells, 0))

    pop_labels = [str(tip) for tip, size in zip(opts.tree.tips, pop_sizes, strict=True) for _idx in range(size)]
    meta = pd.DataFrame(
        {
            "pop": pop_labels,
            "cell_type": pop_labels,
            "cell_type_idx": pop_labels,
        },
    )
    return cif, meta, pop_means_by_param


def _discrete_pop_sizes(opts: SimOptions, rng: np.random.Generator) -> np.ndarray:
    n_pop = len(opts.tree.tips)
    if n_pop == 1:
        return np.array([opts.num_cells], dtype=int)
    if opts.discrete_pop_size is not None:
        pop_sizes = np.asarray(opts.discrete_pop_size, dtype=int)
        if len(pop_sizes) != n_pop:
            raise ValueError(
                "discrete_pop_size must have one entry per tree tip.",
            )
        if int(pop_sizes.sum()) != opts.num_cells:
            raise ValueError("discrete_pop_size must sum to num_cells.")
        if np.any(pop_sizes < 0):
            raise ValueError("discrete_pop_size cannot contain negative values.")
        return pop_sizes

    min_size = opts.discrete_min_pop_size
    if opts.num_cells < min_size * n_pop:
        raise ValueError(
            "discrete_min_pop_size is too large for num_cells and tree tips.",
        )
    min_idx = opts.discrete_min_pop_index - 1
    if min_idx >= n_pop:
        raise ValueError("discrete_min_pop_index exceeds the number of tree tips.")

    pop_sizes = np.full(n_pop, min_size, dtype=int)
    larger = np.array([idx for idx in range(n_pop) if idx != min_idx], dtype=int)
    pop_sizes[larger] = (opts.num_cells - min_size) // len(larger)
    leftover = opts.num_cells - int(pop_sizes.sum())
    if leftover > 0:
        chosen = rng.choice(larger, size=leftover, replace=False)
        pop_sizes[chosen] += 1
    return pop_sizes


def _identity_vectors(
    size: int,
    n_cif: int,
    prob: float,
    mean: float,
    sd: float,
    rng: np.random.Generator,
) -> np.ndarray:
    nonzero = rng.binomial(1, prob, size=(size, n_cif)).astype(bool)
    values = np.zeros((size, n_cif), dtype=float)
    values[nonzero] = rng.normal(mean, sd, size=int(nonzero.sum()))
    return values


def _gene_identity_vectors(
    opts: SimOptions,
    numbers: dict[str, Any],
    grn: _GRN | None,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    gene_programs = {
        name: _identity_vectors(
            numbers["genes"],
            opts.num_cifs,
            opts.giv_prob,
            opts.giv_mean,
            opts.giv_sd,
            rng,
        )
        for name in ("kon", "koff", "s")
    }
    if grn is None:
        return gene_programs

    expression_programs = gene_programs["s"]
    expression_programs[grn.targets, :] = 0.0
    regulator_programs = rng.normal(
        0.0,
        1.0,
        size=(len(grn.regulators), opts.num_cifs),
    )
    if numbers["diff_cif"][2] > 0:
        first_differential_cif = numbers["nd_cif"][2]
        regulator_programs[:, first_differential_cif:] += rng.normal(
            1.5,
            0.2,
            size=(len(grn.regulators), numbers["diff_cif"][2]),
        )
    expression_programs[grn.regulators, :] = regulator_programs
    regulator_counts_by_target = np.maximum((grn.geff != 0).sum(axis=1, keepdims=True), 1)
    target_programs = grn.geff @ regulator_programs / regulator_counts_by_target
    expression_programs[grn.targets, :] = target_programs[grn.targets, :] * opts.grn_effect
    gene_programs["s"] = expression_programs
    return gene_programs


def _region_to_gene(
    opts: SimOptions,
    numbers: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    region_to_gene = np.zeros((numbers["regions"], numbers["genes"]), dtype=np.int8)
    regulated_by = rng.choice(
        [0, 1, 2],
        size=numbers["genes"],
        p=np.array(opts.region_distrib, dtype=float),
    )
    for gene_idx, n_regions in enumerate(regulated_by):
        if n_regions == 1:
            region_to_gene[rng.integers(0, numbers["regions"]), gene_idx] = 1
        elif n_regions == 2:
            start = rng.integers(0, numbers["regions"] - 1)
            region_to_gene[start : start + 2, gene_idx] = 1
    return region_to_gene


def _simulate_atac(
    opts: SimOptions,
    cif_s: np.ndarray,
    riv: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    params = cif_s @ riv.T
    threshold = np.quantile(params, opts.atac_p_zero)
    clean = np.zeros_like(params)
    mask = params > threshold
    if mask.any():
        scaled = params[mask] - threshold
        clean[mask] = np.expm1(np.log1p(scaled - scaled.min() + 1.0))
    clean += rng.gamma(shape=0.5, scale=0.05, size=clean.shape) * (clean > 0)
    observed = rng.poisson(np.clip(clean, 0, None) * 0.3)
    return clean.T, observed.T


def _kinetic_params(
    opts: SimOptions,
    cif: dict[str, np.ndarray],
    giv: dict[str, np.ndarray],
    grn: _GRN | None,
    atac_clean: np.ndarray,
    region_to_gene: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    params_log: dict[str, np.ndarray] = {}
    for name in ("kon", "koff", "s"):
        base = cif[name] @ giv[name].T
        samples = _sample_kinetic_log_density(name, base.size, rng)
        params_log[name] = _rank_match_density(base, samples).T

    gene_access = region_to_gene.T @ atac_clean
    region_counts = np.maximum(region_to_gene.sum(axis=0)[:, None], 1)
    gene_access = gene_access / region_counts
    if np.any(gene_access > 0):
        gene_access = gene_access / gene_access.max()

    affected = region_to_gene.sum(axis=0) > 0
    if np.any(affected):
        access_rank = rankdata(gene_access[affected, :].ravel(), method="ordinal")
        kon_rank = rankdata(params_log["kon"][affected, :].ravel(), method="ordinal")
        blended_rank = opts.atac_effect * access_rank + (1.0 - opts.atac_effect) * kon_rank
        samples = _sample_kinetic_log_density("kon", len(blended_rank), rng)
        params_log["kon"][affected, :] = _rank_match_density(
            blended_rank.reshape((int(affected.sum()), opts.num_cells)),
            samples,
        )

    if opts.bimod > 0:
        bimod_genes = rng.choice(
            np.arange(params_log["kon"].shape[0]),
            size=int(np.ceil(params_log["kon"].shape[0] * 0.5)),
            replace=False,
        )
        params_log["kon"][bimod_genes, :] -= opts.bimod
        params_log["koff"][bimod_genes, :] -= opts.bimod

    params = {name: np.power(10.0, np.clip(values, -4.0, 4.0)) for name, values in params_log.items()}

    params["s"] *= opts.scale_s
    if grn is not None:
        regulator_expr = params["s"][grn.regulators, :]
        grn_signal = grn.geff @ regulator_expr
        if np.any(grn_signal > 0):
            grn_signal = grn_signal / grn_signal.max()
        params["s"] *= 1.0 + opts.grn_effect * grn_signal

    return params


def _simulate_rna(
    opts: SimOptions,
    params: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    y_mean = params["kon"] / (params["kon"] + params["koff"] + 1e-8)
    x_mean = y_mean * params["s"]
    beta_fraction = rng.beta(
        np.clip(params["kon"], 1e-6, None),
        np.clip(params["koff"], 1e-6, None),
    )
    poisson = rng.poisson(np.clip(beta_fraction * params["s"], 0, None))
    blended = opts.intrinsic_noise * poisson + (1.0 - opts.intrinsic_noise) * x_mean
    return np.rint(blended).astype(np.int64)


def _sample_kinetic_log_density(
    name: str,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample approximate log10 kinetic parameters for MVP rank matching.

    The R implementation learns these densities from bundled Zeisel parameters.
    Until that asset is converted, these fixed distributions preserve the same
    rank-matching and Beta-Poisson mechanics with plausible parameter ranges.

    """
    if name == "s":
        main = rng.normal(1.4, 0.45, size=size)
        high = rng.normal(2.1, 0.35, size=size)
        use_high = rng.random(size) < 0.15
        return np.where(use_high, high, main)
    if name == "kon":
        return rng.normal(-0.45, 0.55, size=size)
    if name == "koff":
        return rng.normal(-0.35, 0.55, size=size)
    raise ValueError(f"Unknown kinetic parameter: {name}")


def _rank_match_density(raw: np.ndarray, samples: np.ndarray) -> np.ndarray:
    flat = np.asarray(raw).ravel()
    sorted_samples = np.sort(samples)
    ranks = rankdata(flat, method="ordinal").astype(int) - 1
    quantile_idx = np.floor(
        ranks * (len(sorted_samples) - 1) / max(len(ranks) - 1, 1),
    ).astype(int)
    return sorted_samples[quantile_idx].reshape(np.shape(raw))
