"""Option normalization and validation for the MVP simulator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from scmultisim.trees import phyla5

ALIASES = {
    "rand.seed": "rand_seed",
    "num.cells": "num_cells",
    "num.genes": "num_genes",
    "num.cifs": "num_cifs",
    "diff.cif.fraction": "diff_cif_fraction",
    "cif.center": "cif_center",
    "cif.sigma": "cif_sigma",
    "discrete.cif": "discrete_cif",
    "discrete.pop.size": "discrete_pop_size",
    "discrete.min.pop.size": "discrete_min_pop_size",
    "discrete.min.pop.index": "discrete_min_pop_index",
    "unregulated.gene.ratio": "unregulated_gene_ratio",
    "grn.effect": "grn_effect",
    "giv.mean": "giv_mean",
    "giv.prob": "giv_prob",
    "giv.sd": "giv_sd",
    "riv.mean": "riv_mean",
    "riv.prob": "riv_prob",
    "riv.sd": "riv_sd",
    "region.distrib": "region_distrib",
    "atac.effect": "atac_effect",
    "atac.p_zero": "atac_p_zero",
    "intrinsic.noise": "intrinsic_noise",
    "do.velocity": "do_velocity",
    "dynamic.GRN": "dynamic_grn",
    "scale.s": "scale_s",
    "bimod": "bimod",
    "progress": "progress",
}


@dataclass(frozen=True)
class SimOptions:
    rand_seed: int = 0
    grn: Any = None
    num_cells: int = 1000
    num_genes: int | None = None
    num_cifs: int = 50
    tree: Any = None
    diff_cif_fraction: float = 0.9
    cif_center: float = 1.0
    cif_sigma: float = 0.1
    discrete_cif: bool = False
    discrete_pop_size: tuple[int, ...] | list[int] | None = None
    discrete_min_pop_size: int = 70
    discrete_min_pop_index: int = 1
    unregulated_gene_ratio: float = 0.1
    grn_effect: float = 1.0
    giv_mean: float = 0.0
    giv_prob: float = 0.3
    giv_sd: float = 1.0
    riv_mean: float = 0.0
    riv_prob: float = 0.3
    riv_sd: float = 1.0
    region_distrib: tuple[float, float, float] = (0.1, 0.5, 0.4)
    atac_effect: float = 0.5
    atac_p_zero: float = 0.8
    intrinsic_noise: float = 1.0
    do_velocity: bool = False
    dynamic_grn: Any = None
    cci: Any = None
    scale_s: float = 1.0
    bimod: float = 0.0
    vary: str = "s"
    progress: bool = False


def normalize_options(options: Mapping[str, Any] | None) -> SimOptions:
    """Normalize R-style and Python-style option names into ``SimOptions``."""
    raw = dict(options or {})
    normalized: dict[str, Any] = {}
    for key, value in raw.items():
        canonical = ALIASES.get(key, key)
        if canonical == "GRN":
            canonical = "grn"
        normalized[canonical] = value

    if "tree" not in normalized or normalized["tree"] is None:
        normalized["tree"] = phyla5()

    if normalized.get("do_velocity", False):
        raise NotImplementedError(
            "MVP supports only nonvelocity simulations; set do_velocity=False.",
        )
    if normalized.get("dynamic_grn") is not None:
        raise NotImplementedError("MVP does not support dynamic GRN yet.")
    opts = SimOptions(**normalized)
    _validate(opts)
    return opts


def _validate(opts: SimOptions) -> None:
    if opts.num_cells <= 0:
        raise ValueError("num_cells must be positive.")
    if opts.num_genes is not None and opts.num_genes <= 0:
        raise ValueError("num_genes must be positive when provided.")
    if opts.num_cifs <= 0:
        raise ValueError("num_cifs must be positive.")
    if not 0 <= opts.diff_cif_fraction <= 1:
        raise ValueError("diff_cif_fraction must be between 0 and 1.")
    if opts.cif_sigma < 0:
        raise ValueError("cif_sigma must be non-negative.")
    if not 0 <= opts.intrinsic_noise <= 1:
        raise ValueError("intrinsic_noise must be between 0 and 1.")
    if not 0 <= opts.bimod <= 1:
        raise ValueError("bimod must be between 0 and 1.")
    if opts.discrete_min_pop_size < 0:
        raise ValueError("discrete_min_pop_size must be non-negative.")
    if opts.discrete_min_pop_index < 1:
        raise ValueError("discrete_min_pop_index is one-based and must be positive.")
    if not 0 <= opts.giv_prob <= 1 or not 0 <= opts.riv_prob <= 1:
        raise ValueError("giv_prob and riv_prob must be between 0 and 1.")
    if len(opts.region_distrib) != 3:
        raise ValueError(
            "region_distrib must contain probabilities for 0, 1, and 2 regions.",
        )
    if abs(sum(opts.region_distrib) - 1.0) > 1e-8:
        raise ValueError("region_distrib must sum to 1.")
    if opts.vary not in {
        "all",
        "kon",
        "koff",
        "s",
        "except_kon",
        "except_koff",
        "except_s",
    }:
        raise ValueError("vary is not a supported kinetic parameter selector.")
