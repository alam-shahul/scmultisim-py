"""Discrete spatial CCI helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

CCI_ALIASES = {
    "max.neighbors": "max_neighbors",
    "grid.size": "grid_size",
    "same.type.prob": "same_type_prob",
    "cell.type.interaction": "cell_type_interaction",
    "cell.type.lr.pairs": "cell_type_lr_pairs",
    "step.size": "step_size",
    "start.layer": "start_layer",
}


@dataclass(frozen=True)
class CCIOptions:
    params: pd.DataFrame
    max_neighbors: int = 4
    grid_size: int | None = None
    same_type_prob: float = 0.8
    cell_type_interaction: str | dict[str, Any] | None = None
    cell_type_lr_pairs: tuple[int, int] = (4, 6)
    layout: str = "enhanced"
    step_size: float = 1.0
    radius: float | str = 1.0
    start_layer: int | None = None


@dataclass
class SpatialResult:
    coordinates: np.ndarray
    spatial_connectivities: sparse.csr_matrix
    cci_connectivities: sparse.csr_matrix
    cci_signal: np.ndarray
    cci_activity: np.ndarray
    uns: dict[str, Any]


def parse_cci_options(
    cci: dict[str, Any],
    n_genes: int,
    n_cells: int | None = None,
) -> CCIOptions:
    """Normalize and validate the discrete spatial CCI option."""
    raw = {CCI_ALIASES.get(key, key): value for key, value in dict(cci).items()}
    if "params" not in raw:
        raise ValueError("cci must contain a 'params' table.")
    params = pd.DataFrame(raw["params"]).iloc[:, :3].copy()
    params.columns = ["target", "regulator", "effect"]
    params["target"] = params["target"].map(_gene_index)
    params["regulator"] = params["regulator"].map(_gene_index)
    params["effect"] = pd.to_numeric(params["effect"])
    if params.isna().any().any():
        raise ValueError("cci params must contain target, regulator, and effect values.")
    if (params[["target", "regulator"]] < 0).any().any() or (params[["target", "regulator"]] >= n_genes).any().any():
        raise ValueError("cci target/regulator genes must be within simulated genes.")

    max_neighbors = int(raw.get("max_neighbors", 4))
    if max_neighbors < 1 or max_neighbors > 4:
        max_neighbors = 4
    grid_size = raw.get("grid_size")
    grid_size = None if grid_size is None else int(grid_size)
    lr_pairs = raw.get("cell_type_lr_pairs", (4, 6))
    lr_pairs = tuple(int(x) for x in lr_pairs)
    if len(lr_pairs) == 1:
        lr_pairs = (lr_pairs[0], lr_pairs[0])
    layout = str(raw.get("layout", "enhanced"))
    radius = _parse_radius(raw.get("radius", 1.0))
    if not _is_unit_radius(radius) and layout != "layers":
        raise NotImplementedError("radius > 1 and gaussian radius currently require layout='layers'.")
    start_layer = raw.get("start_layer")
    start_layer = None if start_layer is None else int(start_layer)
    if start_layer is not None and n_cells is not None and start_layer not in {1, n_cells}:
        raise NotImplementedError("start.layer values other than 1 or num_cells are not supported yet.")
    return CCIOptions(
        params=params,
        max_neighbors=max_neighbors,
        grid_size=grid_size,
        same_type_prob=float(raw.get("same_type_prob", 0.8)),
        cell_type_interaction=raw.get("cell_type_interaction"),
        cell_type_lr_pairs=(min(lr_pairs), max(lr_pairs)),
        layout=layout,
        step_size=float(raw.get("step_size", 1.0)),
        radius=radius,
        start_layer=start_layer,
    )


def simulate_spatial_cci(
    cci: CCIOptions,
    cell_types: pd.Series,
    expression_proxy: np.ndarray,
    rng: np.random.Generator,
) -> SpatialResult:
    """Create spatial layout and aggregate neighbor ligand-receptor effects."""
    labels = cell_types.astype(str).to_numpy()
    coords = _layout_cells(cci, labels, rng)
    spatial = _neighbor_graph(coords, cci.max_neighbors, cci.radius, rng)
    type_map, ctype_tensor = _cell_type_tensor(cci, sorted(set(labels)), rng)
    signal = np.zeros((expression_proxy.shape[0], expression_proxy.shape[1]), dtype=float)
    cci_edges = sparse.lil_matrix(spatial.shape, dtype=float)
    activity = np.zeros(spatial.shape[0], dtype=float)

    params = cci.params.reset_index(drop=True)
    for cell in range(spatial.shape[0]):
        nbs = spatial[cell].indices
        if len(nbs) == 0:
            continue
        receiver_type = type_map[labels[cell]]
        for nb in nbs:
            sender_type = type_map[labels[nb]]
            edge_weight = 0.0
            for pair_idx, row in enumerate(params.itertuples(index=False)):
                active = ctype_tensor[receiver_type, sender_type, pair_idx]
                if active <= 0:
                    continue
                ligand = expression_proxy[int(row.regulator), nb]
                effect = float(row.effect) * ligand * active / len(nbs)
                signal[int(row.target), cell] += effect
                edge_weight += effect
            if edge_weight > 0:
                cci_edges[cell, nb] = edge_weight
                activity[cell] += edge_weight

    if np.any(signal > 0):
        signal = signal / signal.max()
    return SpatialResult(
        coordinates=coords,
        spatial_connectivities=spatial,
        cci_connectivities=cci_edges.tocsr(),
        cci_signal=signal,
        cci_activity=activity,
        uns={
            "params": params,
            "type_map": type_map,
            "cell_type_interaction": ctype_tensor,
            "options": cci,
        },
    )


def _gene_index(value: Any) -> int:
    return int(value) - 1


def _layout_cells(
    cci: CCIOptions,
    labels: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n_cells = len(labels)
    grid_size = cci.grid_size or int(np.ceil(np.sqrt(n_cells) * 3))
    if grid_size * grid_size < n_cells:
        raise ValueError("cci grid_size is too small for the number of cells.")
    if cci.layout == "layers":
        return _layout_layers(n_cells, grid_size, labels, rng)
    if cci.layout != "enhanced":
        raise NotImplementedError("Spatial MVP supports only enhanced and layers layouts.")
    return _layout_enhanced(n_cells, grid_size, labels, cci.same_type_prob, rng)


def _layout_enhanced(
    n_cells: int,
    grid_size: int,
    labels: np.ndarray,
    same_type_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    occupied: dict[tuple[int, int], int] = {}
    coords = np.zeros((n_cells, 2), dtype=int)
    center = (grid_size // 2, grid_size // 2)
    for cell in range(n_cells):
        if cell == 0:
            loc = center
        elif cell <= 4:
            loc = _random_empty_center(grid_size, occupied, rng)
        else:
            loc = _near_existing_location(grid_size, labels, occupied, cell, same_type_prob, rng)
        coords[cell] = loc
        occupied[loc] = cell
    return coords.astype(float)


def _layout_layers(
    n_cells: int,
    grid_size: int,
    labels: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    all_coords = _clutter(n_cells, grid_size, (grid_size // 2, grid_size // 2), rng)
    origin_idx = np.lexsort((all_coords[:, 1], all_coords[:, 0]))[0]
    dist = np.linalg.norm(all_coords - all_coords[origin_idx], axis=1)
    spatial_order = np.argsort(dist)
    type_order = np.argsort(pd.Categorical(labels, categories=sorted(set(labels))).codes, kind="stable")
    coords = np.zeros((n_cells, 2), dtype=float)
    coords[type_order] = all_coords[spatial_order]
    return coords


def _parse_radius(value: Any) -> float | str:
    if isinstance(value, str):
        if value.startswith("gaussian:"):
            sigma = float(value.removeprefix("gaussian:"))
            if sigma <= 0:
                raise ValueError("gaussian radius sigma must be positive.")
            return f"gaussian:{sigma:g}"
        value = float(value)
    radius = float(value)
    if radius < 1:
        raise ValueError("radius must be >= 1.")
    return radius


def _is_unit_radius(radius: float | str) -> bool:
    return not isinstance(radius, str) and radius == 1


def _neighbor_graph(
    coords: np.ndarray,
    max_neighbors: int,
    radius: float | str,
    rng: np.random.Generator,
) -> sparse.csr_matrix:
    if _is_unit_radius(radius):
        return _grid_neighbor_graph(coords, max_neighbors)
    if isinstance(radius, str):
        return _gaussian_neighbor_graph(coords, max_neighbors, radius, rng)
    return _radius_neighbor_graph(coords, max_neighbors, radius, rng)


def _grid_neighbor_graph(coords: np.ndarray, max_neighbors: int) -> sparse.csr_matrix:
    coord_to_cell = {tuple(coord.astype(int)): idx for idx, coord in enumerate(coords)}
    rows: list[int] = []
    cols: list[int] = []
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for idx, coord in enumerate(coords.astype(int)):
        found = []
        for dx, dy in offsets:
            nb = coord_to_cell.get((coord[0] + dx, coord[1] + dy))
            if nb is not None:
                found.append(nb)
        for nb in found[:max_neighbors]:
            rows.append(idx)
            cols.append(nb)
    data = np.ones(len(rows), dtype=float)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(coords), len(coords)))


def _radius_neighbor_graph(
    coords: np.ndarray,
    max_neighbors: int,
    radius: float,
    rng: np.random.Generator,
) -> sparse.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    for idx, coord in enumerate(coords):
        dist = np.linalg.norm(coords - coord, axis=1)
        candidates = np.flatnonzero((dist <= radius) & (dist > 0))
        chosen = _sample_neighbors(candidates, max_neighbors, rng)
        rows.extend([idx] * len(chosen))
        cols.extend(chosen.tolist())
    data = np.ones(len(rows), dtype=float)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(coords), len(coords)))


def _gaussian_neighbor_graph(
    coords: np.ndarray,
    max_neighbors: int,
    radius: str,
    rng: np.random.Generator,
) -> sparse.csr_matrix:
    sigma = float(radius.removeprefix("gaussian:"))
    rows: list[int] = []
    cols: list[int] = []
    for idx, coord in enumerate(coords):
        dist = np.linalg.norm(coords - coord, axis=1)
        candidates = np.flatnonzero(dist > 0)
        weights = np.exp(-(dist[candidates] ** 2) / (2 * sigma**2))
        chosen = _sample_neighbors(candidates, max_neighbors, rng, weights)
        rows.extend([idx] * len(chosen))
        cols.extend(chosen.tolist())
    data = np.ones(len(rows), dtype=float)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(coords), len(coords)))


def _sample_neighbors(
    candidates: np.ndarray,
    max_neighbors: int,
    rng: np.random.Generator,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    if len(candidates) <= max_neighbors:
        return candidates
    if weights is not None:
        total = weights.sum()
        weights = None if total <= 0 else weights / total
    return rng.choice(candidates, size=max_neighbors, replace=False, p=weights)


def _cell_type_tensor(
    cci: CCIOptions,
    states: list[str],
    rng: np.random.Generator,
) -> tuple[dict[str, int], np.ndarray]:
    type_map = {state: idx for idx, state in enumerate(states)}
    n = len(states)
    n_pairs = len(cci.params)
    tensor = np.zeros((n, n, n_pairs), dtype=float)
    interaction = cci.cell_type_interaction
    if interaction == "random":
        low = max(0, min(cci.cell_type_lr_pairs[0], n_pairs))
        high = min(max(cci.cell_type_lr_pairs[1], low), n_pairs)
        for i in range(n):
            for j in range(i + 1):
                if i == j and n > 1:
                    continue
                n_active = int(rng.integers(low, high + 1)) if high > 0 else 0
                active = rng.choice(n_pairs, size=n_active, replace=False) if n_active else []
                tensor[i, j, active] = 1
                tensor[j, i, active] = 1
    else:
        tensor[:] = 1
    return type_map, tensor


def _random_empty_center(
    grid_size: int,
    occupied: dict[tuple[int, int], int],
    rng: np.random.Generator,
) -> tuple[int, int]:
    low = int(0.3 * grid_size)
    high = max(low + 1, int(0.7 * grid_size))
    while True:
        loc = (int(rng.integers(low, high)), int(rng.integers(low, high)))
        if loc not in occupied:
            return loc


def _near_existing_location(
    grid_size: int,
    labels: np.ndarray,
    occupied: dict[tuple[int, int], int],
    cell: int,
    same_type_prob: float,
    rng: np.random.Generator,
) -> tuple[int, int]:
    candidates: list[tuple[tuple[int, int], bool]] = []
    for loc, existing_cell in occupied.items():
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nb = (loc[0] + dx, loc[1] + dy)
            if 0 <= nb[0] < grid_size and 0 <= nb[1] < grid_size and nb not in occupied:
                candidates.append((nb, labels[existing_cell] == labels[cell]))
    same = [loc for loc, is_same in candidates if is_same]
    different = [loc for loc, is_same in candidates if not is_same]
    if same and (not different or rng.random() < same_type_prob):
        pool = same
    else:
        pool = different or same
    return pool[int(rng.integers(0, len(pool)))]


def _clutter(
    n_cells: int,
    grid_size: int,
    center: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    occupied = {center: 0}
    coords = [center]
    while len(coords) < n_cells:
        loc = coords[int(rng.integers(0, len(coords)))]
        neighbors = [(loc[0] - 1, loc[1]), (loc[0] + 1, loc[1]), (loc[0], loc[1] - 1), (loc[0], loc[1] + 1)]
        rng.shuffle(neighbors)
        for nb in neighbors:
            if 0 <= nb[0] < grid_size and 0 <= nb[1] < grid_size and nb not in occupied:
                occupied[nb] = len(coords)
                coords.append(nb)
                break
    return np.asarray(coords, dtype=float)
