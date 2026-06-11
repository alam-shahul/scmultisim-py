"""Discrete spatial CCI helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from tqdm.auto import tqdm

CCI_ALIASES = {
    "max.neighbors": "max_neighbors",
    "grid.size": "grid_size",
    "same.type.prob": "same_type_prob",
    "cell.type.interaction": "cell_type_interaction",
    "cell.type.lr.pairs": "cell_type_lr_pairs",
    "step.size": "step_size",
    "start.layer": "start_layer",
    "del.lr.pair": "del_lr_pair",
}


@dataclass(frozen=True)
class CCIOptions:
    params: pd.DataFrame
    max_neighbors: int = 4
    grid_size: int | None = None
    same_type_prob: float = 0.8
    cell_type_interaction: str | dict[str, Any] | None = None
    cell_type_lr_pairs: tuple[int, int] = (4, 6)
    spatial_pair_mixing: dict[str, Any] | None = None
    layout: str = "enhanced"
    step_size: float = 1.0
    radius: float | str = 1.0
    start_layer: int | None = None
    del_lr_pair: bool = True


@dataclass
class SpatialResult:
    coordinates: np.ndarray
    spatial_connectivities: sparse.csr_matrix
    cci_connectivities: sparse.csr_matrix
    cci_signal: np.ndarray
    cci_activity: np.ndarray
    uns: dict[str, Any]


def cci_cell_type_params(
    tree: Any | list[str],
    total_lr: int,
    ctype_lr: tuple[int, int] | list[int] = (4, 6),
    step_size: float = 1.0,
    rand: bool = True,
    discrete: bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate cell-type level CCI ground truth.

    The returned tensor has shape ``receiver cell type x sender cell type x LR``.
    This mirrors the R helper for the discrete-population workflow.

    """
    if not discrete:
        raise NotImplementedError("cci_cell_type_params currently supports discrete=True only.")
    if isinstance(tree, list):
        states = sorted(str(value) for value in tree)
    elif hasattr(tree, "tips"):
        states = sorted(str(value) for value in tree.tips)
    else:
        states = sorted(str(value) for value in tree)
    generator = rng if rng is not None else np.random.default_rng()
    tensor = _random_cell_type_tensor(
        len(states),
        int(total_lr),
        tuple(int(x) for x in ctype_lr),
        generator,
        rand=rand,
    )
    return {
        "params": tensor,
        "type_map": {state: idx for idx, state in enumerate(states)},
        "step_size": step_size,
    }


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
    params["target"] = params["target"].map(lambda value: int(value) - 1)
    params["regulator"] = params["regulator"].map(lambda value: int(value) - 1)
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
    if not (not isinstance(radius, str) and radius == 1) and layout != "layers":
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
        spatial_pair_mixing=raw.get("spatial_pair_mixing"),
        layout=layout,
        step_size=float(raw.get("step_size", 1.0)),
        radius=radius,
        start_layer=start_layer,
        del_lr_pair=bool(raw.get("del_lr_pair", True)),
    )


def simulate_spatial_cci(
    cci: CCIOptions,
    cell_types: pd.Series,
    expression_proxy: np.ndarray,
    rng: np.random.Generator,
    progress: bool = False,
) -> SpatialResult:
    """Create spatial layout and aggregate neighbor ligand-receptor effects."""
    labels = cell_types.astype(str).to_numpy()
    coords = _layout_cells(cci, labels, rng)
    type_map, ctype_tensor = _cell_type_tensor(cci, sorted(set(labels)), rng)
    spatial_pair_mixing = None
    if isinstance(cci.spatial_pair_mixing, dict) and bool(cci.spatial_pair_mixing.get("enabled", False)):
        swaps = int(cci.spatial_pair_mixing.get("swaps", 1000))
        if swaps < 0:
            raise ValueError("spatial_pair_mixing.swaps must be non-negative.")
        spatial_pair_mixing = {"enabled": True, "swaps": swaps}
        coords = _mix_spatial_pairs(coords, labels, type_map, ctype_tensor, swaps, rng)
    spatial = _neighbor_graph(coords, cci.max_neighbors, cci.radius, rng)
    signal = np.zeros((expression_proxy.shape[0], expression_proxy.shape[1]), dtype=float)
    cci_edges = sparse.lil_matrix(spatial.shape, dtype=float)
    activity = np.zeros(spatial.shape[0], dtype=float)

    params = cci.params.reset_index(drop=True)
    regulators = np.array(sorted(params["regulator"].unique()), dtype=int)
    regulator_idx = {regulator: idx for idx, regulator in enumerate(regulators)}
    cells = range(spatial.shape[0])
    if progress:
        cells = tqdm(cells, desc="Spatial CCI", unit="cell")
    for cell in cells:
        nbs = spatial[cell].indices
        if len(nbs) == 0:
            continue
        receiver_type = type_map[labels[cell]]
        for nb in nbs[: cci.max_neighbors]:
            sender_type = type_map[labels[nb]]
            edge_weight = 0.0
            inactive_regulator = None
            if cci.del_lr_pair and len(regulators) > 1:
                inactive_regulator = int(rng.integers(0, len(regulators)))
            for pair_idx, row in enumerate(params.itertuples(index=False)):
                active = ctype_tensor[receiver_type, sender_type, pair_idx]
                if active <= 0:
                    continue
                reg_idx = regulator_idx[int(row.regulator)]
                if inactive_regulator is not None and reg_idx == inactive_regulator:
                    continue
                ligand = _ligand_proxy(expression_proxy[int(row.regulator), nb])
                contribution = float(row.effect) * ligand * active
                signal[int(row.target), cell] += contribution
                edge_weight += abs(contribution)
            if edge_weight > 0:
                cci_edges[cell, nb] = edge_weight
                activity[cell] += edge_weight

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
            "cell_type_param": _cell_type_param_table(params, type_map, ctype_tensor),
            "regulators": regulators,
            "spatial_pair_mixing": spatial_pair_mixing,
            "options": cci,
        },
    )


def _ligand_proxy(value: float) -> float:
    """Convert positive kinetic scale values into an R-like ligand CIF proxy."""
    return max(float(np.log10(max(value, 1e-8))), 0.0)


def _mix_spatial_pairs(
    coords: np.ndarray,
    labels: np.ndarray,
    type_map: dict[str, int],
    tensor: np.ndarray,
    swaps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Move active CCI partner types next to each other by swapping coordinates.

    This is a spatial-only perturbation for differential CCI simulations. Cell
    labels and expression stay fixed; only coordinates change. For each
    attempted swap, the function chooses an active unordered cell-type pair
    A/B, chooses an A anchor, finds an adjacent A cell, and swaps that adjacent
    A cell's coordinate with a random B cell.

    Args:
        coords: Spatial coordinates with shape ``n_cells x 2``.
        labels: Cell-type label for each cell.
        type_map: Mapping from cell-type labels to tensor indices.
        tensor: CCI activity tensor with shape
            ``receiver_type x sender_type x lr_pair``.
        swaps: Number of coordinate swaps to attempt.
        rng: NumPy random generator.

    Returns:
        A coordinate array with the same shape as ``coords``. Population sizes,
        cell labels, expression values, and occupied grid locations are
        preserved, but active CCI partner types are more likely to be adjacent.

    """
    index_to_type = {idx: label for label, idx in type_map.items()}
    active_pairs = set()
    for receiver_idx, sender_idx in np.argwhere(tensor.sum(axis=2) > 0):
        if receiver_idx != sender_idx:
            active_pairs.add(tuple(sorted((index_to_type[int(receiver_idx)], index_to_type[int(sender_idx)]))))
    active_pairs = sorted(active_pairs)
    if swaps == 0 or not active_pairs:
        return coords

    mixed = coords.copy()
    cell_indices = {label: np.flatnonzero(labels == label) for label in type_map}
    offsets = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=int)

    for _idx in range(swaps):
        anchor_type, partner_type = active_pairs[int(rng.integers(0, len(active_pairs)))]
        anchor_type_cells = cell_indices[anchor_type]
        partner_type_cells = cell_indices[partner_type]
        if len(anchor_type_cells) == 0 or len(partner_type_cells) == 0:
            continue

        anchor_cell = int(rng.choice(anchor_type_cells))
        coord_to_cell = {tuple(coord.astype(int)): idx for idx, coord in enumerate(mixed)}
        anchor_coord = mixed[anchor_cell].astype(int)
        same_type_neighbor_cells = []
        for offset in offsets:
            nb = coord_to_cell.get(tuple(anchor_coord + offset))
            if nb is not None and labels[nb] == anchor_type:
                same_type_neighbor_cells.append(nb)
        if not same_type_neighbor_cells:
            continue

        displaced_same_type_cell = int(rng.choice(np.asarray(same_type_neighbor_cells, dtype=int)))
        incoming_partner_cell = int(rng.choice(partner_type_cells))
        if incoming_partner_cell == displaced_same_type_cell or incoming_partner_cell == anchor_cell:
            continue
        mixed[[incoming_partner_cell, displaced_same_type_cell]] = mixed[
            [displaced_same_type_cell, incoming_partner_cell]
        ]

    return mixed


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


def _neighbor_graph(
    coords: np.ndarray,
    max_neighbors: int,
    radius: float | str,
    rng: np.random.Generator,
) -> sparse.csr_matrix:
    if not isinstance(radius, str) and radius == 1:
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
    interaction = cci.cell_type_interaction
    if interaction == "random":
        return type_map, _random_cell_type_tensor(n, n_pairs, cci.cell_type_lr_pairs, rng)
    if interaction is None or (isinstance(interaction, str) and interaction != "random"):
        return type_map, np.ones((n, n, n_pairs), dtype=float)

    if isinstance(interaction, dict):
        raw_type_map = interaction.get("type_map", type_map)
        if isinstance(raw_type_map, (list, tuple)):
            interaction_type_map = {str(value): idx for idx, value in enumerate(raw_type_map)}
        else:
            interaction_type_map = {str(key): int(value) for key, value in dict(raw_type_map).items()}
        if interaction_type_map and min(interaction_type_map.values()) == 1:
            interaction_type_map = {key: value - 1 for key, value in interaction_type_map.items()}

        if "active_pairs" in interaction:
            tensor = np.zeros((len(interaction_type_map), len(interaction_type_map), n_pairs), dtype=float)
            for entry in interaction["active_pairs"]:
                receiver = str(entry["receiver"])
                sender = str(entry["sender"])
                if receiver not in interaction_type_map or sender not in interaction_type_map:
                    raise ValueError("active_pairs receiver/sender must be present in type_map.")
                for pair_idx in entry.get("lr_pairs", []):
                    pair_idx = int(pair_idx)
                    if pair_idx < 0 or pair_idx >= n_pairs:
                        raise ValueError("active_pairs lr_pairs entries must be zero-based LR indices.")
                    tensor[interaction_type_map[receiver], interaction_type_map[sender], pair_idx] = float(
                        entry.get("active", 1.0),
                    )
        elif "params" in interaction:
            tensor = np.asarray(interaction["params"], dtype=float)
        else:
            tensor = np.asarray(interaction, dtype=float)

        order = [interaction_type_map[state] for state in states]
        if sorted(order) != list(range(len(states))):
            raise ValueError("cell.type.interaction type_map must match simulated cell types.")
        tensor = tensor[np.ix_(order, order, np.arange(tensor.shape[2]))]
    else:
        tensor = np.asarray(interaction, dtype=float)

    expected = (len(states), len(states), n_pairs)
    if tensor.shape != expected:
        raise ValueError(
            f"cell.type.interaction tensor must have shape {expected}; got {tensor.shape}.",
        )
    return type_map, tensor


def _random_cell_type_tensor(
    n_cell_types: int,
    n_pairs: int,
    ctype_lr: tuple[int, int],
    rng: np.random.Generator,
    rand: bool = True,
) -> np.ndarray:
    tensor = np.zeros((n_cell_types, n_cell_types, n_pairs), dtype=float)
    if not rand:
        return tensor
    low = max(0, min(min(ctype_lr), n_pairs - 2))
    high = min(max(ctype_lr), n_pairs)
    for i in range(n_cell_types):
        for j in range(i + 1):
            if i == j and n_cell_types > 1:
                continue
            n_active = int(rng.integers(low, high + 1)) if high > 0 else 0
            active = rng.choice(n_pairs, size=n_active, replace=False) if n_active else []
            tensor[i, j, active] = 1
            tensor[j, i, active] = 1
    return tensor


def _cell_type_param_table(
    params: pd.DataFrame,
    type_map: dict[str, int],
    tensor: np.ndarray,
) -> pd.DataFrame:
    index_to_type = {idx: state for state, idx in type_map.items()}
    rows = []
    active = np.argwhere(tensor > 0)
    for receiver_idx, sender_idx, pair_idx in active:
        row = params.iloc[int(pair_idx)]
        rows.append(
            {
                "receiver_type": index_to_type[int(receiver_idx)],
                "sender_type": index_to_type[int(sender_idx)],
                "lr_pair": int(pair_idx),
                "target": int(row.target),
                "regulator": int(row.regulator),
                "effect": float(row.effect),
                "active": float(tensor[int(receiver_idx), int(sender_idx), int(pair_idx)]),
            },
        )
    return pd.DataFrame(rows)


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
