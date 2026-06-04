"""Small differentiation-tree helpers used by the MVP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tree:
    """Minimal rooted tree representation."""

    edges: tuple[tuple[int, int, float], ...]
    root: int
    tips: tuple[int, ...]

    @property
    def total_branch_length(self) -> float:
        return sum(edge[2] for edge in self.edges)

    def children(self, node: int) -> tuple[tuple[int, int, float], ...]:
        return tuple(edge for edge in self.edges if edge[0] == node)


def phyla1(length: float = 1.0) -> Tree:
    return Tree(edges=((1, 2, float(length)),), root=1, tips=(2,))


def phyla3() -> Tree:
    return Tree(
        edges=(
            (1, 2, 1.0),
            (1, 3, 1.0),
            (2, 4, 1.0),
            (2, 5, 2.0),
        ),
        root=1,
        tips=(3, 4, 5),
    )


def phyla5() -> Tree:
    return Tree(
        edges=(
            (1, 2, 1.0),
            (1, 3, 1.0),
            (2, 4, 1.0),
            (2, 5, 1.0),
            (3, 6, 1.0),
            (3, 7, 0.2),
            (6, 8, 0.2),
            (6, 9, 3.0),
        ),
        root=1,
        tips=(4, 5, 7, 8, 9),
    )


Phyla1 = phyla1
Phyla3 = phyla3
Phyla5 = phyla5


def sample_subtree(
    tree: Tree,
    ncells: int,
    center: float,
    rng: np.random.Generator,
    neutral: np.ndarray | None = None,
) -> np.ndarray:
    """Sample R-style Brownian states along all branches in a tree.

    The result columns are ``from``, ``to``, ``time``, and ``state``. When a
    neutral trajectory is supplied, the same branch times are reused and only
    the Brownian state is resampled.

    """
    rows = _sample_subtree_node(
        tree=tree,
        parent=tree.root,
        depth=0.0,
        ancestor_state=center,
        ncells=ncells,
        rng=rng,
        neutral=neutral,
    )
    if not rows:
        raise ValueError("Tree sampling produced no cells; increase num_cells.")
    return np.asarray(rows, dtype=float)


def terminal_descendants(tree: Tree) -> dict[tuple[int, int], int]:
    """Map each edge to the lowest terminal descendant under that edge."""
    return {(parent, child): _first_tip(tree, child) for parent, child, _length in tree.edges}


def tip_covariance(tree: Tree) -> np.ndarray:
    """Return a Brownian-motion covariance matrix for tree tips."""
    depths = _node_depths(tree)
    paths = {tip: _path_to_root(tree, tip) for tip in tree.tips}
    cov = np.zeros((len(tree.tips), len(tree.tips)), dtype=float)
    for i, tip_i in enumerate(tree.tips):
        ancestors_i = set(paths[tip_i])
        for j, tip_j in enumerate(tree.tips):
            shared = ancestors_i.intersection(paths[tip_j])
            cov[i, j] = max(depths[node] for node in shared)
    diag = np.sqrt(np.diag(cov))
    denom = np.outer(diag, diag)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.divide(cov, denom, out=np.eye(len(tree.tips)), where=denom > 0)
    return corr


def _sample_subtree_node(
    tree: Tree,
    parent: int,
    depth: float,
    ancestor_state: float,
    ncells: int,
    rng: np.random.Generator,
    neutral: np.ndarray | None,
) -> list[list[float]]:
    rows: list[list[float]] = []
    for edge in tree.children(parent):
        sampled = _sample_edge(
            tree=tree,
            edge=edge,
            depth=depth,
            ancestor_state=ancestor_state,
            ncells=ncells,
            rng=rng,
            neutral=neutral,
        )
        if tree.children(edge[1]):
            next_state = sampled[-1, 3]
            rows.extend(sampled.tolist())
            rows.extend(
                _sample_subtree_node(
                    tree=tree,
                    parent=edge[1],
                    depth=depth + edge[2],
                    ancestor_state=float(next_state),
                    ncells=ncells,
                    rng=rng,
                    neutral=neutral,
                ),
            )
        else:
            rows.extend(sampled.tolist())
    return rows


def _sample_edge(
    tree: Tree,
    edge: tuple[int, int, float],
    depth: float,
    ancestor_state: float,
    ncells: int,
    rng: np.random.Generator,
    neutral: np.ndarray | None,
) -> np.ndarray:
    parent, child, branch_len = edge
    if neutral is None:
        ncell_branch = int(np.ceil(branch_len * ncells / tree.total_branch_length)) - 1
        if ncell_branch < 0:
            raise ValueError("The total number of cells is too few for this tree.")
        if ncell_branch == 0:
            t_sample = np.array([0.0, branch_len], dtype=float)
        else:
            t_sample = np.concatenate(
                [
                    np.array([0.0]),
                    np.linspace(0.0, branch_len, ncell_branch + 1),
                    np.array([branch_len]),
                ],
            )
    else:
        mask = (neutral[:, 0] == parent) & (neutral[:, 1] == child)
        t_sample = np.sort(np.concatenate([[0.0], neutral[mask, 2] - depth]))
    t_interval = np.diff(t_sample)
    state_change = rng.normal(0.0, np.sqrt(t_interval))
    col_time = depth + t_sample[1:]
    col_state = ancestor_state + np.cumsum(state_change)
    return np.column_stack(
        [
            np.full_like(col_time, parent, dtype=float),
            np.full_like(col_time, child, dtype=float),
            col_time,
            col_state,
        ],
    )


def _first_tip(tree: Tree, node: int) -> int:
    children = tree.children(node)
    if not children:
        return node
    return min(_first_tip(tree, child) for _parent, child, _length in children)


def _node_depths(tree: Tree) -> dict[int, float]:
    depths = {tree.root: 0.0}
    pending = [tree.root]
    while pending:
        node = pending.pop()
        for _parent, child, length in tree.children(node):
            depths[child] = depths[node] + length
            pending.append(child)
    return depths


def _path_to_root(tree: Tree, node: int) -> tuple[int, ...]:
    parent_by_child = {child: parent for parent, child, _length in tree.edges}
    path = [node]
    while node in parent_by_child:
        node = parent_by_child[node]
        path.append(node)
    return tuple(path)
