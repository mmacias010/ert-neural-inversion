"""Surveys and simulation meshes for flat-ground dataset groups.

Everything is built in metres for one concrete line, because the forward solver
works in physical units. Models from :mod:`deepert.dataset.geology` live in
units of line length and are evaluated on this mesh via ``normalize_points``.

The simulation mesh is deliberately finer than, and unrelated to, the output
grid the networks predict on: data generated and inverted on the same
discretization would let a network learn the mesh as well as the physics.
"""

from __future__ import annotations

import numpy as np

from deepert.mesh import Mesh
from deepert.survey import Survey


def wenner_alpha(n_electrodes: int) -> np.ndarray:
    """ABMN rows for every Wenner-alpha spacing the line can hold."""

    rows = [
        (i, i + 3 * a, i + a, i + 2 * a)
        for a in range(1, (n_electrodes - 1) // 3 + 1)
        for i in range(n_electrodes - 3 * a)
    ]
    return np.asarray(rows, dtype=np.int32).reshape(-1, 4)


def dipole_dipole(
    n_electrodes: int,
    dipole_lengths: tuple[int, ...] = (1, 2, 3),
    max_level: int = 6,
) -> np.ndarray:
    """ABMN rows for dipole-dipole: current dipole A-B, potential dipole M-N, ``n`` dipoles apart."""

    rows = [
        (i, i + a, i + a * (n + 1), i + a * (n + 2))
        for a in dipole_lengths
        for n in range(1, max_level + 1)
        for i in range(n_electrodes - a * (n + 2))
    ]
    return np.asarray(rows, dtype=np.int32).reshape(-1, 4)


ARRAYS = {"wenner": wenner_alpha, "dipole-dipole": dipole_dipole}


def line_survey(
    n_electrodes: int,
    spacing: float,
    arrays: tuple[str, ...] = ("wenner", "dipole-dipole"),
) -> tuple[Survey, np.ndarray]:
    """Surface electrodes from x = 0 and the combined measurement sequence.

    Returns the survey and, per measurement, the name of the array it belongs to.
    """

    electrodes = np.column_stack([float(spacing) * np.arange(n_electrodes), np.zeros(n_electrodes)])
    blocks, labels = [], []
    for name in arrays:
        rows = ARRAYS[name](n_electrodes)
        blocks.append(rows)
        labels.extend([name] * len(rows))
    return Survey.from_arrays(electrodes, np.concatenate(blocks)), np.asarray(labels)


def graded_axis(core_length: float, cell: float, padding: float, growth: float = 1.3) -> np.ndarray:
    """Node positions from 0: uniform ``cell`` over the core, then cells growing by ``growth``.

    Stops at the first node at or beyond ``core_length + padding``.
    """

    n_core = int(round(core_length / cell))
    if not np.isclose(n_core * cell, core_length):
        raise ValueError(f"core length {core_length} is not a whole number of {cell} cells")
    nodes = list(cell * np.arange(n_core + 1))
    step = cell
    while nodes[-1] < core_length + padding:
        step *= growth
        nodes.append(nodes[-1] + step)
    return np.asarray(nodes)


def line_mesh(
    n_electrodes: int,
    spacing: float,
    *,
    cells_per_spacing: int,
    core_depth: float,
    cell_depth: float,
    padding: float,
    growth: float = 1.3,
) -> Mesh:
    """Triangulated tensor grid: fine under the line, coarsening outward and downward.

    Every electrode sits on a node. ``padding`` is how far the mesh extends past
    the line ends and below ``core_depth``; the forward solver's mixed boundary
    conditions keep the required padding modest.
    """

    length = spacing * (n_electrodes - 1)
    cell = spacing / cells_per_spacing
    right = graded_axis(length, cell, padding, growth)
    left = -graded_axis(0.0, cell, padding, growth)[:0:-1]
    xs = np.concatenate([left, right])
    zs = -graded_axis(core_depth, cell_depth, padding, growth)   # negative z = depth below surface
    return _triangulated_grid(xs, zs)


def _triangulated_grid(xs: np.ndarray, zs: np.ndarray) -> Mesh:
    """Split each rectangle of the ``xs`` x ``zs`` grid into two triangles (as ``build_mesh`` does)."""

    nx, nz = len(xs) - 1, len(zs) - 1
    xx, zz = np.meshgrid(xs, zs)
    nodes = np.column_stack([xx.ravel(), zz.ravel()])

    row, col = np.meshgrid(np.arange(nz), np.arange(nx), indexing="ij")
    top_left = (row * (nx + 1) + col).ravel()
    top_right, bottom_left = top_left + 1, top_left + nx + 1
    bottom_right = bottom_left + 1
    cells = np.empty((2 * top_left.size, 3), dtype=np.int32)
    cells[0::2] = np.column_stack([top_left, top_right, bottom_left])
    cells[1::2] = np.column_stack([top_right, bottom_right, bottom_left])
    return Mesh.from_arrays(nodes, cells, surface_node_ids=np.arange(nx + 1, dtype=np.int32))
