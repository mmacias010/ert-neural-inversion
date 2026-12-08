"""Coverage mask: the output-grid cells a survey actually constrains.

Metrics are reported over the whole output grid and over this mask. The mask
belongs to the survey, not to a sample, so it is the same for every network and
every model: it is computed once, from the sensitivity of a homogeneous
half-space, and stored next to the shards (``coverage.npz``).

Sensitivity is the PyGIMLi-style coverage: absolute log-log sensitivities
``d ln rhoa_i / d ln rho_j`` summed over measurements and divided by cell area,
so cell size does not matter. Each output-grid cell takes the mean over the
simulation-mesh cells whose centroids fall inside it.

Threshold: a cell is covered if it is at least as well sensed as the output
cell at the bottom of the grid under the middle of the line. The grid already
stops at the depth of investigation, so a quantile rule (Stage 1 used the
median over a 100 m deep mesh) would discard well-resolved cells; this rule
keeps the whole central column and removes the poorly sensed lower corners
beyond the line ends of the deep measurements.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

COVERAGE_FILE = "coverage.npz"
RULE = "sensitivity >= sensitivity of the bottom-row cell at mid-line (homogeneous half-space)"


def survey_coverage(setup, config, resistivity: float = 100.0) -> dict[str, np.ndarray]:
    """Sensitivity on the output grid and the coverage mask for one flat-line survey.

    ``setup`` and ``config`` are a :class:`~deepert.dataset.generate.FlatLineSetup` and
    :class:`~deepert.dataset.geology.GeologyConfig`. Uses the forward solver, so it is
    slow-ish (one Jacobian) and imports deepert's solver.
    """

    from deepert.dataset.generate import Simulator

    simulator = Simulator(setup, config)
    mesh = simulator.mesh
    sigma = np.full(mesh.cell_count, 1.0 / resistivity)
    resistance = np.asarray(simulator.forward.resistance(sigma), dtype=float)
    jacobian = np.asarray(simulator.forward.jacobian(sigma), dtype=float)   # dR_i / d sigma_j
    log_log = jacobian * sigma[None, :] / resistance[:, None]               # |d ln rhoa / d ln rho|

    nodes = np.asarray(mesh.nodes, dtype=float)
    corners = nodes[np.asarray(mesh.cells)]
    areas = 0.5 * np.abs(
        (corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
        - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1])
    )
    density = np.abs(log_log).sum(axis=0) / areas

    nx, nz = setup.grid
    depth = config.doi * setup.line_length
    centroids = corners.mean(axis=1)
    col = np.floor(centroids[:, 0] / setup.line_length * nx).astype(int)
    row = np.floor(-centroids[:, 1] / depth * nz).astype(int)
    inside = (col >= 0) & (col < nx) & (row >= 0) & (row < nz)
    flat = row[inside] * nx + col[inside]
    counts = np.bincount(flat, minlength=nx * nz)
    if np.any(counts == 0):
        raise ValueError("some output-grid cells contain no simulation-mesh centroid; the mesh is too coarse")
    sensitivity = (np.bincount(flat, weights=density[inside], minlength=nx * nz) / counts).reshape(nz, nx)

    threshold = 0.5 * (sensitivity[-1, nx // 2 - 1] + sensitivity[-1, nx // 2])
    return {
        "mask": sensitivity >= threshold,
        "log10_sensitivity": np.log10(sensitivity),
        "threshold": np.log10(threshold),
    }


def save_coverage(directory: str | Path, coverage: dict[str, np.ndarray]) -> Path:
    path = Path(directory) / COVERAGE_FILE
    np.savez_compressed(path, rule=np.asarray(RULE), **coverage)
    return path


def load_coverage(directory: str | Path) -> np.ndarray:
    """The boolean ``(nz, nx)`` coverage mask stored next to a dataset's shards."""

    path = Path(directory) / COVERAGE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; create it with `python make_coverage.py {directory}`")
    with np.load(path) as stored:
        return stored["mask"].astype(bool)
