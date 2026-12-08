"""Simulate clean apparent resistivity for sampled models and write dataset shards.

One shard is a compressed ``.npz`` holding a contiguous block of samples. Each
sample's seed is its global index, so any sample can be regenerated from the
seed and the configuration stored alongside it, and a shard that already
exists is skipped -- a resubmitted job picks up where the last one stopped.

Noise is not added here: the specification keeps files clean and adds noise
when loading, so the noise level stays a training choice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

import numpy as np

from deepert.dataset.acquisition import line_mesh, line_survey
from deepert.dataset.geology import GeologyConfig, normalize_points, regular_grid, sample_model
from deepert.forward import ERTForward2p5D


@dataclass(frozen=True)
class FlatLineSetup:
    """Survey, simulation mesh and output grid for a flat, fixed-survey group (C1)."""

    name: str = "c1"
    n_electrodes: int = 48
    spacing: float = 2.0                      # metres
    arrays: tuple[str, ...] = ("wenner", "dipole-dipole")
    cells_per_spacing: int = 4                # simulation mesh, horizontal
    cell_depth: float = 0.5                   # simulation mesh, vertical, metres
    core_depth_factor: float = 1.5            # fine mesh down to this many DOIs
    padding: float = 200.0                    # metres beyond the line ends and the core
    subcell_level: int = 4                    # each cell averaged over level**2 sub-triangles
    grid: tuple[int, int] = (128, 32)         # output grid (nx, nz), down to the DOI

    @property
    def line_length(self) -> float:
        return self.spacing * (self.n_electrodes - 1)


class Simulator:
    """Builds the survey, mesh and forward operator once, then simulates many samples."""

    def __init__(self, setup: FlatLineSetup, config: GeologyConfig) -> None:
        self.setup = setup
        self.config = config
        self.survey, self.array_labels = line_survey(setup.n_electrodes, setup.spacing, setup.arrays)

        core_depth = setup.core_depth_factor * config.doi * setup.line_length
        core_depth = setup.cell_depth * np.ceil(core_depth / setup.cell_depth)   # whole cells
        self.mesh = line_mesh(
            setup.n_electrodes,
            setup.spacing,
            cells_per_spacing=setup.cells_per_spacing,
            core_depth=float(core_depth),
            cell_depth=setup.cell_depth,
            padding=setup.padding,
        )
        self.forward = ERTForward2p5D.from_mesh_survey(self.mesh, self.survey, linear_solver_backend="scipy")

        corners = np.asarray(self.mesh.nodes, dtype=float)[np.asarray(self.mesh.cells)]
        points = np.einsum("sk,ckd->csd", subcell_barycentric(setup.subcell_level), corners).reshape(-1, 2)
        self.subcell_points = normalize_points(points, line_start=0.0, line_length=setup.line_length)
        self.grid_points = regular_grid(setup.grid[0], setup.grid[1], config.doi)

    def cell_log10_resistivity(self, model) -> np.ndarray:
        """log10 resistivity per mesh cell, averaged over the cell's area.

        Sampling only the cell centre puts a boundary that crosses a cell on one
        side or the other depending on the mesh, so two meshes simulate two
        different models; near an electrode that alone changed some apparent
        resistivities by ~10%. Averaging makes a partly covered cell count partly.
        """

        values = model.log10_resistivity(self.subcell_points)
        return values.reshape(self.mesh.cell_count, -1).mean(axis=1)

    def simulate(self, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
        """Return the output-grid label (log10 ohm-m), clean apparent resistivity, and parameters."""

        model = sample_model(seed, self.config)
        conductivity = 10.0 ** -self.cell_log10_resistivity(model)
        rhoa = np.asarray(self.forward.apparent_resistivity_values(conductivity), dtype=float)
        nx, nz = self.setup.grid
        label = model.log10_resistivity(self.grid_points).reshape(nz, nx)
        return label, rhoa, model.to_dict()

    def write_shard(self, path: str | Path, seeds: range) -> Path:
        """Simulate ``seeds`` and save them; written under a temporary name, then renamed."""

        path = Path(path)
        labels, rhoa, params = [], [], []
        for seed in seeds:
            label, data, parameters = self.simulate(seed)
            labels.append(label)
            rhoa.append(data)
            params.append(parameters)

        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.stem + ".partial.npz")
        np.savez_compressed(
            partial,
            seeds=np.asarray(list(seeds), dtype=np.int64),
            label=np.asarray(labels, dtype=np.float32),
            rhoa=np.asarray(rhoa, dtype=np.float32),
            params=np.asarray(json.dumps(params)),
            electrodes=np.asarray(self.survey.electrode_positions, dtype=float),
            abmn=np.asarray(self.survey.measurements, dtype=np.int32),
            array=self.array_labels,
            geometric_factor=np.asarray(self.survey.geometric_factors(), dtype=float),
            setup=np.asarray(json.dumps(asdict(self.setup))),
            config=np.asarray(json.dumps(asdict(self.config))),
            mesh_cells=np.asarray(self.mesh.cell_count),
            solver_dtype=np.asarray(solver_dtype()),
        )
        os.replace(partial, path)
        return path


def solver_dtype() -> str:
    """Floating-point precision of the forward solve, fixed when deepert is first imported.

    float64 needs ``DEEPERT_ENABLE_FLOAT64=1`` in the environment before that import
    (``make_dataset.py`` sets it). Shards record it, because the C1 pilot ran in float32.
    """

    from deepert.utils.dtypes import NP_FLOAT_DTYPE

    return np.dtype(NP_FLOAT_DTYPE).name


def subcell_barycentric(level: int) -> np.ndarray:
    """Barycentric centroids of the ``level**2`` equal sub-triangles of a triangle, shape (level**2, 3)."""

    upward = [((i + 1 / 3) / level, (j + 1 / 3) / level) for i in range(level) for j in range(level - i)]
    downward = [((i + 2 / 3) / level, (j + 2 / 3) / level) for i in range(level - 1) for j in range(level - 1 - i)]
    weights = np.asarray(upward + downward)
    return np.column_stack([weights, 1.0 - weights.sum(axis=1)])


def shard_path(out_dir: str | Path, name: str, start: int, stop: int) -> Path:
    """File name for samples ``start`` to ``stop - 1``, sortable by start."""

    return Path(out_dir) / f"{name}_{start:07d}-{stop - 1:07d}.npz"


def load_shards(paths: list[str | Path]) -> dict[str, np.ndarray]:
    """Concatenate per-sample arrays from several shards; shared arrays come from the first."""

    if not paths:
        raise ValueError("no shard files given")
    per_sample = ("seeds", "label", "rhoa")
    loaded = [np.load(path) for path in sorted(map(Path, paths))]
    merged = {key: np.concatenate([shard[key] for shard in loaded]) for key in per_sample}
    merged["params"] = [item for shard in loaded for item in json.loads(str(shard["params"]))]
    for key in loaded[0].files:
        if key not in per_sample and key != "params":
            merged[key] = loaded[0][key]
    return merged
