from __future__ import annotations

import numpy as np
import pytest

from deepert.dataset.acquisition import dipole_dipole, graded_axis, line_mesh, line_survey, wenner_alpha
from deepert.dataset.generate import FlatLineSetup, Simulator, load_shards, shard_path, subcell_barycentric
from deepert.dataset.geology import GeologyConfig, Layered, SubsurfaceModel
from deepert.forward import ERTForward2p5D

# Small enough that a forward solve takes a fraction of a second.
SMALL = FlatLineSetup(name="test", n_electrodes=12, spacing=2.0, cells_per_spacing=2,
                      cell_depth=1.0, padding=40.0, grid=(16, 8))


def test_measurement_counts_for_the_c1_line() -> None:
    assert len(wenner_alpha(48)) == 360                 # a = 1..15
    assert len(dipole_dipole(48)) == 666                # a = 1..3, n = 1..6
    survey, labels = line_survey(48, 2.0)
    assert survey.measurement_count == 1026
    assert (labels == "wenner").sum() == 360


@pytest.mark.parametrize("rows", [wenner_alpha(20), dipole_dipole(20)])
def test_measurements_use_four_distinct_electrodes_on_the_line(rows: np.ndarray) -> None:
    assert rows.min() >= 0 and rows.max() < 20
    assert all(len(set(row)) == 4 for row in rows.tolist())


def test_wenner_geometric_factor_is_two_pi_a() -> None:
    survey, labels = line_survey(12, 2.0, arrays=("wenner",))
    rows = np.asarray(survey.measurements)
    a = 2.0 * (rows[:, 2] - rows[:, 0])                 # A-M distance in metres
    np.testing.assert_allclose(np.abs(np.asarray(survey.geometric_factors())), 2.0 * np.pi * a)


def test_graded_axis_is_uniform_then_grows() -> None:
    nodes = graded_axis(10.0, 0.5, padding=20.0, growth=1.3)
    steps = np.diff(nodes)
    np.testing.assert_allclose(steps[:20], 0.5)
    assert np.all(np.diff(steps[20:]) > 0) and nodes[-1] >= 30.0
    with pytest.raises(ValueError, match="whole number"):
        graded_axis(10.0, 0.3, padding=1.0)


def test_line_mesh_puts_every_electrode_on_a_surface_node() -> None:
    mesh = line_mesh(12, 2.0, cells_per_spacing=2, core_depth=6.0, cell_depth=1.0, padding=40.0)
    nodes = np.asarray(mesh.nodes)
    for x in 2.0 * np.arange(12):
        assert np.any(np.isclose(nodes[:, 0], x) & np.isclose(nodes[:, 1], 0.0))
    assert nodes[:, 0].min() <= -40.0 and nodes[:, 0].max() >= 22.0 + 40.0
    assert nodes[:, 1].min() <= -46.0 and nodes[:, 1].max() == 0.0


def test_homogeneous_ground_returns_its_own_resistivity() -> None:
    survey, _ = line_survey(12, 2.0)
    mesh = line_mesh(12, 2.0, cells_per_spacing=2, core_depth=6.0, cell_depth=1.0, padding=40.0)
    forward = ERTForward2p5D.from_mesh_survey(mesh, survey, linear_solver_backend="scipy")
    rhoa = np.asarray(forward.apparent_resistivity_values(np.full(mesh.cell_count, 1.0 / 250.0)), dtype=float)
    np.testing.assert_allclose(rhoa, 250.0, rtol=0.01)


@pytest.mark.parametrize("level", [1, 2, 4])
def test_subcell_points_partition_the_triangle(level: int) -> None:
    weights = subcell_barycentric(level)
    assert weights.shape == (level**2, 3)
    assert np.all(weights > 0.0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    np.testing.assert_allclose(weights.mean(axis=0), 1.0 / 3.0)   # equal areas, so they average to the centroid


def test_cells_cut_by_a_boundary_take_the_area_weighted_value() -> None:
    simulator = Simulator(SMALL, GeologyConfig())
    # An interface halfway down the 1 m top row: each top-row triangle is 3/4 on one side.
    model = SubsurfaceModel(Layered((0.5 / SMALL.line_length,), 0.0, (1.0, 3.0)), "none")
    values = simulator.cell_log10_resistivity(model)
    centres = np.asarray(simulator.mesh.nodes)[np.asarray(simulator.mesh.cells)].mean(axis=1)
    top_row = values[centres[:, 1] > -1.0]
    assert set(np.round(top_row, 9)) == {1.5, 2.5}
    np.testing.assert_allclose(values[centres[:, 1] < -1.0], 3.0)


def test_shards_round_trip_and_regenerate(tmp_path) -> None:
    simulator = Simulator(SMALL, GeologyConfig())
    first = simulator.write_shard(shard_path(tmp_path, SMALL.name, 0, 2), range(0, 2))
    second = simulator.write_shard(shard_path(tmp_path, SMALL.name, 2, 3), range(2, 3))
    assert first.name == "test_0000000-0000001.npz" and not list(tmp_path.glob("*.partial.npz"))

    data = load_shards([second, first])                 # order of the list does not matter
    assert data["seeds"].tolist() == [0, 1, 2]
    assert data["label"].shape == (3, 8, 16)
    assert data["rhoa"].shape == (3, simulator.survey.measurement_count)
    assert np.all(np.isfinite(data["rhoa"]))

    # The stored parameters rebuild the label exactly, and the seed reproduces the data.
    rebuilt = SubsurfaceModel.from_dict(data["params"][1]).log10_resistivity(simulator.grid_points)
    np.testing.assert_allclose(rebuilt.reshape(8, 16), data["label"][1], rtol=1e-6)
    label, rhoa, _ = simulator.simulate(1)
    np.testing.assert_allclose(rhoa, data["rhoa"][1], rtol=1e-6)
