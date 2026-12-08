"""2.5D terrain: far-field (Robin) boundaries on the auxiliary discretizations.

Ported from AD-TLERT 0.3.0 (commit fa4604c). Before the fix the terrain-strip
auxiliary meshes used natural (zero-flux) side and bottom boundaries, which put
terrain resistances 21% median / 111% max off a converged pyGIMLi reference.
Flat-surface results are unaffected.
"""

import os

os.environ["DEEPERT_ENABLE_FLOAT64"] = "1"  # the terrain path needs float64

import numpy as np
import pytest

from deepert.forward import ERTForward2p5D
from deepert.utils.dtypes import NP_FLOAT_DTYPE
from deepert.workflows.terrain import ParflowGrid, build_terrain_forward_case

pytestmark = pytest.mark.skipif(
    NP_FLOAT_DTYPE != np.float64,
    reason="deepert was imported in float32 before this module; run this file on its own",
)

# pyGIMLi 2.5D resistances on the same geometry: mesh split into triangles, H2-refined
# four times, P2, mixed boundaries on sides and bottom (changes < 0.001% from three
# refinements to four).
PYGIMLI_RESISTANCE = np.array([
    4.26766439, 3.95198411, 3.99265237, 3.66370965, 3.48685118, 3.48161683, 3.34060018, 3.46654309,
    3.85895105, 3.8671589, 3.84100885, 4.12777884, 4.45161498, 2.04656358, 1.867012, 1.6516644,
    1.55505673, 1.49635793, 1.49909607, 1.73017874, 1.86920691, 1.84917246, 2.07726744, 1.33462125,
    1.17418108, 1.05554191, 1.06517696, 1.18255479, 1.28844921, 1.39184747, 0.94527483, 0.88446819,
    0.947909, 1.04403999, 0.84695402,
])


def terrain_case():
    """AD-TLERT's ``quad_case(0.03)``: 30 x 12 terrain-following strips, 16-electrode Wenner."""

    nx, nz = 30, 12
    grid = ParflowGrid(dx=2.0, dy=1.0, dz_base=1.0, nx=nx, ny=1, nz=nz,
                       dz_scales=np.linspace(2.0, 0.5, nz))
    slope_x = np.full(nx, 0.03) + 0.05 * np.sin(np.arange(nx))
    rho = np.full((nz, nx), 100.0)
    rho[3:7, 10:18] = 30.0
    return build_terrain_forward_case(rho, grid, slope_x, y_index=0, n_electrodes=16)


@pytest.fixture(scope="module")
def forward_and_case():
    case = terrain_case()
    forward = ERTForward2p5D.from_mesh_survey(case.mesh, case.survey)
    yield forward, case
    forward.close()


def test_auxiliary_discretizations_have_robin_side_and_bottom_boundaries(forward_and_case):
    forward, _ = forward_and_case
    for discretization in (forward.primary_auxiliary_discretization, forward.primary_potential_discretization):
        surface = np.asarray(discretization.geometry_mesh.surface_edge_mask, dtype=bool)
        robin = np.asarray(discretization.boundary_geometries, dtype=float)
        assert np.all(robin[:, surface] == 0.0)
        assert np.all(np.abs(robin[:, ~surface]).max(axis=0) > 0.0)


def test_terrain_resistance_matches_pygimli(forward_and_case):
    forward, case = forward_and_case
    sigma = 1.0 / np.asarray(case.resistivity, dtype=float)
    resistance = np.asarray(forward.resistance(sigma), dtype=float)
    deviation = np.abs(resistance / PYGIMLI_RESISTANCE - 1.0)
    # After the fix: median 0.22%, max 1.25%. Before: median 21%, max 111%.
    assert np.median(deviation) < 0.005
    assert deviation.max() < 0.02
