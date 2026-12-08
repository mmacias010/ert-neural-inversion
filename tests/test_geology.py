from __future__ import annotations

from collections import Counter
import json

import numpy as np
import pytest

from deepert.dataset.geology import (
    ANOMALY_CLASSES,
    BACKGROUNDS,
    Anomaly,
    Fault,
    GeologyConfig,
    Layered,
    LayeredFaulted,
    SubsurfaceModel,
    Texture,
    normalize_points,
    regular_grid,
    sample_model,
)

# Covers the default depth of investigation (L/6) with margin below it.
GRID = regular_grid(200, 60, 0.25)
NO_TEXTURE = GeologyConfig(texture_std=0.0)


def _anomaly(shape: str, *, size: float = 0.2, aspect: float = 2.0, angle: float = 0.0, apex: float = 0.0) -> Anomaly:
    return Anomaly(shape, 0.5, 0.1, size, aspect, angle, apex, contrast=0.1, log_rho=1.0)


# --- reproducibility and classes --------------------------------------------


def test_same_seed_gives_same_model() -> None:
    first, second = sample_model(7), sample_model(7)
    assert first == second
    np.testing.assert_array_equal(first.log10_resistivity(GRID), second.log10_resistivity(GRID))


def test_different_seeds_give_different_models() -> None:
    assert sample_model(1) != sample_model(2)


def test_forcing_the_drawn_class_returns_the_unforced_model() -> None:
    for seed in range(20):
        model = sample_model(seed)
        forced = sample_model(seed, background=model.background.kind, anomalies=model.anomaly_class)
        assert forced == model


def test_disabling_texture_changes_nothing_else() -> None:
    for seed in range(20):
        textured, plain = sample_model(seed), sample_model(seed, NO_TEXTURE)
        assert plain.texture is None
        assert plain.background == textured.background
        assert plain.anomalies == textured.anomalies


def test_unknown_class_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown class"):
        sample_model(0, background="folded")


@pytest.mark.parametrize("anomalies", ANOMALY_CLASSES)
@pytest.mark.parametrize("background", BACKGROUNDS)
def test_every_class_combination_evaluates(background: str, anomalies: str) -> None:
    for seed in range(5):
        model = sample_model(seed, background=background, anomalies=anomalies)
        assert model.background.kind == background
        assert model.anomaly_class == anomalies
        rho = model.resistivity(GRID)
        assert rho.shape == (GRID.shape[0],)
        assert np.all(np.isfinite(rho)) and np.all(rho > 0.0)


def test_default_classes_are_balanced() -> None:
    models = [sample_model(seed) for seed in range(1500)]
    backgrounds = Counter(model.background.kind for model in models)
    anomaly_classes = Counter(model.anomaly_class for model in models)
    for name in BACKGROUNDS:
        assert 400 < backgrounds[name] < 600          # expected 500
    for name in ANOMALY_CLASSES:
        assert 230 < anomaly_classes[name] < 370      # expected 300


def test_zero_weight_removes_a_class() -> None:
    config = GeologyConfig(background_weights=(1.0, 0.0, 1.0), anomaly_weights=(1.0, 1.0, 0.0, 1.0, 1.0))
    models = [sample_model(seed, config) for seed in range(300)]
    assert "faulted" not in {model.background.kind for model in models}
    assert "triangle" not in {model.anomaly_class for model in models}
    shapes = {anomaly.shape for model in models for anomaly in model.anomalies}
    assert shapes == {"rectangle", "triangle", "ellipse"}  # mixed sets still draw every shape


# --- sampled ranges ----------------------------------------------------------


def test_background_values_respect_range_and_minimum_contrast() -> None:
    low, high = np.log10(NO_TEXTURE.rho_range)
    min_step = np.log10(NO_TEXTURE.min_contrast)
    for seed in range(300):
        model = sample_model(seed, NO_TEXTURE, anomalies="none")
        values = model.log10_resistivity(GRID)
        assert low <= values.min() and values.max() <= high

        background = model.background
        sequence = background.layers.log_rho if background.kind == "layered_faulted" else background.log_rho
        assert np.all(np.abs(np.diff(sequence)) >= min_step)


def test_layer_geometry_is_within_range() -> None:
    config = NO_TEXTURE
    for seed in range(300):
        background = sample_model(seed, config, background="layered").background
        assert config.n_layers[0] <= len(background.log_rho) <= config.n_layers[1]
        assert len(background.depths) == len(background.log_rho) - 1
        depths = np.asarray(background.depths) / config.doi
        assert np.all(depths >= config.interface_depth[0]) and np.all(depths <= config.interface_depth[1])
        assert np.all(np.diff(depths) >= config.min_layer_thickness - 1e-12)
        assert abs(np.degrees(background.dip)) <= config.layer_dip_deg[1]


def test_fault_parameters_are_within_range() -> None:
    config = NO_TEXTURE
    for seed in range(300):
        background = sample_model(seed, config, background="layered_faulted").background
        assert config.n_faults[0] <= len(background.faults) <= config.n_faults[1]
        for fault, throw in zip(background.faults, background.throws):
            assert config.fault_position[0] <= fault.x0 <= config.fault_position[1]
            assert config.fault_dip_deg[0] <= np.degrees(fault.dip) <= config.fault_dip_deg[1]
            assert config.fault_throw[0] <= abs(throw) / config.doi <= config.fault_throw[1]


def test_anomalies_are_within_range_and_scaled_from_their_host() -> None:
    config = NO_TEXTURE
    for seed in range(300):
        model = sample_model(seed, config)
        for anomaly in model.anomalies:
            assert config.anomaly_x[0] <= anomaly.x <= config.anomaly_x[1]
            # Drawn in range, then moved down only if needed to bury the body.
            assert anomaly.z / config.doi >= config.anomaly_depth[0]
            assert anomaly.top >= config.anomaly_min_top - 1e-12
            assert (anomaly.z / config.doi <= config.anomaly_depth[1]
                    or anomaly.top == pytest.approx(config.anomaly_min_top))
            assert config.anomaly_size[0] <= anomaly.size <= config.anomaly_size[1]
            assert config.anomaly_aspect[0] <= anomaly.aspect <= config.anomaly_aspect[1]
            conductive = config.conductive_contrast[0] <= anomaly.contrast <= config.conductive_contrast[1]
            resistive = config.resistive_contrast[0] <= anomaly.contrast <= config.resistive_contrast[1]
            assert conductive or resistive

            host = model.background.log10_resistivity(np.array([anomaly.x]), np.array([anomaly.z]))[0]
            assert anomaly.log_rho == pytest.approx(host + np.log10(anomaly.contrast))
            centre = model.log10_resistivity(np.array([[anomaly.x, anomaly.z]]))[0]
            assert centre == pytest.approx(anomaly.log_rho)


def test_mixed_anomalies_do_not_overlap() -> None:
    for seed in range(300):
        model = sample_model(seed, anomalies="mixed")
        assert 2 <= len(model.anomalies) <= 3
        for index, first in enumerate(model.anomalies):
            for second in model.anomalies[index + 1:]:
                assert not first.overlaps(second)
        inside = np.stack([anomaly.contains(GRID[:, 0], GRID[:, 1]) for anomaly in model.anomalies])
        assert inside.sum(axis=0).max() <= 1


# --- geometry ----------------------------------------------------------------


def test_layers_are_parallel_and_dip_as_drawn() -> None:
    dip = np.radians(10.0)
    layers = Layered(depths=(0.05, 0.1), dip=dip, log_rho=(1.0, 2.0, 3.0))
    for x in (0.0, 0.5, 1.0):
        for depth, below in ((0.05, 2.0), (0.1, 3.0)):
            interface = depth + (x - 0.5) * np.tan(dip)
            values = layers.log10_resistivity(np.array([x, x]), np.array([interface - 1e-6, interface + 1e-6]))
            assert values[1] == below and values[0] == below - 1.0


def test_hanging_wall_is_above_the_fault_plane() -> None:
    # Dips 45 degrees toward -x through (0.5, 0.1), so it passes through (0.4, 0.2).
    fault = Fault(x0=0.5, z0=0.1, dip=np.radians(45.0), direction=-1)
    assert fault.hanging_wall(np.array([0.4]), np.array([0.19]))[0]
    assert not fault.hanging_wall(np.array([0.4]), np.array([0.21]))[0]


def test_vertical_fault_hanging_wall_follows_direction() -> None:
    fault = Fault(x0=0.5, z0=0.1, dip=np.radians(90.0), direction=1)
    assert fault.hanging_wall(np.array([0.6, 0.4]), np.array([0.1, 0.1])).tolist() == [True, False]


def test_normal_fault_drops_the_hanging_wall_by_its_throw() -> None:
    layers = Layered(depths=(0.1,), dip=0.0, log_rho=(1.0, 2.0))
    fault = Fault(x0=0.5, z0=0.0, dip=np.radians(60.0), direction=1)   # hanging wall on the +x side
    model = LayeredFaulted(layers, (fault,), (0.04,))
    x = np.array([0.2, 0.2, 0.9, 0.9])
    z = np.array([0.09, 0.11, 0.13, 0.15])                              # interface at 0.1 left, 0.14 right
    assert model.log10_resistivity(x, z).tolist() == [1.0, 2.0, 1.0, 2.0]


def test_reverse_fault_raises_the_hanging_wall() -> None:
    layers = Layered(depths=(0.1,), dip=0.0, log_rho=(1.0, 2.0))
    fault = Fault(x0=0.5, z0=0.0, dip=np.radians(60.0), direction=1)
    model = LayeredFaulted(layers, (fault,), (-0.04,))
    assert model.log10_resistivity(np.array([0.9, 0.9]), np.array([0.05, 0.07])).tolist() == [1.0, 2.0]


def test_younger_fault_offsets_the_older_one() -> None:
    # A vertical older fault at x = 0.5 drops +x by 0.04; a younger flat-lying
    # one (vertical too, at x = 0.7) drops +x by another 0.03.
    layers = Layered(depths=(0.1,), dip=0.0, log_rho=(1.0, 2.0))
    older = Fault(x0=0.5, z0=0.0, dip=np.radians(90.0), direction=1)
    younger = Fault(x0=0.7, z0=0.0, dip=np.radians(90.0), direction=1)
    model = LayeredFaulted(layers, (older, younger), (0.04, 0.03))
    x = np.array([0.3, 0.3, 0.6, 0.6, 0.9, 0.9])
    z = np.array([0.099, 0.101, 0.139, 0.141, 0.169, 0.171])            # interface at 0.10, 0.14, 0.17
    assert model.log10_resistivity(x, z).tolist() == [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "shape, fraction_of_box",
    [("rectangle", 1.0), ("ellipse", np.pi / 4.0), ("triangle", 0.5)],
)
def test_shape_areas(shape: str, fraction_of_box: float) -> None:
    # Rotated and with an off-centre apex, to exercise the general case.
    anomaly = _anomaly(shape, size=0.2, aspect=2.0, angle=0.7, apex=0.3)
    side = np.linspace(-0.15, 0.15, 1201)
    xx, zz = np.meshgrid(anomaly.x + side, anomaly.z + side)
    cell_area = (side[1] - side[0]) ** 2
    area = anomaly.contains(xx.ravel(), zz.ravel()).sum() * cell_area
    box = anomaly.size * anomaly.size / anomaly.aspect
    assert area == pytest.approx(fraction_of_box * box, rel=0.01)


def test_rectangle_extent_and_rotation() -> None:
    flat = _anomaly("rectangle", size=0.2, aspect=2.0)                  # 0.2 wide, 0.1 tall
    assert flat.contains(np.array([0.59, 0.61, 0.5, 0.5]), np.array([0.1, 0.1, 0.149, 0.151])).tolist() == [
        True, False, True, False,
    ]
    upright = _anomaly("rectangle", size=0.2, aspect=2.0, angle=np.pi / 2.0)
    assert upright.contains(np.array([0.5, 0.59]), np.array([0.19, 0.1])).tolist() == [True, False]


@pytest.mark.parametrize("shape", ["rectangle", "ellipse", "triangle"])
def test_top_is_the_shallowest_point_of_the_body(shape: str) -> None:
    side = np.linspace(-0.15, 0.15, 1501)
    for angle in (0.0, 0.4, 1.2, 2.0, 2.9):
        anomaly = _anomaly(shape, size=0.2, aspect=2.0, angle=angle, apex=0.35)
        xx, zz = np.meshgrid(anomaly.x + side, anomaly.z + side)
        inside = anomaly.contains(xx.ravel(), zz.ravel())
        assert zz.ravel()[inside].min() == pytest.approx(anomaly.top, abs=2 * (side[1] - side[0]))


def test_anomalies_are_buried() -> None:
    for seed in range(300):
        model = sample_model(seed)
        shallow = GRID[GRID[:, 1] < GeologyConfig().anomaly_min_top]
        for anomaly in model.anomalies:
            assert not anomaly.contains(shallow[:, 0], shallow[:, 1]).any()


def test_enclosing_radius_contains_every_shape() -> None:
    for shape in ("rectangle", "ellipse", "triangle"):
        anomaly = _anomaly(shape, size=0.2, aspect=1.5, angle=1.1, apex=-0.5)
        inside = anomaly.contains(GRID[:, 0], GRID[:, 1])
        distance = np.hypot(GRID[inside, 0] - anomaly.x, GRID[inside, 1] - anomaly.z)
        assert inside.any() and distance.max() <= anomaly.radius


# --- texture, serialization, coordinates --------------------------------------


def test_texture_has_the_configured_spread() -> None:
    # One realization's mean over a finite window fluctuates by about
    # std * sqrt(2 pi length^2 / area) = 0.025 here, so test across seeds.
    fields = [Texture(seed=seed, std=0.1, length=0.05)(GRID[:, 0], GRID[:, 1]) for seed in range(20)]
    assert 0.08 < np.mean([field.std() for field in fields]) < 0.12
    assert abs(np.mean([field.mean() for field in fields])) < 0.03


def test_texture_is_reproducible_and_seed_dependent() -> None:
    texture = Texture(seed=3, std=0.1, length=0.05)
    np.testing.assert_array_equal(texture(GRID[:, 0], GRID[:, 1]), texture(GRID[:, 0], GRID[:, 1]))
    assert not np.allclose(texture(GRID[:, 0], GRID[:, 1]), Texture(4, 0.1, 0.05)(GRID[:, 0], GRID[:, 1]))


def test_parameters_round_trip_through_json() -> None:
    for seed in range(60):
        model = sample_model(seed)
        rebuilt = SubsurfaceModel.from_dict(json.loads(json.dumps(model.to_dict())))
        assert rebuilt == model
        np.testing.assert_array_equal(rebuilt.log10_resistivity(GRID), model.log10_resistivity(GRID))


def test_regular_grid_rows_run_from_the_surface_down() -> None:
    depth = regular_grid(4, 3, 0.3)[:, 1].reshape(3, 4)
    np.testing.assert_allclose(depth[:, 0], [0.05, 0.15, 0.25])
    assert np.all(depth == depth[:, :1])


def test_normalize_points_maps_the_line_to_unit_length() -> None:
    points = normalize_points(np.array([[2.5, 0.0], [122.5, -20.0]]), line_start=2.5, line_length=120.0)
    np.testing.assert_allclose(points, [[0.0, 0.0], [1.0, 20.0 / 120.0]])
