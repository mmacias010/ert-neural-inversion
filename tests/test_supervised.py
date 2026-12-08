from __future__ import annotations

import numpy as np
import pytest
import torch

from deepert.dataset.acquisition import line_survey
from deepert.dataset.geology import GeologyConfig, sample_model
from deepert.supervised.data import (
    NOISE_LEVELS,
    Normalization,
    Survey,
    add_training_noise,
    fixed_noise,
    noisy_fixed,
    split_of,
    validation_levels,
)
from deepert.supervised.ersinvnet import ERSInvNet, ersinvnet_loss
from deepert.supervised.formats import ERSInvNetInput, pseudosection_matrix
from deepert.supervised.metrics import anomaly_metrics, anomaly_truth, evaluate, rmse, ssim


# --- split -------------------------------------------------------------------


def test_split_is_pinned() -> None:
    # The split must never change silently: results across data regenerations,
    # networks and size-study subsets are only comparable if it stays fixed.
    expected = [0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0]
    assert split_of(np.arange(30)).tolist() == expected


def test_every_block_of_ten_splits_exactly_8_1_1() -> None:
    counts = np.stack([np.bincount(split_of(np.arange(b * 10, b * 10 + 10)), minlength=3) for b in range(3000)])
    assert (counts == [8, 1, 1]).all()


def test_split_depends_only_on_the_seed() -> None:
    seeds = np.arange(5000)
    shuffled = np.random.default_rng(0).permutation(seeds)
    assert np.array_equal(split_of(shuffled), split_of(seeds)[shuffled])
    # A subset (e.g. the 10k of a 30k set) keeps its assignments.
    assert np.array_equal(split_of(seeds[:1000]), split_of(seeds)[:1000])


def test_split_is_not_periodic_in_the_seed() -> None:
    split = split_of(np.arange(30000))
    by_residue = np.stack([np.bincount(split[r::10], minlength=3) for r in range(10)])
    assert (by_residue[:, 2] > 200).all()          # every residue mod 10 reaches the test set


# --- noise -------------------------------------------------------------------


def test_fixed_noise_is_reproducible_and_level_scaled() -> None:
    seeds = np.arange(200)
    a = fixed_noise(seeds, 0.05, 1026)
    assert np.array_equal(a, fixed_noise(seeds[::-1], 0.05, 1026)[::-1])     # order-independent
    assert np.std(a - 1) == pytest.approx(0.05, rel=0.02)
    assert np.allclose(fixed_noise(seeds, 0.0, 10), 1.0)
    assert not np.allclose(fixed_noise(seeds, 0.03, 10) - 1, (fixed_noise(seeds, 0.01, 10) - 1) * 3)


def test_noisy_fixed_with_per_sample_levels() -> None:
    rhoa = np.full((50, 30), 100.0)
    seeds = np.arange(50)
    levels = validation_levels(seeds)
    noisy = noisy_fixed(rhoa, seeds, levels)
    assert set(np.unique(levels)) <= set(NOISE_LEVELS)
    for i in range(50):
        assert np.allclose(noisy[i], 100.0 * fixed_noise(seeds[i:i + 1], levels[i], 30)[0])


def test_training_noise_draws_every_level() -> None:
    generator = torch.Generator().manual_seed(0)
    rhoa = torch.full((5000, 400), 50.0)
    noisy = add_training_noise(rhoa, generator)
    spread = (noisy / 50.0 - 1).std(dim=1)
    for level in NOISE_LEVELS:
        assert (torch.abs(spread - level) < 0.15 * level + 1e-6).any()
    assert torch.equal(noisy[spread == 0], rhoa[spread == 0])
    assert (noisy > 0).all()


# --- normalization -----------------------------------------------------------


def test_normalization_maps_homogeneous_data_and_model_alike() -> None:
    norm = Normalization.from_labels(np.array([1.0, 2.0, 3.0]))
    assert norm.log_rhoa(np.array([100.0]))[0] == pytest.approx(norm.label(2.0))
    assert norm.to_log10(norm.label(2.7)) == pytest.approx(2.7)
    assert float(norm.log_rhoa(torch.tensor([100.0]))[0]) == pytest.approx(norm.label(2.0))


# --- input format ------------------------------------------------------------


def _c1_survey() -> Survey:
    survey, labels = line_survey(48, 2.0)
    return Survey(np.asarray(survey.electrode_positions), np.asarray(survey.measurements, dtype=np.int64),
                  labels, np.asarray(survey.geometric_factors()))


def test_pseudosection_rows_are_interpolation_weights() -> None:
    survey = _c1_survey()
    for array in ("wenner", "dipole-dipole"):
        matrix = pseudosection_matrix(survey, array, (128, 32))
        assert np.allclose(matrix.sum(axis=1), 1.0)                       # constant data -> constant image
        assert (matrix[:, survey.array != array] == 0).all()             # only its own measurements
        assert matrix.min() >= 0


def test_ersinvnet_shapes_and_loss() -> None:
    survey = _c1_survey()
    fmt = ERSInvNetInput(survey, (128, 32))
    x = fmt(torch.zeros(2, 1026))
    assert x.shape == (2, 3, 32, 128)
    assert torch.allclose(x[0, 2, :, 0], torch.linspace(0, 1, 32))
    net = ERSInvNet(base=8)
    pred = net(x)
    assert pred.shape == (2, 1, 32, 128)
    target = torch.zeros_like(pred)
    assert float(ersinvnet_loss(target, target)) == 0.0
    # Depth weighting: the same error counts more at depth.
    shallow, deep = target.clone(), target.clone()
    shallow[..., 0, :], deep[..., -1, :] = 1.0, 1.0
    assert float(ersinvnet_loss(deep, target, alpha=0)) > float(ersinvnet_loss(shallow, target, alpha=0))


# --- metrics -----------------------------------------------------------------


def test_metrics_perfect_and_masked() -> None:
    rng = np.random.default_rng(0)
    true = rng.normal(2.0, 0.5, size=(3, 32, 128))
    assert np.allclose(rmse(true, true), 0) and np.allclose(ssim(true, true), 1)
    pred = true.copy()
    pred[:, -1, :] += 1.0                       # error only in the bottom row
    mask = np.ones((32, 128), dtype=bool)
    mask[-1] = False
    assert np.allclose(rmse(pred, true, mask), 0)
    assert np.allclose(rmse(pred, true), np.sqrt(1 / 32))


def test_anomaly_metrics_on_the_true_model() -> None:
    config = GeologyConfig()
    params = [sample_model(seed, config, anomalies=kind).to_dict()
              for seed, kind in ((1, "rectangle"), (2, "mixed"), (3, "none"))]
    truth = anomaly_truth(params, (128, 32), config.doi)
    true = np.stack([truth.background[i] + sum(
        b * c for b, c in zip(truth.bodies[i], truth.log_contrast[i])) for i in range(3)])
    # Exact for bodies sitting on a uniform background; the texture makes the
    # true body value differ slightly from background + log contrast.
    result = anomaly_metrics(true, truth, None, config.doi)
    assert np.allclose(result["iou"][:2], 1.0) and np.allclose(result["centroid_error"][:2], 0.0)
    assert np.allclose(result["magnitude"][:2], 1.0)
    assert np.isnan(result["iou"][2])
    # Background only: nothing recovered.
    flat = anomaly_metrics(truth.background, truth, None, config.doi)
    assert np.allclose(flat["iou"][:2], 0.0) and np.allclose(flat["magnitude"][:2], 0.0)
    # A false anomaly far from every body's window leaves the body scores alone.
    far = true.copy()
    outside = ~np.any(truth.windows[0], axis=0)
    far[0][outside] += 3.0 * np.sign(truth.log_contrast[0][0])
    assert anomaly_metrics(far, truth, None, config.doi)["iou"][0] == pytest.approx(1.0)
    keys = evaluate(true, true, np.ones((32, 128), bool), truth, config.doi).keys()
    assert {"rmse_all", "rmse_covered", "iou_covered", "ssim_all"} <= set(keys)
