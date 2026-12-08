"""Exact adjoint gradient (``gradient="vjp"``) used by ``fit_inr``."""

import numpy as np

from deepert.inr import build_mesh, build_network, build_survey, fit_inr, normalized_coords, seed_networks
from deepert.inversion.core import ParameterizedERTForward2p5D


def _forward():
    mesh = build_mesh(nx=12, nz=6)
    survey = build_survey(n_elec=8, x0=2.5, spacing=7.0)
    forward = ParameterizedERTForward2p5D.from_mesh_survey(
        mesh,
        survey,
        np.arange(int(mesh.cell_count), dtype=np.int32),
        background_mode="pygimli_prolongation",
    )
    return mesh, forward


def _models(cell_count):
    rng = np.random.default_rng(0)
    first = np.log(100.0) + 0.3 * rng.standard_normal(cell_count)
    second = np.log(30.0) + 0.8 * rng.standard_normal(cell_count)
    return first, second


def test_forward_and_vjp_matches_forward_and_finite_differences():
    _, forward = _forward()
    try:
        model, other = _models(forward.cell_count)
        observed = forward.forward(other) + 0.01
        std = 0.02

        def cotangent(predicted):
            return (predicted - observed) / std**2

        def objective(log_model):
            return 0.5 * np.sum(((forward.forward(log_model) - observed) / std) ** 2)

        predicted, gradient = forward.forward_and_vjp(model, cotangent)
        np.testing.assert_allclose(predicted, forward.forward(model), rtol=0.0, atol=1e-6)

        directions = np.random.default_rng(1).standard_normal((5, model.size))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        eps = 2e-2
        finite = np.array(
            [(objective(model + eps * d) - objective(model - eps * d)) / (2 * eps) for d in directions]
        )
        analytic = directions @ gradient
        assert np.linalg.norm(analytic - finite) / np.linalg.norm(finite) < 5e-3
    finally:
        forward.close()


def test_reused_factorization_never_goes_stale():
    """Alternating models must give the same gradients as a fresh operator."""

    _, forward = _forward()
    _, reference = _forward()
    try:
        first, second = _models(forward.cell_count)
        weights = np.linspace(-1.0, 1.0, forward.survey.measurement_count)
        for model in (first, second, first):
            _, gradient = forward.forward_and_vjp(model, lambda predicted: weights)
            reference.forward_operator._cudss_state.clear()
            _, expected = reference.forward_and_vjp(model, lambda predicted: weights)
            np.testing.assert_array_equal(gradient, expected)
    finally:
        forward.close()
        reference.close()


def test_fit_inr_vjp_option_runs_and_default_is_jacobian():
    mesh, forward = _forward()
    try:
        _, coords = normalized_coords(mesh)
        model, _ = _models(forward.cell_count)
        observed = forward.forward(model)
        results = {}
        for gradient in ("jacobian", "vjp"):
            seed_networks(0)
            net = build_network("relu", log_rho_mean=float(np.mean(model)))
            results[gradient] = fit_inr(forward, net, coords, observed, 0.02, n_iters=5, gradient=gradient)
            assert np.all(np.isfinite(results[gradient]["chi2_history"]))
            assert results[gradient]["gradient"] == gradient
        # Same starting network, so iteration 0 sees the same prediction
        # (up to float32 rounding between the two solve paths).
        np.testing.assert_allclose(
            results["jacobian"]["chi2_history"][0], results["vjp"]["chi2_history"][0], rtol=1e-5
        )

        seed_networks(0)
        net = build_network("relu", log_rho_mean=float(np.mean(model)))
        assert fit_inr(forward, net, coords, observed, 0.02, n_iters=1)["gradient"] == "jacobian"
    finally:
        forward.close()
