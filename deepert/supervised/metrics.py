"""Image metrics for predicted log10 resistivity on the output grid.

Every metric takes ``(pred, true)`` of shape ``(n, nz, nx)`` in log10 ohm-m and
an optional boolean ``mask`` of shape ``(nz, nx)`` (the survey's coverage mask)
or ``(n, nz, nx)``. With a mask, only those cells count; :func:`evaluate`
reports every metric both unmasked (``all``) and masked (``covered``). Each
metric returns one value per sample, so results can be grouped by class and
noise level afterwards.

Anomaly metrics compare, body by body, the region where the prediction departs
from the *true* background with the true body. They use the true background on
purpose: they measure how well a body's shape, position and strength are
recovered, separately from errors in the background itself (which log-RMSE and
SSIM already measure). Each body is scored inside its own window: the cells
within twice its enclosing radius of its centre, minus the cells of other
bodies. Without the window, background errors anywhere in the section (smeared
layer boundaries, texture the network does not reproduce) counted as predicted
anomaly: in the first ERSInvNet run 58% of "predicted anomalous" cells lay
outside every body, which made IoU and centroid error measure the background.
Values are averaged over a sample's bodies, and are NaN for samples without
anomalies.

* ``iou``: inside the window, a cell counts as predicted anomalous if it departs
  from the true background in the body's direction (conductive or resistive) by
  more than half the body's log contrast. Intersection over union with the body.
* ``centroid_error``: distance between the centroids of the body and of its
  predicted region, in units of line length. NaN if nothing was predicted.
* ``magnitude``: recovered fraction of the log contrast inside the body
  (1 = full strength, 0 = background only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from deepert.dataset.geology import SubsurfaceModel, regular_grid

# SSIM on log10 resistivity uses a fixed dynamic range: the background
# resistivity range of the dataset, log10(2000 / 10). Per-image ranges would
# make scores depend on each image's own contrast.
SSIM_DATA_RANGE = float(np.log10(2000.0 / 10.0))


def _weights(mask, shape) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    return np.broadcast_to(np.asarray(mask, dtype=bool), shape)


def _masked_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    count = weights.sum(axis=(1, 2))
    total = np.where(weights, values, 0.0).sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def rmse(pred: np.ndarray, true: np.ndarray, mask=None) -> np.ndarray:
    """Root-mean-square error in log10 units, per sample."""

    error = (np.asarray(pred, float) - np.asarray(true, float)) ** 2
    return np.sqrt(_masked_mean(error, _weights(mask, error.shape)))


def mae(pred: np.ndarray, true: np.ndarray, mask=None) -> np.ndarray:
    """Mean absolute error in log10 units, per sample."""

    error = np.abs(np.asarray(pred, float) - np.asarray(true, float))
    return _masked_mean(error, _weights(mask, error.shape))


def ssim(pred: np.ndarray, true: np.ndarray, mask=None, data_range: float = SSIM_DATA_RANGE) -> np.ndarray:
    """Structural similarity (Gaussian window, sigma 1.5), mean of the SSIM map over the mask."""

    pred = np.asarray(pred, float)
    true = np.asarray(true, float)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    def blur(images):
        return gaussian_filter(images, sigma=(0, 1.5, 1.5), mode="reflect", truncate=3.5)

    mu_p, mu_t = blur(pred), blur(true)
    var_p = blur(pred * pred) - mu_p**2
    var_t = blur(true * true) - mu_t**2
    cov = blur(pred * true) - mu_p * mu_t
    ssim_map = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / ((mu_p**2 + mu_t**2 + c1) * (var_p + var_t + c2))
    return _masked_mean(ssim_map, _weights(mask, ssim_map.shape))


# --- anomaly metrics ---------------------------------------------------------


@dataclass
class AnomalyTruth:
    """Per-sample ground truth needed by the anomaly metrics, from stored parameters."""

    background: np.ndarray        # (n, nz, nx) log10 rho without the bodies
    bodies: list                  # per sample: list of (nz, nx) boolean masks
    log_contrast: list            # per sample: list of log10(contrast), signed
    windows: list                 # per sample: list of (nz, nx) boolean scoring windows


WINDOW_RADII = 2.0                # scoring window: this many enclosing radii around a body's centre


def anomaly_truth(params: list, grid: tuple[int, int], doi: float) -> AnomalyTruth:
    """Rebuild each sample's background, body masks and scoring windows on the output grid."""

    nx, nz = grid
    points = regular_grid(nx, nz, doi)
    backgrounds, bodies, contrasts, windows = [], [], [], []
    for item in params:
        model = SubsurfaceModel.from_dict(item)
        bare = SubsurfaceModel(model.background, "none", (), model.texture)
        backgrounds.append(bare.log10_resistivity(points).reshape(nz, nx))
        masks = [a.contains(points[:, 0], points[:, 1]).reshape(nz, nx) for a in model.anomalies]
        near = [(np.hypot(points[:, 0] - a.x, points[:, 1] - a.z) <= WINDOW_RADII * a.radius).reshape(nz, nx)
                for a in model.anomalies]
        all_bodies = np.any(masks, axis=0) if masks else np.zeros((nz, nx), bool)
        windows.append([w & ~(all_bodies & ~m) for w, m in zip(near, masks)])    # minus other bodies
        bodies.append(masks)
        contrasts.append([float(np.log10(a.contrast)) for a in model.anomalies])
    return AnomalyTruth(np.asarray(backgrounds), bodies, contrasts, windows)


def anomaly_metrics(pred: np.ndarray, truth: AnomalyTruth, mask=None, grid_doi: float = 1 / 6) -> dict[str, np.ndarray]:
    """``iou``, ``centroid_error`` and ``magnitude`` per sample (NaN without bodies)."""

    pred = np.asarray(pred, float)
    n, nz, nx = pred.shape
    weights = _weights(mask, pred.shape)
    xs = (np.arange(nx) + 0.5) / nx
    zs = (np.arange(nz) + 0.5) * grid_doi / nz
    xx, zz = np.meshgrid(xs, zs)
    out = {key: np.full(n, np.nan) for key in ("iou", "centroid_error", "magnitude")}

    for i in range(n):
        departure = pred[i] - truth.background[i]
        ious, centroids, recovered = [], [], []
        for body, contrast, window in zip(truth.bodies[i], truth.log_contrast[i], truth.windows[i]):
            body = body & weights[i]
            if not body.any():
                continue            # body entirely outside the mask
            predicted = window & weights[i] & (np.sign(contrast) * departure > 0.5 * abs(contrast))
            ious.append((body & predicted).sum() / (body | predicted).sum())
            if predicted.any():
                centroids.append(np.hypot(xx[predicted].mean() - xx[body].mean(), zz[predicted].mean() - zz[body].mean()))
            recovered.append(departure[body].mean() / contrast)
        if ious:
            out["iou"][i] = float(np.mean(ious))
            out["magnitude"][i] = float(np.mean(recovered))
        if centroids:
            out["centroid_error"][i] = float(np.mean(centroids))
    return out


def evaluate(pred: np.ndarray, true: np.ndarray, coverage: np.ndarray | None,
             truth: AnomalyTruth | None = None, grid_doi: float = 1 / 6) -> dict[str, np.ndarray]:
    """Every metric per sample, unmasked (``<metric>_all``) and over coverage (``<metric>_covered``)."""

    results = {}
    for suffix, mask in (("all", None), ("covered", coverage)):
        if suffix == "covered" and coverage is None:
            continue
        results[f"rmse_{suffix}"] = rmse(pred, true, mask)
        results[f"mae_{suffix}"] = mae(pred, true, mask)
        results[f"ssim_{suffix}"] = ssim(pred, true, mask)
        if truth is not None:
            for key, values in anomaly_metrics(pred, truth, mask, grid_doi).items():
                results[f"{key}_{suffix}"] = values
    return results
