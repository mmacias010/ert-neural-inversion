"""Network-specific input formats, built from normalized log10 apparent resistivity.

Each format is a fixed linear map from the (batch, m) measurement vector to the
network's input, precomputed once per survey, so it runs as one matrix product
on the GPU after noise and normalization have been applied.
"""

from __future__ import annotations

import numpy as np

from deepert.supervised.data import Survey


def pseudosection_position(survey: Survey) -> np.ndarray:
    """Horizontal position of each measurement: mean of its four electrode x coordinates (metres)."""

    return survey.electrodes[survey.abmn, 0].mean(axis=1)


def _tiers(survey: Survey, rows: np.ndarray) -> np.ndarray:
    """Tier (pseudosection level) per measurement in ``rows``, 0 = shallowest.

    Measurements are grouped by their electrode spacing pattern (the gaps
    A-B, B-M, M-N up to a shift along the line), so one tier is one sounding
    level moved along the line. Tiers are ordered by total spread |A-N|, then
    by dipole length, as a proxy for depth of investigation.
    """

    x = survey.electrodes[survey.abmn[rows], 0]
    gaps = np.round(np.diff(np.sort(x, axis=1), axis=1), 6)
    patterns, tier = np.unique(gaps, axis=0, return_inverse=True)
    spread = patterns.sum(axis=1)
    order = np.lexsort((patterns[:, 0], spread))       # by spread, then first gap
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[np.ravel(tier)]


def pseudosection_matrix(survey: Survey, array: str, grid: tuple[int, int]) -> np.ndarray:
    """Linear map (nz * nx, m) from all measurements to one array's pseudosection image.

    Rows of the image are the array's tiers stretched over ``nz`` rows, columns
    span the line (output-grid column centres). Within a tier, values are
    linearly interpolated between measurement positions and held constant beyond
    the first and last one; between tiers, rows are linearly interpolated.
    Columns for measurements of other arrays are zero.
    """

    nx, nz = grid
    rows = np.flatnonzero(survey.array == array)
    if rows.size == 0:
        raise ValueError(f"survey has no {array!r} measurements")
    position = pseudosection_position(survey)[rows]
    tier = _tiers(survey, rows)
    n_tiers = int(tier.max()) + 1

    x0, x1 = survey.electrodes[0, 0], survey.electrodes[-1, 0]
    columns = x0 + (np.arange(nx) + 0.5) / nx * (x1 - x0)
    per_tier = np.zeros((n_tiers, nx, survey.abmn.shape[0]))
    for t in range(n_tiers):
        members = rows[tier == t]
        x = pseudosection_position(survey)[members]
        order = np.argsort(x)
        members, x = members[order], x[order]
        for k, member in enumerate(members):
            unit = np.zeros(len(members))
            unit[k] = 1.0
            per_tier[t, :, member] = np.interp(columns, x, unit)    # holds end values outside

    # Image row r sits at fractional tier (r / (nz - 1)) * (n_tiers - 1).
    level = np.linspace(0.0, n_tiers - 1, nz)
    lower = np.minimum(np.floor(level).astype(int), n_tiers - 1)
    upper = np.minimum(lower + 1, n_tiers - 1)
    frac = (level - lower)[:, None, None]
    image = (1.0 - frac) * per_tier[lower] + frac * per_tier[upper]     # (nz, nx, m)
    return image.reshape(nz * nx, -1)


class ERSInvNetInput:
    """ERSInvNet input (Liu et al. 2020): Wenner and dipole-dipole pseudosections plus a tier map.

    Output shape (batch, 3, nz, nx). The paper's tier map holds the tier number
    of each row; here it is scaled to [0, 1] (row / (nz - 1)) to match the
    normalized data channels.
    """

    arrays = ("wenner", "dipole-dipole")

    def __init__(self, survey: Survey, grid: tuple[int, int], device=None) -> None:
        import torch

        self.grid = grid
        nx, nz = grid
        stacked = np.concatenate([pseudosection_matrix(survey, a, grid) for a in self.arrays])   # (2*nz*nx, m)
        self.matrix = torch.as_tensor(stacked.T, dtype=torch.float32, device=device)            # (m, 2*nz*nx)
        tier = np.repeat(np.linspace(0.0, 1.0, nz)[:, None], nx, axis=1)
        self.tier = torch.as_tensor(tier, dtype=torch.float32, device=device)[None, None]

    @property
    def channels(self) -> int:
        return len(self.arrays) + 1

    def __call__(self, log_rhoa):
        import torch

        nx, nz = self.grid
        images = (log_rhoa @ self.matrix).reshape(-1, len(self.arrays), nz, nx)
        return torch.cat([images, self.tier.expand(images.shape[0], -1, -1, -1)], dim=1)
