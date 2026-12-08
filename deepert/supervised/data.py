"""Loading dataset shards for supervised training: split, noise and normalization.

Decisions (``docs/group3_dataset_spec.md``, "Dataset size and splits" and "Noise"):

* **Split by seed.** A sample's split depends only on its seed, through a fixed
  hash, never on the order of files or on how many samples exist. Regenerating
  the data with a fixed solver keeps every sample on its side; a 10k subset's
  splits are subsets of the 30k splits; held-out experiments only remove
  classes from training, so the test set never changes. Seeds are grouped in
  consecutive blocks of ten and every block puts exactly 8 / 1 / 1 of its seeds
  in train / validation / test, so any range of whole blocks splits exactly
  80 / 10 / 10.
* **Noise when loading.** Relative Gaussian, ``d * (1 + eta * eps)``, with
  ``eta`` in ``NOISE_LEVELS``. Training draws a new level and realization per
  sample per epoch (:func:`add_training_noise`). Testing uses one fixed level at
  a time and a realization fixed by the seed (:func:`fixed_noise`), so every
  network and every run sees identical test inputs. Validation uses a level
  fixed by the seed (:func:`validation_levels`), so validation loss is
  comparable across epochs and networks.
* **Normalization at dataset level only.** ``(log10 rho - mean) / std``, with
  one mean and std from the training labels, applied to inputs (apparent
  resistivity) and labels alike, so a homogeneous half-space maps to the same
  number in and out. Network-specific preprocessing belongs to each network's
  input format, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from deepert.dataset.geology import ANOMALY_CLASSES, BACKGROUNDS

NOISE_LEVELS = (0.0, 0.01, 0.03, 0.05, 0.10)
SPLITS = ("train", "val", "test")

_SPLIT_SALT = np.uint64(0x5EED_5A1F_C0FF_EE01)
_NOISE_SALT = 0x0153_0A1D
_VAL_SALT = np.uint64(0x7A11_DA7E_0000_0005)


# --- split -------------------------------------------------------------------


def _mix64(values: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer: a fixed bijective hash of uint64 values."""

    z = np.asarray(values, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        z ^= z >> np.uint64(30)
        z *= np.uint64(0xBF58476D1CE4E5B9)
        z ^= z >> np.uint64(27)
        z *= np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
    return z


def split_of(seeds: np.ndarray) -> np.ndarray:
    """Split index per seed: 0 = train, 1 = validation, 2 = test.

    Within each block of ten consecutive seeds, the seeds are ranked by a
    salted hash; ranks 0-7 go to train, 8 to validation and 9 to test.
    """

    seeds = np.asarray(seeds, dtype=np.int64)
    if np.any(seeds < 0):
        raise ValueError("seeds must be non-negative")
    seeds = seeds.astype(np.uint64)
    block = seeds // np.uint64(10)
    members = block[:, None] * np.uint64(10) + np.arange(10, dtype=np.uint64)[None, :]
    own = _mix64(seeds ^ _SPLIT_SALT)
    rank = (_mix64(members ^ _SPLIT_SALT) < own[:, None]).sum(axis=1)
    return np.where(rank < 8, 0, np.where(rank == 8, 1, 2)).astype(np.int8)


# --- noise -------------------------------------------------------------------


def fixed_noise(seeds: np.ndarray, level: float, n_measurements: int) -> np.ndarray:
    """Multiplicative factors ``1 + level * eps`` fixed by seed and level, shape (n, m)."""

    level_key = int(round(float(level) * 10_000))
    factors = np.empty((len(seeds), n_measurements), dtype=np.float64)
    for row, seed in enumerate(np.asarray(seeds, dtype=np.int64)):
        eps = np.random.default_rng([_NOISE_SALT, level_key, int(seed)]).standard_normal(n_measurements)
        factors[row] = 1.0 + float(level) * eps
    return _positive(factors)


def validation_levels(seeds: np.ndarray) -> np.ndarray:
    """A noise level per seed for validation, drawn from ``NOISE_LEVELS`` by hash."""

    index = _mix64(np.asarray(seeds, dtype=np.uint64) ^ _VAL_SALT) % np.uint64(len(NOISE_LEVELS))
    return np.asarray(NOISE_LEVELS)[index.astype(np.int64)]


def noisy_fixed(rhoa: np.ndarray, seeds: np.ndarray, levels: float | np.ndarray) -> np.ndarray:
    """Apply seed-fixed noise; ``levels`` is one level or one per sample."""

    rhoa = np.asarray(rhoa, dtype=np.float64)
    levels = np.broadcast_to(np.asarray(levels, dtype=float), (len(seeds),))
    out = np.empty_like(rhoa)
    for level in np.unique(levels):
        rows = levels == level
        out[rows] = rhoa[rows] * fixed_noise(np.asarray(seeds)[rows], level, rhoa.shape[1])
    return out


def add_training_noise(rhoa, generator=None):
    """Torch: a random level from ``NOISE_LEVELS`` and a fresh realization for every sample.

    ``rhoa`` is a (batch, m) tensor of clean apparent resistivity.
    """

    import torch

    levels = torch.tensor(NOISE_LEVELS, dtype=rhoa.dtype, device=rhoa.device)
    pick = torch.randint(len(NOISE_LEVELS), (rhoa.shape[0],), device=rhoa.device, generator=generator)
    eps = torch.randn(rhoa.shape, dtype=rhoa.dtype, device=rhoa.device, generator=generator)
    return rhoa * torch.clamp(1.0 + levels[pick, None] * eps, min=_MIN_FACTOR)


# At 10% noise a factor below this needs eps < -9.99, which never happens in
# practice; the floor only keeps log10 finite.
_MIN_FACTOR = 1e-3


def _positive(factors: np.ndarray) -> np.ndarray:
    return np.maximum(factors, _MIN_FACTOR)


# --- normalization -----------------------------------------------------------


@dataclass(frozen=True)
class Normalization:
    """``(log10 rho - mean) / std``, one scale for apparent and true resistivity."""

    mean: float
    std: float

    @classmethod
    def from_labels(cls, labels: np.ndarray) -> Normalization:
        """From the training labels (already log10 resistivity)."""

        values = np.asarray(labels, dtype=np.float64)
        return cls(mean=float(values.mean()), std=float(values.std()))

    def log_rhoa(self, rhoa):
        """Apparent resistivity (ohm-m, numpy or torch) to normalized log10."""

        log = rhoa.log10() if hasattr(rhoa, "log10") else np.log10(rhoa)
        return (log - self.mean) / self.std

    def label(self, log10_rho):
        return (log10_rho - self.mean) / self.std

    def to_log10(self, normalized):
        """Network output back to log10 resistivity."""

        return normalized * self.std + self.mean

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}


# --- dataset -----------------------------------------------------------------


@dataclass
class Survey:
    """The fixed survey shared by every sample of a shard set."""

    electrodes: np.ndarray        # (n_electrodes, 2), metres
    abmn: np.ndarray              # (m, 4) electrode indices
    array: np.ndarray             # (m,) array name per measurement
    geometric_factor: np.ndarray  # (m,)


@dataclass
class ShardSet:
    """Samples loaded from a directory of shards, with class codes and split."""

    seeds: np.ndarray             # (n,) int64
    label: np.ndarray             # (n, nz, nx) float32, log10 ohm-m
    rhoa: np.ndarray              # (n, m) float32, clean apparent resistivity
    background: np.ndarray        # (n,) index into BACKGROUNDS
    anomaly_class: np.ndarray     # (n,) index into ANOMALY_CLASSES
    params: list                  # per-sample model parameters (dicts)
    survey: Survey
    setup: dict
    config: dict
    solver_dtype: str
    split: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.split = split_of(self.seeds)

    @classmethod
    def load(cls, directory: str | Path) -> ShardSet:
        paths = sorted(p for p in Path(directory).glob("*.npz")
                       if p.name != "coverage.npz" and ".partial" not in p.name)
        if not paths:
            raise FileNotFoundError(f"no shards in {directory}")
        seeds, labels, rhoa, params = [], [], [], []
        first = None
        for path in paths:
            with np.load(path) as shard:
                if first is None:
                    first = {key: shard[key] for key in shard.files if key not in ("seeds", "label", "rhoa", "params")}
                elif not np.array_equal(shard["abmn"], first["abmn"]):
                    raise ValueError(f"{path} has a different survey from {paths[0]}")
                seeds.append(shard["seeds"])
                labels.append(shard["label"])
                rhoa.append(shard["rhoa"])
                params.extend(json.loads(str(shard["params"])))
        seeds = np.concatenate(seeds)
        if len(np.unique(seeds)) != len(seeds):
            raise ValueError(f"duplicate seeds in {directory}")
        return cls(
            seeds=seeds,
            label=np.concatenate(labels).astype(np.float32),
            rhoa=np.concatenate(rhoa).astype(np.float32),
            background=np.asarray([BACKGROUNDS.index(p["background"]["kind"]) for p in params], dtype=np.int8),
            anomaly_class=np.asarray([ANOMALY_CLASSES.index(p["anomaly_class"]) for p in params], dtype=np.int8),
            params=params,
            survey=Survey(
                electrodes=np.asarray(first["electrodes"], dtype=float),
                abmn=np.asarray(first["abmn"], dtype=np.int64),
                array=np.asarray(first["array"]).astype(str),
                geometric_factor=np.asarray(first["geometric_factor"], dtype=float),
            ),
            setup=json.loads(str(first["setup"])),
            config=json.loads(str(first["config"])),
            solver_dtype=str(first["solver_dtype"]) if "solver_dtype" in first else "float32",
        )

    def __len__(self) -> int:
        return len(self.seeds)

    def indices(self, split: str) -> np.ndarray:
        """Row indices of one split, in seed order."""

        rows = np.flatnonzero(self.split == SPLITS.index(split))
        return rows[np.argsort(self.seeds[rows], kind="stable")]

    def normalization(self, train_rows: np.ndarray | None = None) -> Normalization:
        """Scaling from the training labels (``train_rows`` defaults to the whole train split)."""

        rows = self.indices("train") if train_rows is None else train_rows
        return Normalization.from_labels(self.label[rows])
