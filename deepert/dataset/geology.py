"""Random 2-D subsurface models for the supervised-inversion dataset.

Implements levels A (background geology) and B (local anomalies) of
``docs/group3_dataset_spec.md``. A sampled model is a small set of geometric
parameters rather than a grid, so the same model can be evaluated on the fine
forward-modelling mesh and on the coarse output grid without interpolating one
into the other, and its parameters can be stored as the sample's metadata.

Coordinates are normalized by the line length L, the distance from the first
to the last electrode: ``x`` runs from 0 to 1 along the spread and ``z`` is
depth below a flat surface, positive downward, in the same units. Both axes use
the same scale on purpose. DC apparent resistivity is unchanged when every
length is scaled by one factor, so a model drawn in these units is valid for
any electrode spacing -- but only if its shapes keep their aspect ratio.

Values are log10 resistivity throughout; :meth:`SubsurfaceModel.resistivity`
converts at the end.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import ClassVar, Mapping

import numpy as np

BACKGROUNDS = ("layered", "faulted", "layered_faulted")
ANOMALY_CLASSES = ("none", "rectangle", "triangle", "ellipse", "mixed")
SHAPES = ("rectangle", "triangle", "ellipse")

# Placing 2-3 non-overlapping bodies is done by rejection; these bounds are far
# above what the default ranges need and only stop a misconfigured run.
_MAX_TRIES = 200
_MAX_RESTARTS = 50
_TEXTURE_CHUNK = 65536


@dataclass(frozen=True)
class GeologyConfig:
    """Sampling ranges. Lengths are fractions of the line length L unless noted.

    Defaults follow the dataset specification. Class weights are relative, need
    not sum to one, and are ordered as ``BACKGROUNDS`` and ``ANOMALY_CLASSES``;
    a zero weight removes a class, which is how held-out test sets are built.
    """

    # Depth of investigation. Roughly a sixth of the spread for Wenner and
    # dipole-dipole surveys; the current 120 m benchmark line senses ~20 m.
    doi: float = 1.0 / 6.0
    rho_range: tuple[float, float] = (10.0, 2000.0)      # ohm-m, log-uniform
    min_contrast: float = 1.5                            # neighbouring layers or blocks

    background_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    n_layers: tuple[int, int] = (2, 5)
    interface_depth: tuple[float, float] = (0.05, 1.0)   # fraction of doi, at mid-line
    min_layer_thickness: float = 0.1                     # fraction of doi
    layer_dip_deg: tuple[float, float] = (0.0, 10.0)
    fault_position: tuple[float, float] = (0.1, 0.9)     # x where the fault crosses doi / 2
    fault_dip_deg: tuple[float, float] = (30.0, 90.0)
    fault_throw: tuple[float, float] = (0.05, 0.5)       # fraction of doi
    n_faults: tuple[int, int] = (1, 2)                   # layered_faulted only

    texture_std: float = 0.1                             # log10 units; 0 disables
    texture_length: float = 0.05

    anomaly_weights: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0)
    n_mixed: tuple[int, int] = (2, 3)
    anomaly_x: tuple[float, float] = (0.1, 0.9)
    anomaly_depth: tuple[float, float] = (0.05, 0.8)     # centre, fraction of doi
    # Bodies are moved down until their top is at least this deep. A strong
    # body touching an electrode makes the forward solution depend on how the
    # mesh cuts it (differences up to ~60% between meshes), so none may.
    anomaly_min_top: float = 0.01
    anomaly_size: tuple[float, float] = (0.03, 0.30)     # longest dimension, log-uniform
    anomaly_aspect: tuple[float, float] = (1.0, 3.0)     # longest / shortest, log-uniform
    conductive_contrast: tuple[float, float] = (0.02, 0.5)   # times the host, log-uniform
    resistive_contrast: tuple[float, float] = (2.0, 50.0)
    p_conductive: float = 0.5


@dataclass(frozen=True)
class Layered:
    """Parallel layers. All interfaces share one dip, so they never cross."""

    depths: tuple[float, ...]      # interface depths at x = 0.5, shallowest first
    dip: float                     # radians; positive deepens toward +x
    log_rho: tuple[float, ...]     # one value per layer, top to bottom

    kind: ClassVar[str] = "layered"

    def log10_resistivity(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        # Shift every point onto the mid-line datum, where each interface is a
        # single depth, then count the interfaces above it.
        datum_depth = np.asarray(z, dtype=float) - (np.asarray(x, dtype=float) - 0.5) * np.tan(self.dip)
        layer = np.searchsorted(np.asarray(self.depths), datum_depth, side="right")
        return np.asarray(self.log_rho)[layer]


@dataclass(frozen=True)
class Fault:
    """A planar fault through ``(x0, z0)``, dipping ``dip`` radians toward ``direction``."""

    x0: float
    z0: float
    dip: float
    direction: int                 # +1 dips toward +x, -1 toward -x

    def hanging_wall(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """True for points above the fault plane.

        For a vertical fault, the ``direction`` side counts as the hanging wall.
        """

        across = self.direction * (np.asarray(x, dtype=float) - self.x0) * np.sin(self.dip)
        down = (np.asarray(z, dtype=float) - self.z0) * np.cos(self.dip)
        return across > down


@dataclass(frozen=True)
class FaultedBlocks:
    """Two homogeneous blocks juxtaposed across one fault."""

    fault: Fault
    log_rho: tuple[float, float]   # footwall, hanging wall

    kind: ClassVar[str] = "faulted"

    def log10_resistivity(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.where(self.fault.hanging_wall(x, z), self.log_rho[1], self.log_rho[0])


@dataclass(frozen=True)
class LayeredFaulted:
    """A layered sequence offset by one or more faults.

    ``throws`` are vertical displacements of each hanging wall: positive moves
    it down (normal fault), negative up (reverse). Faults are listed oldest
    first, and a younger fault offsets the older ones as well as the layers.
    """

    layers: Layered
    faults: tuple[Fault, ...]
    throws: tuple[float, ...]

    kind: ClassVar[str] = "layered_faulted"

    def log10_resistivity(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        # Restore each point to where it sat before faulting, youngest fault
        # first: the youngest cuts the section as it is now, and each older
        # fault has to be located in the coordinates restored so far.
        z = np.asarray(z, dtype=float)
        for fault, throw in zip(reversed(self.faults), reversed(self.throws)):
            z = np.where(fault.hanging_wall(x, z), z - throw, z)
        return self.layers.log10_resistivity(x, z)


Background = Layered | FaultedBlocks | LayeredFaulted


@dataclass(frozen=True)
class Texture:
    """Mild Gaussian random field added to the background, in log10 units.

    Random Fourier features: a sum of cosines with Gaussian wavevectors
    approximates a stationary field with a squared-exponential covariance of
    correlation length ``length``. Unlike a gridded random field it can be
    evaluated at any points, and it is stored as a seed rather than an array.
    """

    seed: int
    std: float
    length: float
    n_features: int = 64

    def __call__(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        wavevectors = rng.normal(scale=1.0 / self.length, size=(self.n_features, 2))
        phases = rng.uniform(0.0, 2.0 * np.pi, size=self.n_features)
        x, z = np.ravel(x), np.ravel(z)
        values = np.empty(x.size)
        # Chunked so a fine mesh does not need a (points x features) array at once.
        for start in range(0, x.size, _TEXTURE_CHUNK):
            chunk = slice(start, start + _TEXTURE_CHUNK)
            argument = np.outer(x[chunk], wavevectors[:, 0]) + np.outer(z[chunk], wavevectors[:, 1]) + phases
            values[chunk] = np.cos(argument).sum(axis=1)
        return self.std * np.sqrt(2.0 / self.n_features) * values


@dataclass(frozen=True)
class Anomaly:
    """One uniform body; ``(x, z)`` is the centre of its bounding box.

    ``size`` is the longest dimension and ``aspect`` the ratio of longest to
    shortest, before the long axis is rotated ``angle`` radians from horizontal.
    A triangle's base lies along the long axis and ``apex`` places the opposite
    vertex along it, from -0.5 (over one end of the base) to 0.5 (the other).
    """

    shape: str
    x: float
    z: float
    size: float
    aspect: float
    angle: float
    apex: float
    contrast: float                # resistivity relative to the background at the centre
    log_rho: float

    @property
    def top(self) -> float:
        """Depth of the shallowest point of the body."""

        half_long, half_short = 0.5 * self.size, 0.5 * self.size / self.aspect
        sin, cos = np.sin(self.angle), np.cos(self.angle)
        if self.shape == "ellipse":
            return self.z - float(np.hypot(half_long * sin, half_short * cos))
        # Polygon: the shallowest vertex. Depth offset of a body-frame point (u, v) is u sin + v cos.
        corners = [(-half_long, half_short), (half_long, half_short)]
        corners += [(self.apex * self.size, -half_short)] if self.shape == "triangle" else [
            (-half_long, -half_short), (half_long, -half_short)]
        return self.z + min(u * sin + v * cos for u, v in corners)

    @property
    def radius(self) -> float:
        """Radius of a circle around the centre that encloses the whole body."""

        return 0.5 * self.size * float(np.hypot(1.0, 1.0 / self.aspect))

    def overlaps(self, other: Anomaly) -> bool:
        """Conservative: bodies whose enclosing circles intersect count as overlapping."""

        return bool(np.hypot(self.x - other.x, self.z - other.z) < self.radius + other.radius)

    def contains(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        dx = np.asarray(x, dtype=float) - self.x
        dz = np.asarray(z, dtype=float) - self.z
        cos, sin = np.cos(self.angle), np.sin(self.angle)
        along, across = cos * dx + sin * dz, -sin * dx + cos * dz
        half_long, half_short = 0.5 * self.size, 0.5 * self.size / self.aspect

        if self.shape == "rectangle":
            return (np.abs(along) <= half_long) & (np.abs(across) <= half_short)
        if self.shape == "ellipse":
            return (along / half_long) ** 2 + (across / half_short) ** 2 <= 1.0
        if self.shape == "triangle":
            corners = ((-half_long, half_short), (half_long, half_short), (self.apex * self.size, -half_short))
            return _inside_triangle(along, across, corners)
        raise ValueError(f"unknown anomaly shape {self.shape!r}; expected one of {SHAPES}")


@dataclass(frozen=True)
class SubsurfaceModel:
    """Background geology, optional texture, and anomalies drawn on top.

    Anomalies are uniform bodies, so the texture does not continue inside them.
    """

    background: Background
    anomaly_class: str
    anomalies: tuple[Anomaly, ...] = ()
    texture: Texture | None = None

    def log10_resistivity(self, points: np.ndarray) -> np.ndarray:
        """log10 resistivity at ``(n, 2)`` points of normalized ``(x, depth)``."""

        points = np.asarray(points, dtype=float)
        x, z = points[:, 0], points[:, 1]
        values = self.background.log10_resistivity(x, z)
        if self.texture is not None:
            values = values + self.texture(x, z)
        for anomaly in self.anomalies:
            values = np.where(anomaly.contains(x, z), anomaly.log_rho, values)
        return values

    def resistivity(self, points: np.ndarray) -> np.ndarray:
        """Resistivity in ohm-m at ``(n, 2)`` points of normalized ``(x, depth)``."""

        return 10.0 ** self.log10_resistivity(points)

    def to_dict(self) -> dict:
        """JSON-serializable parameters; :meth:`from_dict` rebuilds the same model."""

        return {
            "background": {"kind": self.background.kind, **asdict(self.background)},
            "anomaly_class": self.anomaly_class,
            "anomalies": [asdict(anomaly) for anomaly in self.anomalies],
            "texture": None if self.texture is None else asdict(self.texture),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> SubsurfaceModel:
        texture = data.get("texture")
        return cls(
            background=_background_from_dict(data["background"]),
            anomaly_class=data["anomaly_class"],
            anomalies=tuple(Anomaly(**anomaly) for anomaly in data["anomalies"]),
            texture=None if texture is None else Texture(**texture),
        )


def sample_model(
    seed: int,
    config: GeologyConfig = GeologyConfig(),
    *,
    background: str | None = None,
    anomalies: str | None = None,
) -> SubsurfaceModel:
    """Draw one model. The same seed and config always give the same model.

    ``background`` and ``anomalies`` force a class instead of the configured
    weights, for galleries and tests. Classes are still drawn first so the rest
    of the random stream is unchanged: forcing the class a seed would have drawn
    anyway returns exactly the unforced model.
    """

    rng = np.random.default_rng(seed)
    kind = _choose(rng, BACKGROUNDS, config.background_weights)
    anomaly_class = _choose(rng, ANOMALY_CLASSES, config.anomaly_weights)
    if background is not None:
        kind = _check_name(background, BACKGROUNDS)
    if anomalies is not None:
        anomaly_class = _check_name(anomalies, ANOMALY_CLASSES)

    sampled_background = _sample_background(rng, config, kind)
    # Drawn even when texture is disabled, so switching it off changes nothing else.
    texture_seed = int(rng.integers(2**32))
    texture = Texture(texture_seed, config.texture_std, config.texture_length) if config.texture_std > 0 else None
    return SubsurfaceModel(
        background=sampled_background,
        anomaly_class=anomaly_class,
        anomalies=_sample_anomalies(rng, config, anomaly_class, sampled_background),
        texture=texture,
    )


def regular_grid(nx: int, nz: int, depth: float) -> np.ndarray:
    """Centres of an ``nx`` x ``nz`` grid over the line (0 <= x <= 1) and 0 <= z <= depth.

    Rows run from the surface down, so ``values.reshape(nz, nx)`` is an image
    with the surface at the top.
    """

    x = (np.arange(nx) + 0.5) / nx
    z = (np.arange(nz) + 0.5) * float(depth) / nz
    xx, zz = np.meshgrid(x, z)
    return np.column_stack([xx.ravel(), zz.ravel()])


def normalize_points(
    points: np.ndarray,
    *,
    line_start: float,
    line_length: float,
    surface: float = 0.0,
) -> np.ndarray:
    """Physical ``(x, elevation)`` points, as deepert meshes store them, to normalized ``(x, depth)``.

    Assumes a flat surface at elevation ``surface``.
    """

    points = np.asarray(points, dtype=float)
    return np.column_stack([
        (points[:, 0] - float(line_start)) / float(line_length),
        (float(surface) - points[:, 1]) / float(line_length),
    ])


# --- sampling ----------------------------------------------------------------


def _check_name(name: str, allowed: tuple[str, ...]) -> str:
    if name not in allowed:
        raise ValueError(f"unknown class {name!r}; expected one of {allowed}")
    return name


def _choose(rng: np.random.Generator, names: tuple[str, ...], weights: tuple[float, ...]) -> str:
    weights = np.asarray(weights, dtype=float)
    return names[int(rng.choice(len(names), p=weights / weights.sum()))]


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _resistivities(rng: np.random.Generator, count: int, config: GeologyConfig) -> tuple[float, ...]:
    """log10 values, log-uniform in resistivity, each ``min_contrast`` away from the previous."""

    low, high = np.log10(config.rho_range)
    min_step = np.log10(config.min_contrast)
    if min_step > 0.5 * (high - low):
        raise ValueError("min_contrast is too large for rho_range")
    values = [float(rng.uniform(low, high))]
    while len(values) < count:
        candidate = float(rng.uniform(low, high))
        if abs(candidate - values[-1]) >= min_step:
            values.append(candidate)
    return tuple(values)


def _spaced_uniform(rng: np.random.Generator, count: int, low: float, high: float, gap: float) -> np.ndarray:
    """``count`` sorted values in [low, high], uniform subject to a minimum spacing."""

    room = high - low - gap * (count - 1)
    if room < 0.0:
        raise ValueError(f"cannot fit {count} values {gap} apart in [{low}, {high}]")
    return low + np.sort(rng.uniform(0.0, room, count)) + gap * np.arange(count)


def _sample_layered(rng: np.random.Generator, config: GeologyConfig) -> Layered:
    count = int(rng.integers(config.n_layers[0], config.n_layers[1] + 1))
    depths = config.doi * _spaced_uniform(rng, count - 1, *config.interface_depth, config.min_layer_thickness)
    dip = np.radians(rng.uniform(*config.layer_dip_deg)) * rng.choice((-1.0, 1.0))
    return Layered(tuple(float(d) for d in depths), float(dip), _resistivities(rng, count, config))


def _sample_fault(rng: np.random.Generator, config: GeologyConfig) -> Fault:
    return Fault(
        x0=float(rng.uniform(*config.fault_position)),
        z0=0.5 * config.doi,
        dip=float(np.radians(rng.uniform(*config.fault_dip_deg))),
        direction=int(rng.choice((-1, 1))),
    )


def _sample_background(rng: np.random.Generator, config: GeologyConfig, kind: str) -> Background:
    if kind == "layered":
        return _sample_layered(rng, config)
    if kind == "faulted":
        return FaultedBlocks(_sample_fault(rng, config), _resistivities(rng, 2, config))

    layers = _sample_layered(rng, config)
    count = int(rng.integers(config.n_faults[0], config.n_faults[1] + 1))
    faults = tuple(_sample_fault(rng, config) for _ in range(count))
    throws = tuple(
        float(config.doi * rng.uniform(*config.fault_throw) * rng.choice((-1.0, 1.0))) for _ in range(count)
    )
    return LayeredFaulted(layers, faults, throws)


def _sample_anomaly(
    rng: np.random.Generator,
    config: GeologyConfig,
    shape: str,
    background: Background,
) -> Anomaly:
    x = float(rng.uniform(*config.anomaly_x))
    z = float(config.doi * rng.uniform(*config.anomaly_depth))
    size = _log_uniform(rng, *config.anomaly_size)
    aspect = _log_uniform(rng, *config.anomaly_aspect)
    angle = float(rng.uniform(0.0, np.pi))
    apex = float(rng.uniform(-0.5, 0.5)) if shape == "triangle" else 0.0
    if rng.random() < config.p_conductive:
        contrast = _log_uniform(rng, *config.conductive_contrast)
    else:
        contrast = _log_uniform(rng, *config.resistive_contrast)

    draft = Anomaly(shape, x, z, size, aspect, angle, apex, contrast, 0.0)
    z += max(0.0, config.anomaly_min_top - draft.top)

    # Contrast is relative to the host rock at the centre, without texture, so
    # one body has one value even where it straddles a layer boundary.
    host = float(background.log10_resistivity(np.array([x]), np.array([z]))[0])
    return Anomaly(shape, x, z, size, aspect, angle, apex, contrast, host + float(np.log10(contrast)))


def _sample_anomalies(
    rng: np.random.Generator,
    config: GeologyConfig,
    anomaly_class: str,
    background: Background,
) -> tuple[Anomaly, ...]:
    if anomaly_class == "none":
        return ()
    if anomaly_class in SHAPES:
        return (_sample_anomaly(rng, config, anomaly_class, background),)

    count = int(rng.integers(config.n_mixed[0], config.n_mixed[1] + 1))
    for _ in range(_MAX_RESTARTS):
        placed = _place_separately(rng, config, count, background)
        if placed is not None:
            return placed
    raise RuntimeError(f"could not place {count} non-overlapping anomalies; check the size ranges")


def _place_separately(
    rng: np.random.Generator,
    config: GeologyConfig,
    count: int,
    background: Background,
) -> tuple[Anomaly, ...] | None:
    """Add bodies one at a time, redrawing any that overlaps; None if one never fits."""

    placed: list[Anomaly] = []
    for _ in range(count):
        for _ in range(_MAX_TRIES):
            shape = SHAPES[int(rng.integers(len(SHAPES)))]
            candidate = _sample_anomaly(rng, config, shape, background)
            if not any(candidate.overlaps(other) for other in placed):
                placed.append(candidate)
                break
        else:
            return None
    return tuple(placed)


# --- geometry and serialization ----------------------------------------------


def _inside_triangle(u: np.ndarray, v: np.ndarray, corners: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Points on the same side of all three edges, for either winding order."""

    sides = np.stack([
        (u1 - u0) * (v - v0) - (v1 - v0) * (u - u0)
        for (u0, v0), (u1, v1) in zip(corners, corners[1:] + corners[:1])
    ])
    return np.all(sides >= 0.0, axis=0) | np.all(sides <= 0.0, axis=0)


def _layered_from_dict(data: Mapping) -> Layered:
    return Layered(tuple(data["depths"]), data["dip"], tuple(data["log_rho"]))


def _background_from_dict(data: Mapping) -> Background:
    kind = data["kind"]
    if kind == "layered":
        return _layered_from_dict(data)
    if kind == "faulted":
        return FaultedBlocks(Fault(**data["fault"]), tuple(data["log_rho"]))
    if kind == "layered_faulted":
        return LayeredFaulted(
            _layered_from_dict(data["layers"]),
            tuple(Fault(**fault) for fault in data["faults"]),
            tuple(data["throws"]),
        )
    raise ValueError(f"unknown background kind {kind!r}; expected one of {BACKGROUNDS}")
