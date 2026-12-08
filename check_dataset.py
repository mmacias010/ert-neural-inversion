"""Visual and numerical checks on generated dataset shards (group C1).

Writes, next to nothing else, into ``inr_results/dataset_<name>/``:

* ``summary.json``    -- integrity checks, class balance, value ranges, contact statistics
* ``gallery_<background>.png`` -- per anomaly class, one sample: true model (label grid)
  beside its Wenner and dipole-dipole pseudosections, drawn on the same axes and colour scale
* ``distributions.png`` -- label and apparent-resistivity histograms, rhoa inside the
  model's range, and how close surface contacts come to electrodes
* ``contacts_worst.png`` -- samples whose strong surface contact lies closest to an
  electrode (the electrode-contact caveat in docs/group3_dataset_spec.md), with the
  contacts and electrodes marked, so mesh-dependent spikes can be looked for by eye

Pseudosections put each measurement at the mean of its four electrode positions and a
pseudo-depth of 0.17 x its total span (close to Edwards' median depths for Wenner and
dipole-dipole), so they sit roughly where the data are sensitive.

    .venv\\Scripts\\python.exe check_dataset.py DATA_DIR [--first-seed N] [--name c1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deepert.dataset import ANOMALY_CLASSES, BACKGROUNDS, SubsurfaceModel, regular_grid
from deepert.dataset.generate import load_shards
from inr_benchmark import RESULTS

PSEUDO_DEPTH = 0.17          # x total ABMN span
CONTACT_JUMP = 0.17          # log10; every generated contact is >= log10(1.5) = 0.176
STRONG_CONTACT = np.log10(3.0)   # contacts at least this strong make C1 data mesh-dependent
CMAP = "viridis"


# --- surface contacts ----------------------------------------------------------


def surface_contacts(params: dict, line_length: float, cell_depth: float) -> list[tuple[float, float]]:
    """Strong contrasts along the top row of simulation cells, as ``(x in metres, |dlog10 rho|)``.

    Evaluated without texture (smooth, never a contact) at the depth of the first
    cell centres, on a 1 cm grid, so fault traces and dipping-layer outcrops show
    as jumps. Anomalies are buried below 1% of the line, deeper than this row.
    """

    params = dict(params, texture=None)
    model = SubsurfaceModel.from_dict(params)
    x = np.arange(0.0, line_length + 0.005, 0.01) / line_length
    z = np.full_like(x, 0.5 * cell_depth / line_length)
    values = model.log10_resistivity(np.column_stack([x, z]))
    jumps = np.abs(np.diff(values))
    where = np.flatnonzero(jumps >= CONTACT_JUMP)
    return [(float(0.5 * (x[i] + x[i + 1]) * line_length), float(jumps[i])) for i in where]


def nearest_electrode(x: float, electrodes_x: np.ndarray) -> float:
    return float(np.min(np.abs(electrodes_x - x)))


# --- plotting helpers -------------------------------------------------------------


def pseudo_positions(electrodes_x: np.ndarray, abmn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positions = electrodes_x[abmn]
    return positions.mean(axis=1), PSEUDO_DEPTH * (positions.max(axis=1) - positions.min(axis=1))


def draw_label(ax, label: np.ndarray, line_length: float, depth: float, vmin: float, vmax: float):
    return ax.imshow(label, extent=(0.0, line_length, depth, 0.0), cmap=CMAP, vmin=vmin, vmax=vmax,
                     interpolation="nearest", aspect="auto")


def draw_pseudo(ax, x, z, values, line_length: float, depth: float, vmin: float, vmax: float, size: float):
    order = np.argsort(-z)                     # deep first, so shallow points stay on top
    ax.scatter(x[order], z[order], c=values[order], cmap=CMAP, vmin=vmin, vmax=vmax, s=size, marker="s",
               linewidths=0)
    ax.set_xlim(0.0, line_length)
    ax.set_ylim(depth, 0.0)


def colour_limits(label: np.ndarray, log_rhoa: np.ndarray) -> tuple[float, float]:
    low = min(float(label.min()), float(log_rhoa.min()))
    high = max(float(label.max()), float(log_rhoa.max()))
    pad = 0.05 * max(high - low, 0.1)
    return low - pad, high + pad


def sample_row(axes, data, index, setup, depth, contacts=None, title=None):
    """Label | Wenner | dipole-dipole for one sample, on shared x/depth axes and colour scale."""

    electrodes_x = np.asarray(data["electrodes"])[:, 0]
    abmn = np.asarray(data["abmn"])
    arrays = np.asarray(data["array"])
    label = data["label"][index]
    log_rhoa = np.log10(data["rhoa"][index].astype(float))
    vmin, vmax = colour_limits(label, log_rhoa)
    line_length = setup["spacing"] * (setup["n_electrodes"] - 1)

    image = draw_label(axes[0], label, line_length, depth, vmin, vmax)
    x, z = pseudo_positions(electrodes_x, abmn)
    for ax, name, size in ((axes[1], "wenner", 9), (axes[2], "dipole-dipole", 9)):
        keep = arrays == name
        draw_pseudo(ax, x[keep], z[keep], log_rhoa[keep], line_length, depth, vmin, vmax, size)
    for ax in axes:
        ax.plot(electrodes_x, np.zeros_like(electrodes_x), "v", color="black", markersize=1.6, clip_on=False)
        for cx, _ in contacts or ():
            ax.axvline(cx, color="white", linewidth=0.9, linestyle=":")
        ax.tick_params(labelsize=6)
    if title:
        axes[0].set_ylabel(title, fontsize=7)
    return image


# --- checks -------------------------------------------------------------------------


def summarize(data: dict, setup: dict, cell_depth: float) -> tuple[dict, list[dict]]:
    seeds = np.asarray(data["seeds"])
    rhoa = np.asarray(data["rhoa"], dtype=float)
    label = np.asarray(data["label"], dtype=float)
    params = data["params"]
    electrodes_x = np.asarray(data["electrodes"])[:, 0]
    line_length = setup["spacing"] * (setup["n_electrodes"] - 1)

    expected = np.arange(seeds.min(), seeds.max() + 1)
    finite = np.isfinite(rhoa).all(axis=1)
    positive = (rhoa > 0).all(axis=1)

    # Apparent resistivity is a weighted average of the true model, so it should sit
    # inside the model's range (from the label grid, which misses nothing large).
    log_rhoa = np.log10(np.where(rhoa > 0, rhoa, np.nan))
    below = np.nanmin(log_rhoa, axis=1) - label.reshape(len(label), -1).min(axis=1)
    above = np.nanmax(log_rhoa, axis=1) - label.reshape(len(label), -1).max(axis=1)

    per_sample = []
    for i, p in enumerate(params):
        contacts = surface_contacts(p, line_length, cell_depth)
        distances = [nearest_electrode(cx, electrodes_x) for cx, _ in contacts]
        per_sample.append({
            "index": i,
            "seed": int(seeds[i]),
            "background": p["background"]["kind"],
            "anomaly_class": p["anomaly_class"],
            "contacts": contacts,
            "contact_distance": min(distances) if distances else None,
            "contact_jump_at_nearest": contacts[int(np.argmin(distances))][1] if distances else None,
            "rhoa_below_model": float(below[i]),
            "rhoa_above_model": float(above[i]),
        })

    with_contact = [s for s in per_sample if s["contact_distance"] is not None]
    distances = np.asarray([s["contact_distance"] for s in with_contact])
    strong = np.asarray([any(jump >= STRONG_CONTACT for _, jump in s["contacts"]) for s in per_sample])
    # Real overshoot below the model minimum is small, so a large one marks mesh error.
    below_model_min = {
        f">{factor:g}x": {"samples": int((below < -np.log10(factor)).sum()),
                          "with_strong_surface_contact": int(((below < -np.log10(factor)) & strong).sum())}
        for factor in (1.1, 1.5, 2.0, 5.0)
    }
    summary = {
        "solver_dtype": str(data["solver_dtype"]) if "solver_dtype" in data else "float32 (unrecorded)",
        "samples": int(len(seeds)),
        "seed_range": [int(seeds.min()), int(seeds.max())],
        "missing_seeds": int(len(np.setdiff1d(expected, seeds))),
        "duplicate_seeds": int(len(seeds) - len(np.unique(seeds))),
        "measurements_per_sample": int(rhoa.shape[1]),
        "label_shape": list(label.shape[1:]),
        "non_finite_samples": int((~finite).sum()),
        "non_positive_samples": int((finite & ~positive).sum()),
        "label_log10_range": [float(label.min()), float(label.max())],
        "rhoa_log10_range": [float(np.nanmin(log_rhoa)), float(np.nanmax(log_rhoa))],
        "rhoa_outside_model_range_by_10pct": int(((below < -np.log10(1.1)) | (above > np.log10(1.1))).sum()),
        "min_rhoa_below_model_min": below_model_min,
        "worst_below_model_min_seeds": [int(seeds[i]) for i in np.argsort(below)[:10]],
        "samples_with_strong_surface_contact": int(strong.sum()),
        "background_counts": {b: sum(s["background"] == b for s in per_sample) for b in BACKGROUNDS},
        "anomaly_counts": {a: sum(s["anomaly_class"] == a for s in per_sample) for a in ANOMALY_CLASSES},
        "samples_with_surface_contact": len(with_contact),
        "surface_contact_within_m": {
            f"{d:g}": int((distances <= d).sum()) for d in (0.1, 0.25, 0.5, 1.0)
        } if len(distances) else {},
        "cell_size_m": [setup["spacing"] / setup["cells_per_spacing"], cell_depth],
    }
    return summary, per_sample


# --- main ---------------------------------------------------------------------------


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir")
    parser.add_argument("--first-seed", type=int, default=0, help="gallery uses the first match at or after this")
    parser.add_argument("--name", default="c1")
    parser.add_argument("--worst", type=int, default=8, help="rows in contacts_worst.png")
    parser.add_argument("--out", help="output folder (default inr_results/dataset_<name>)")
    args = parser.parse_args()

    paths = sorted(p for p in Path(args.data_dir).glob(f"{args.name}_*.npz") if ".partial" not in p.name)
    data = load_shards(paths)
    setup = json.loads(str(data["setup"]))
    config = json.loads(str(data["config"]))
    line_length = setup["spacing"] * (setup["n_electrodes"] - 1)
    depth = config["doi"] * line_length
    out = Path(args.out) if args.out else RESULTS / f"dataset_{args.name}"
    out.mkdir(parents=True, exist_ok=True)

    summary, per_sample = summarize(data, setup, setup["cell_depth"])
    summary["shards"] = len(paths)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Gallery: one figure per background, one row per anomaly class.
    for background in BACKGROUNDS:
        rows = []
        for anomaly in ANOMALY_CLASSES:
            match = next((s for s in per_sample if s["background"] == background and s["anomaly_class"] == anomaly
                          and s["seed"] >= args.first_seed), None)
            if match is not None:
                rows.append(match)
        if not rows:
            continue
        fig, axes = plt.subplots(len(rows), 3, figsize=(11, 1.55 * len(rows) + 0.4), squeeze=False,
                                 sharex=True, sharey=True, constrained_layout=True)
        for row, s in zip(axes, rows):
            image = sample_row(row, data, s["index"], setup, depth, s["contacts"],
                               f"{s['anomaly_class']}\nseed {s['seed']}\ndepth (m)")
            fig.colorbar(image, ax=row.tolist(), fraction=0.015, pad=0.01).ax.tick_params(labelsize=6)
        for ax, title in zip(axes[0], ("true model (label grid)", "Wenner pseudosection", "dipole-dipole pseudosection")):
            ax.set_title(title, fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("x (m)", fontsize=7)
        fig.suptitle(f"{args.name}: {background}   (log$_{{10}}$ $\\Omega$m, one colour scale per row; "
                     f"dotted = surface contact)", fontsize=9)
        fig.savefig(out / f"gallery_{background}.png", dpi=150)
        plt.close(fig)

    # Distributions.
    label = np.asarray(data["label"], dtype=float)
    log_rhoa = np.log10(np.clip(np.asarray(data["rhoa"], dtype=float), 1e-12, None))
    fig, axes = plt.subplots(1, 4, figsize=(14, 2.8), constrained_layout=True)
    bins = np.linspace(min(label.min(), log_rhoa.min()), max(label.max(), log_rhoa.max()), 60)
    axes[0].hist(label.ravel(), bins=bins, color="#4a6fa5")
    axes[0].set_title("label cells, log$_{10}$ $\\rho$", fontsize=9)
    axes[1].hist(log_rhoa.ravel(), bins=bins, color="#4a6fa5")
    axes[1].set_title("apparent resistivity, log$_{10}$ $\\rho_a$", fontsize=9)
    below = np.asarray([s["rhoa_below_model"] for s in per_sample])
    above = np.asarray([s["rhoa_above_model"] for s in per_sample])
    edges = np.linspace(min(below.min(), above.min(), -0.1), max(below.max(), above.max(), 0.1), 80)
    axes[2].hist(below, bins=edges, color="#4a6fa5", label="min $\\rho_a$ - model min")
    axes[2].hist(above, bins=edges, color="#c46f3b", alpha=0.8, label="max $\\rho_a$ - model max")
    axes[2].axvline(0.0, color="black", linewidth=0.8)
    axes[2].legend(fontsize=7, frameon=False)
    axes[2].set_title("$\\rho_a$ inside model range? (log$_{10}$; >0 or <0 outside)", fontsize=9)
    distances = [s["contact_distance"] for s in per_sample if s["contact_distance"] is not None]
    axes[3].hist(distances, bins=np.linspace(0.0, 0.5 * setup["spacing"], 41), color="#4a6fa5")
    axes[3].axvline(setup["spacing"] / setup["cells_per_spacing"], color="black", linestyle="--", linewidth=0.8)
    axes[3].set_title("nearest surface contact to an electrode (m)\ndashed = one cell", fontsize=9)
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.savefig(out / "distributions.png", dpi=150)
    plt.close(fig)

    # Worst cases for the electrode-contact caveat: strongest contacts closest to an electrode.
    risky = [s for s in per_sample if s["contact_distance"] is not None]
    risky.sort(key=lambda s: (round(s["contact_distance"], 2), -s["contact_jump_at_nearest"]))
    risky = risky[: args.worst]
    if risky:
        fig, axes = plt.subplots(len(risky), 3, figsize=(11, 1.55 * len(risky) + 0.4), squeeze=False,
                                 sharex=True, sharey=True, constrained_layout=True)
        for row, s in zip(axes, risky):
            image = sample_row(row, data, s["index"], setup, depth, s["contacts"],
                               f"seed {s['seed']}\n{s['background']}\n"
                               f"{s['contact_distance'] * 100:.0f} cm, x{10 ** s['contact_jump_at_nearest']:.1f}")
            fig.colorbar(image, ax=row.tolist(), fraction=0.015, pad=0.01).ax.tick_params(labelsize=6)
        for ax, title in zip(axes[0], ("true model (label grid)", "Wenner pseudosection", "dipole-dipole pseudosection")):
            ax.set_title(title, fontsize=8)
        fig.suptitle("Surface contacts nearest an electrode (distance, resistivity ratio across the contact)",
                     fontsize=9)
        fig.savefig(out / "contacts_worst.png", dpi=150)
        plt.close(fig)

    print(f"Wrote figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
