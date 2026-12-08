"""What each method recovered at the Stage 1b configurations -- all seven.

The Stage 1b counterpart of network_results.png. That figure shows the shared
configuration (33,537 parameters, 1500 iterations for every network), which
Stage 1b superseded; its numbers no longer match the results tables. This one
uses the calibration-selected configurations, so its labels match
docs/stage1b_results.md Table 1.

Neural fields are the chi^2 = 1 snapshots retained in
``inr_results/stage1b/eval.json``. conventional.json did not retain fields, so
TV and smooth-L2 are re-run at the weights Stage 1b selected (about a second
each), exactly as stage1b_geometry.py does. Panel labels use the saved errors,
not the re-runs, so they are the reported numbers.

    .venv\\Scripts\\python.exe stage1b_figure.py             # one row per target
    .venv\\Scripts\\python.exe stage1b_figure.py --compact   # 4 panels per row, for a page
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from inr_benchmark import HELD_OUT_TARGETS, RESULTS, mean_std, target_field
from deepert.inr import build_mesh, normalized_coords

STAGE1B = RESULTS / "stage1b"
SEED = 10                       # panel shown; statistics use every seed that fit
COLUMNS = [
    ("smooth_l2", "Smooth L2"),
    ("tv", "Total variation"),
    ("relu", "ReLU INR"),
    ("tanh", "tanh INR"),
    ("siren", "SIREN"),
    ("fourier", "Fourier-feature INR"),
    ("dip", "CNN Deep Image Prior"),
]


def gather() -> dict:
    """Shown field (SEED) and every seed's error, per (target, method)."""

    evaluation = json.loads((STAGE1B / "eval.json").read_text(encoding="utf-8"))
    conventional = json.loads((STAGE1B / "conventional.json").read_text(encoding="utf-8"))

    out: dict[tuple, dict] = {}
    for row in evaluation["rows"]:
        entry = out.setdefault((row["target"], row["arch"]), {"rho": None, "errors": []})
        if row["rmse"] is not None:
            entry["errors"].append(row["rmse"])
            if row["seed"] == SEED:
                entry["rho"] = row["resistivity"]

    families = {"first_order_smoothness": "smooth_l2", "spatial_total_variation": "tv"}
    for row in conventional["eval"]:
        entry = out.setdefault((row["target"], families[row["operator"]]), {"rho": None, "errors": []})
        if row["chi2"] <= 1.0:
            entry["errors"].append(row["rmse_cov"])

    from traditional_comparison import run_traditional

    print("Re-running TV and smooth-L2 for their fields (a few seconds) ...")
    for family, cfg in conventional["best"].items():
        for target in HELD_OUT_TARGETS:
            row = run_traditional(target, SEED, float(cfg["regularization"]), cfg["operator"])
            out[(target, family)]["rho"] = row["resistivity"]
    return out


def main(argv: list[str]) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import LogFormatterSciNotation

    # --compact wraps each target onto rows of four so panels stay legible at
    # page width; the document caption carries what the title would say.
    compact = "--compact" in argv
    n_panels = 1 + len(COLUMNS)
    per_row = 4 if compact else n_panels
    rows_per_target = math.ceil(n_panels / per_row)

    data = gather()
    mesh = build_mesh()
    polygons = np.asarray(mesh.nodes, dtype=float)[np.asarray(mesh.cells, dtype=np.int32)]
    centers, _ = normalized_coords(mesh)

    n_rows = rows_per_target * len(HELD_OUT_TARGETS)
    # Panels are ~4:1 wide; the wide layout's row height leaves room for its suptitle.
    row_height = 1.45 if compact else 2.9
    fig, axes = plt.subplots(n_rows, per_row, figsize=(2.45 * per_row, row_height * n_rows), squeeze=False)

    for t, target in enumerate(HELD_OUT_TARGETS):
        true_rho = target_field(target, centers)
        norm = LogNorm(vmin=float(np.percentile(true_rho, 2)),
                       vmax=float(np.percentile(true_rho, 98)))

        panels = [(true_rho, "True model", "")]
        for key, label in COLUMNS:
            entry = data.get((target, key), {"rho": None, "errors": []})
            m, sd = mean_std(entry["errors"])
            subtitle = f"{m:.3f} $\\pm$ {sd:.3f}" if np.isfinite(m) else "never fit"
            shown = np.asarray(entry["rho"]) if entry["rho"] is not None else None
            panels.append((shown, label, subtitle))

        target_axes = axes[t * rows_per_target:(t + 1) * rows_per_target]
        coll = None
        for i, (values, label, subtitle) in enumerate(panels):
            c = i % per_row
            ax = target_axes[i // per_row][c]
            if values is not None:
                coll = PolyCollection(polygons, array=values, cmap="turbo",
                                      norm=norm, edgecolors="none")
                ax.add_collection(coll)
            else:
                ax.text(0.5, 0.5, "did not reach\n$\\chi^2 = 1$", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="0.35")
            ax.set_xlim(0.0, 125.0)
            ax.set_ylim(-30.0, 2.0)
            ax.set_aspect("equal")
            ax.set_title(f"{label}\n{subtitle}", fontsize=9)
            ax.set_xticks([0, 60, 120])
            if c == 0:
                ax.set_ylabel(f"{target}\ndepth (m)", fontsize=9)
            else:
                ax.set_yticklabels([])
        for ax in target_axes.flat[n_panels:]:
            ax.set_visible(False)
        if coll is not None:
            cbar = fig.colorbar(coll, ax=target_axes.ravel().tolist(),
                                fraction=0.02 if compact else 0.010, pad=0.01)
            cbar.set_label("ohm-m", fontsize=9)
            # A narrow log range can span a single decade, leaving one labelled tick.
            cbar.ax.yaxis.set_minor_formatter(LogFormatterSciNotation(labelOnlyBase=False,
                                                                      minor_thresholds=(2, 0.4)))

    if not compact:
        fig.suptitle("Recovered resistivity at matched data fit ($\\chi^2 = 1$); "
                     f"panels show seed {SEED}, labels are coverage-masked log-RMSE, mean $\\pm$ sd over seeds\n"
                     "Stage 1b: every configuration selected on the calibration target, never on the true model",
                     fontsize=10, y=1.02)

    path = STAGE1B / ("stage1b_results_compact.png" if compact else "stage1b_results.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
