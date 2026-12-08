"""Gallery of sampled subsurface models: one panel per background x anomaly class.

A visual check on the generator in deepert/dataset/geology.py. The numbers are
tested in tests/test_geology.py; whether the models look geological is a
judgement made by eye, so rerun this with a different first seed to see others.

Panels show the electrode spread (x from 0 to 1) down to 1.5 times the depth of
investigation, which is marked with a dashed line. Axes are in units of the
line length, so the picture is the same for any electrode spacing.

    .venv\\Scripts\\python.exe geology_samples.py [first_seed]
"""

from __future__ import annotations

import sys

import numpy as np

from deepert.dataset import ANOMALY_CLASSES, BACKGROUNDS, GeologyConfig, regular_grid, sample_model
from inr_benchmark import RESULTS

NX, NZ = 320, 80
VMIN, VMAX = 0.0, 4.5      # log10 ohm-m; the confirmed ranges reach about -0.7 and 5


def main(argv: list[str]) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_seed = int(argv[0]) if argv else 0
    config = GeologyConfig()
    depth = 1.5 * config.doi
    grid = regular_grid(NX, NZ, depth)

    fig, axes = plt.subplots(len(BACKGROUNDS), len(ANOMALY_CLASSES),
                             figsize=(3.3 * len(ANOMALY_CLASSES), 1.35 * len(BACKGROUNDS)),
                             squeeze=False, constrained_layout=True)
    image = None
    for row, background in enumerate(BACKGROUNDS):
        for col, anomalies in enumerate(ANOMALY_CLASSES):
            seed = first_seed + row * len(ANOMALY_CLASSES) + col
            model = sample_model(seed, config, background=background, anomalies=anomalies)
            values = model.log10_resistivity(grid).reshape(NZ, NX)

            ax = axes[row][col]
            image = ax.imshow(values, extent=(0.0, 1.0, depth, 0.0), cmap="turbo",
                              vmin=VMIN, vmax=VMAX, interpolation="nearest")
            ax.axhline(config.doi, color="white", linestyle="--", linewidth=0.8)
            ax.text(0.99, 0.95, f"seed {seed}", transform=ax.transAxes, ha="right", va="top", fontsize=6,
                    bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1.0})
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_yticks([0.0, 0.1, 0.2])
            ax.tick_params(labelsize=7)
            if row == 0:
                ax.set_title(anomalies, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{background}\ndepth / L", fontsize=9)
            else:
                ax.set_yticklabels([])
            if row < len(BACKGROUNDS) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("x / L", fontsize=8)

    colorbar = fig.colorbar(image, ax=axes, fraction=0.012, pad=0.01, extend="both")
    colorbar.set_label("log$_{10}$ resistivity ($\\Omega$m)", fontsize=9)

    path = RESULTS / "geology" / f"geology_samples_seed{first_seed}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
