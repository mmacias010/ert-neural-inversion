"""Mesh-convergence spot check on generated dataset shards.

Re-simulates randomly chosen stored samples on a finer simulation mesh and
compares with the apparent resistivity in the shards. Large differences mean the
stored data depend on the mesh, i.e. carry numerical error the networks would
learn as if it were physics. Each sample is also described by its strong surface
contacts (fault traces, outcropping layer edges), the main known cause.

The survey, mesh and geology settings are read from the shards, so the coarse
side is exactly what was generated; only the fine mesh is solved, in float64.

    .venv\\Scripts\\python.exe mesh_convergence.py DATA_DIR [--samples 60] [--refine 2] [--workers 4]

Writes ``inr_results/dataset_<name>/mesh_convergence.json`` and prints a summary.
``--refine 2`` halves the cell size in x and depth (about 3x as many cells, as the
outer padding is graded); a sample takes ~10-20 s on one core at that level.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ["DEEPERT_ENABLE_FLOAT64"] = "1"     # before any deepert import; see make_dataset.py

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from check_dataset import STRONG_CONTACT, nearest_electrode, surface_contacts
from deepert.dataset.generate import FlatLineSetup, Simulator
from deepert.dataset.geology import GeologyConfig
from inr_benchmark import RESULTS

_fine: Simulator | None = None


def _tuples(values: dict) -> dict:
    """JSON turns tuples into lists; the frozen dataclasses want tuples back."""

    return {key: tuple(value) if isinstance(value, list) else value for key, value in values.items()}


def _init(setup: dict, config: dict, refine: int) -> None:
    global _fine
    fine_setup = dict(setup, cells_per_spacing=setup["cells_per_spacing"] * refine,
                      cell_depth=setup["cell_depth"] / refine)
    _fine = Simulator(FlatLineSetup(**_tuples(fine_setup)), GeologyConfig(**_tuples(config)))


def _fine_rhoa(seed: int) -> np.ndarray:
    return _fine.simulate(seed)[1]


def load_samples(data_dir: Path, name: str, seeds: list[int]) -> tuple[dict, dict, dict[int, tuple]]:
    """Stored rhoa and parameters for ``seeds``, read only from the shards that hold them."""

    wanted, found, setup, config, electrodes = set(seeds), {}, None, None, None
    for path in sorted(data_dir.glob(f"{name}_*.npz")):
        if ".partial" in path.name:
            continue
        first, last = (int(part) for part in path.stem.split("_")[-1].split("-"))
        if not any(first <= seed <= last for seed in wanted):
            continue
        shard = np.load(path)
        setup = setup or json.loads(str(shard["setup"]))
        config = config or json.loads(str(shard["config"]))
        electrodes = shard["electrodes"] if electrodes is None else electrodes
        params = json.loads(str(shard["params"]))
        dtype = str(shard["solver_dtype"]) if "solver_dtype" in shard.files else "float32 (unrecorded)"
        for index, seed in enumerate(shard["seeds"].tolist()):
            if seed in wanted:
                found[seed] = (shard["rhoa"][index].astype(float), params[index], dtype)
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"{len(missing)} seeds not found in {data_dir}, e.g. {sorted(missing)[:5]}")
    setup["electrodes_x"] = np.asarray(electrodes)[:, 0].tolist()
    return setup, config, found


def summarize(rows: list[dict]) -> dict:
    def share(selected, key, threshold):
        return f"{sum(r[key] > threshold for r in selected)}/{len(selected)}"

    near = lambda r, lo, hi: r["strong_contact_distance"] is not None and lo <= r["strong_contact_distance"] < hi
    groups = {
        "strong contact 0-0.25 m from an electrode": [r for r in rows if near(r, 0.0, 0.25)],
        "strong contact 0.25-0.5 m": [r for r in rows if near(r, 0.25, 0.5)],
        "strong contact 0.5 m or more": [r for r in rows if near(r, 0.5, np.inf)],
        "no strong surface contact": [r for r in rows if r["strong_contact_distance"] is None],
    }
    return {
        "samples": len(rows),
        "any_measurement_over_10pct": share(rows, "n_over_10pct", 0),
        "any_measurement_over_5pct": share(rows, "n_over_5pct", 0),
        "median_of_per_sample_median_pct": round(100 * float(np.median([r["median"] for r in rows])), 3),
        "median_of_per_sample_p95_pct": round(100 * float(np.median([r["p95"] for r in rows])), 2),
        "worst_max_pct": round(100 * max(r["max"] for r in rows), 1),
        "by_contact": {label: {"samples": len(group), "any_over_10pct": share(group, "n_over_10pct", 0),
                               "worst_max_pct": round(100 * max((r["max"] for r in group), default=0.0), 1)}
                       for label, group in groups.items()},
        "worst_seeds": [r["seed"] for r in sorted(rows, key=lambda r: -r["max"])[:10]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir")
    parser.add_argument("--name", default="c1")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--refine", type=int, default=2, help="divide cell size in x and depth by this")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rng", type=int, default=2026, help="seed for choosing which samples to check")
    parser.add_argument("--seeds", type=int, nargs="+", help="check these samples instead of random ones")
    parser.add_argument("--out", help="output JSON (default inr_results/dataset_<name>/mesh_convergence.json)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.seeds:
        seeds = sorted(set(args.seeds))
    else:
        shards = sorted(p for p in data_dir.glob(f"{args.name}_*.npz") if ".partial" not in p.name)
        available = np.concatenate([np.load(p)["seeds"] for p in shards])
        seeds = sorted(np.random.default_rng(args.rng).choice(available, args.samples, replace=False).tolist())
    setup, config, stored = load_samples(data_dir, args.name, seeds)
    electrodes_x = np.asarray(setup.pop("electrodes_x"))
    line_length = setup["spacing"] * (setup["n_electrodes"] - 1)

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(setup, config, args.refine)) as pool:
        fine = dict(zip(seeds, pool.map(_fine_rhoa, seeds)))

    rows = []
    for seed in seeds:
        coarse, params, dtype = stored[seed]
        err = np.abs(coarse / fine[seed] - 1.0)
        contacts = surface_contacts(params, line_length, setup["cell_depth"])
        strong = [nearest_electrode(x, electrodes_x) for x, jump in contacts if jump >= STRONG_CONTACT]
        rows.append({
            "seed": seed, "background": params["background"]["kind"], "anomaly_class": params["anomaly_class"],
            "stored_dtype": dtype,
            "contacts": [(x, jump, nearest_electrode(x, electrodes_x)) for x, jump in contacts],
            "strong_contact_distance": min(strong) if strong else None,
            "median": float(np.median(err)), "p95": float(np.percentile(err, 95)), "max": float(err.max()),
            "n_over_5pct": int((err > 0.05).sum()), "n_over_10pct": int((err > 0.10).sum()),
        })

    summary = summarize(rows)
    summary.update(refine=args.refine, stored_dtypes=sorted({r["stored_dtype"] for r in rows}))
    out = Path(args.out) if args.out else RESULTS / f"dataset_{args.name}" / "mesh_convergence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "samples": rows}, indent=1))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
