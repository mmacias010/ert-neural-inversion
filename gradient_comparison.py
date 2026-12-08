"""Does the exact gradient change the Stage 1b results?

``fit_inr`` has always used the normal-sensitivity Jacobian (``gradient="jacobian"``),
which is an approximation of the gradient of the misfit it minimizes: on the
benchmark case it is 16-45% off finite differences, mostly in the outer-boundary
cells. ``gradient="vjp"`` is the exact adjoint gradient (<0.5% off).

This reruns the Stage 1b evaluation -- same tuned settings, budgets, step sizes,
held-out targets and seeds, read from ``inr_results/stage1b/eval.json`` -- once
with each gradient, paired by seed, and reports:

  * model error at the chi^2 = 1 snapshot (the Stage 1b primary metric)
  * iterations to reach chi^2 = 1, and how many runs reached it at all
  * whether the architecture ranking changes, i.e. whether any conclusion moves
  * a reproducibility check: the "jacobian" reruns against the stored Stage 1b
    rows (expected identical on the machine and environment that produced them)

    python gradient_comparison.py smoke  [n_jobs]   # 4 short runs (~5 min), checks the pipeline
    python gradient_comparison.py run    [n_jobs]   # 100 runs (~35 min on 40 cores)
    python gradient_comparison.py report            # reprint from the saved json
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

import numpy as np
import torch

from capacity_sweep import budget_for, size_kwargs
from deepert.inr import build_network, count_parameters, fit_inr, seed_networks
from inr_benchmark import CHI2_TARGET, GAMMA, RESULTS, build_case, mean_std, model_errors

torch.set_num_threads(1)

GRADIENTS = ("jacobian", "vjp")
STAGE1B_EVAL = RESULTS / "stage1b" / "eval.json"
OUT = RESULTS / "gradient_comparison"


def stage1b_jobs() -> tuple[list[dict], dict]:
    """The exact Stage 1b eval runs: one spec per (arch, target, seed)."""

    stored = json.loads(STAGE1B_EVAL.read_text(encoding="utf-8"))
    specs = []
    for row in stored["rows"]:
        specs.append({
            "arch": row["arch"],
            "hparams": json.loads(row["hparams"]),
            "lr": row["lr"],
            "width": row["width"],
            "target": row["target"],
            "seed": row["seed"],
            "n_iters": row["n_iters"],
            "step_size": row["step_size"],
        })
    stored_by_key = {(r["arch"], r["target"], r["seed"]): r for r in stored["rows"]}
    return specs, stored_by_key


def run_one(spec: dict, gradient: str) -> dict:
    """One inversion; mirrors ``stage1b.run_one`` with the gradient made explicit."""

    torch.set_num_threads(1)
    base = {**spec, "hparams": json.dumps(spec["hparams"], sort_keys=True),
            "params": budget_for(spec["width"]), "gradient": gradient}
    case = build_case(spec["target"], spec["seed"])
    try:
        seed_networks(spec["seed"])
        net = build_network(spec["arch"], log_rho_mean=case["log_rho_mean"],
                            **size_kwargs(spec["arch"], spec["width"]), **spec["hparams"])
        result = fit_inr(
            case["forward"], net, case["coords"], case["obs_log"], case["data_std"],
            n_iters=spec["n_iters"], lr=spec["lr"], step_size=spec["step_size"], gamma=GAMMA,
            snapshot_at_chi2=CHI2_TARGET, gradient=gradient,
        )
        snapshot = result["snapshot_log_resistivity"]
        rmse = rmse_full = None
        if snapshot is not None:
            rmse_full, rmse = model_errors(np.exp(snapshot), case["true_rho"], case["mask"])
        return {**base, "status": "ok", "n_params": count_parameters(net),
                "rmse": rmse, "rmse_full": rmse_full,
                "iters_to_chi2": result["snapshot_iteration"],
                "chi2": result["chi2"], "elapsed": result["elapsed"],
                "resistivity": np.exp(snapshot).tolist() if snapshot is not None else None}
    except Exception as error:
        return {**base, "status": "diverged", "error": f"{type(error).__name__}: {error}",
                "n_params": None, "rmse": None, "rmse_full": None, "iters_to_chi2": None,
                "chi2": None, "elapsed": None, "resistivity": None}
    finally:
        case["forward"].close()


def _call(args: tuple) -> dict:
    return run_one(*args)


def run_all(jobs: list[tuple], n_jobs: int) -> list[dict]:
    print(f"  {len(jobs)} runs on {n_jobs} workers")
    t0 = time.time()
    # Longest runs first so the last wave is not one slow straggler.
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][0]["n_iters"] * jobs[i][0]["width"])
    rows: list[dict | None] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = {i: pool.submit(_call, jobs[i]) for i in order}
        for done, i in enumerate(order, 1):
            rows[i] = futures[i].result()
            if done % max(1, len(jobs) // 10) == 0 or done == len(jobs):
                print(f"    {done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"  done in {time.time() - t0:.0f}s\n")
    return rows  # type: ignore[return-value]


def _fmt(mean: float, sd: float, digits: int = 3) -> str:
    if not np.isfinite(mean):
        return "never fit"
    return f"{mean:.{digits}f} +-{sd:.{digits}f}"


def report(payload: dict) -> None:
    rows = payload["rows"]
    stored = {tuple(k.split("|")[:2]) + (int(k.split("|")[2]),): v
              for k, v in payload.get("stage1b", {}).items()}
    targets = sorted({r["target"] for r in rows})
    archs = sorted({r["arch"] for r in rows})

    def group(arch: str, target: str, gradient: str) -> list[dict]:
        return [r for r in rows if r["arch"] == arch and r["target"] == target and r["gradient"] == gradient]

    for target in targets:
        print(f"=== {target} " + "=" * 86)
        print(f"{'':8s} | {'model error at chi2=1':^43s} | {'iterations to chi2=1':^27s} | {'reached':^9s}")
        print(f"{'arch':8s} | {'jacobian':>17s} {'vjp':>17s} {'paired':>7s} | {'jacobian':>13s} {'vjp':>13s} | {'jac':>4s} {'vjp':>4s}")
        print("-" * 98)
        means = {g: {} for g in GRADIENTS}
        for arch in archs:
            jac, vjp = group(arch, target, "jacobian"), group(arch, target, "vjp")
            if not jac and not vjp:
                continue
            m_j, s_j = mean_std([r["rmse"] for r in jac])
            m_v, s_v = mean_std([r["rmse"] for r in vjp])
            means["jacobian"][arch], means["vjp"][arch] = m_j, m_v
            i_j, si_j = mean_std([r["iters_to_chi2"] for r in jac])
            i_v, si_v = mean_std([r["iters_to_chi2"] for r in vjp])
            # Paired by seed: same network init and noise, only the gradient differs.
            by_seed = {r["seed"]: r for r in vjp}
            diffs = [by_seed[r["seed"]]["rmse"] - r["rmse"] for r in jac
                     if r["rmse"] is not None and r["seed"] in by_seed and by_seed[r["seed"]]["rmse"] is not None]
            paired = f"{np.mean(diffs):+.3f}" if diffs else "-"
            n_j = sum(r["iters_to_chi2"] is not None for r in jac)
            n_v = sum(r["iters_to_chi2"] is not None for r in vjp)
            print(f"{arch:8s} | {_fmt(m_j, s_j):>17s} {_fmt(m_v, s_v):>17s} {paired:>7s} "
                  f"| {_fmt(i_j, si_j, 0):>13s} {_fmt(i_v, si_v, 0):>13s} | {n_j:>2d}/{len(jac)} {n_v:>2d}/{len(vjp)}")
        print("  (paired = mean over seeds of vjp minus jacobian error; negative means the exact gradient is better)")
        for gradient in GRADIENTS:
            ranked = sorted((a for a in means[gradient] if np.isfinite(means[gradient][a])),
                            key=lambda a: means[gradient][a])
            print(f"  ranking, {gradient:8s}: " + " < ".join(ranked))
        print()

    if stored:
        compared = mismatched = 0
        worst = 0.0
        for r in rows:
            if r["gradient"] != "jacobian":
                continue
            old = stored.get((r["arch"], r["target"], r["seed"]))
            if old is None:
                continue
            compared += 1
            a, b = r["rmse"], old["rmse"]
            if (a is None) != (b is None) or r["iters_to_chi2"] != old["iters_to_chi2"]:
                mismatched += 1
            elif a is not None:
                worst = max(worst, abs(a - b))
                mismatched += a != b
        print(f"Reproducibility: {compared} jacobian reruns vs stored Stage 1b rows, "
              f"{mismatched} differ (largest model-error difference {worst:.2e}).")
        if mismatched:
            print("  Differences are expected on a different machine or library versions; on the setup")
            print("  that produced eval.json they should be zero.")

    elapsed = {g: [r["elapsed"] for r in rows if r["gradient"] == g and r["elapsed"]] for g in GRADIENTS}
    if all(elapsed.values()):
        print(f"Mean run time: jacobian {np.mean(elapsed['jacobian']) / 60:.1f} min, "
              f"vjp {np.mean(elapsed['vjp']) / 60:.1f} min")


def save(payload: dict, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {path}")


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    if mode == "report":
        report(json.loads((OUT / "comparison.json").read_text(encoding="utf-8")))
        return 0

    specs, stored = stage1b_jobs()
    if mode == "smoke":
        # The two fastest-converging architectures, one target and seed, a short budget
        # that still reaches chi^2 = 1 (Stage 1b: ~120 and ~450 iterations).
        specs = [{**s, "n_iters": 800} for s in specs
                 if s["arch"] in ("siren", "fourier") and s["target"] == "blocks" and s["seed"] == 10]
        name = "smoke"
        stored = {}
    elif mode == "run":
        name = "comparison"
    else:
        print(__doc__)
        return 1

    print(f"GRADIENT COMPARISON ({mode}) - Stage 1b eval settings, both gradients, paired by seed\n")
    rows = run_all([(spec, gradient) for spec in specs for gradient in GRADIENTS], n_jobs)
    payload = {
        "description": "Stage 1b eval rerun with gradient='jacobian' and gradient='vjp'",
        "rows": rows,
        "stage1b": {f"{a}|{t}|{s}": {"rmse": r["rmse"], "iters_to_chi2": r["iters_to_chi2"]}
                    for (a, t, s), r in stored.items()},
    }
    report(payload)
    save(payload, name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
