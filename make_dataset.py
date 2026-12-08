"""Generate the flat, fixed-survey dataset group (C1) as compressed shards.

Samples ``START`` to ``START + COUNT - 1`` are split into shards of
``--shard-size`` and simulated in parallel, one forward operator per worker.
Each sample's seed is its index, so runs over different ranges never repeat a
model, and shards that already exist are skipped, so a resubmitted job resumes.

    .venv\\Scripts\\python.exe make_dataset.py START COUNT [--workers N] [--shard-size N] [--out DIR]

Use ``--workers`` to simulate shards in parallel (one per core).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# The flat-ground solver otherwise runs in float32, which puts up to ~2.5% error
# on deep dipole-dipole measurements. deepert fixes its precision when first
# imported, so this has to come before any deepert import.
os.environ["DEEPERT_ENABLE_FLOAT64"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

from deepert.dataset.generate import FlatLineSetup, Simulator, shard_path, solver_dtype
from deepert.dataset.geology import GeologyConfig

_simulator: Simulator | None = None


def _run_shard(job: tuple[str, int, int]) -> tuple[str, float]:
    """Worker: build the simulator on first use, then write one shard."""

    global _simulator
    out_dir, start, stop = job
    if _simulator is None:
        _simulator = Simulator(FlatLineSetup(), GeologyConfig())
    started = time.time()
    path = _simulator.write_shard(shard_path(out_dir, _simulator.setup.name, start, stop), range(start, stop))
    return str(path), time.time() - started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--out", default=os.path.join("data", FlatLineSetup().name))
    args = parser.parse_args()
    if solver_dtype() != "float64":
        raise RuntimeError(f"forward solver precision is {solver_dtype()}, expected float64; "
                           "was deepert imported before make_dataset set DEEPERT_ENABLE_FLOAT64?")

    stop = args.start + args.count
    jobs = [
        (args.out, first, min(first + args.shard_size, stop))
        for first in range(args.start, stop, args.shard_size)
    ]
    pending = [job for job in jobs if not shard_path(job[0], FlatLineSetup().name, job[1], job[2]).exists()]
    print(f"{len(jobs)} shards for samples {args.start}-{stop - 1}; "
          f"{len(jobs) - len(pending)} already exist, {len(pending)} to write with {args.workers} workers")

    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_shard, job) for job in pending]
        for done, future in enumerate(as_completed(futures), start=1):
            path, seconds = future.result()
            print(f"[{done}/{len(pending)}] {path} ({seconds:.0f} s)", flush=True)
    print(f"finished in {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
