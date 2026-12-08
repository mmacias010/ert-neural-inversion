"""Compute the coverage mask of a dataset's survey and save it as ``<data dir>/coverage.npz``.

The survey, mesh and grid are read from the first shard, so the mask always
matches the data. Run once per dataset directory (CPU, about a minute):

    .venv\\Scripts\\python.exe make_coverage.py data/c1
"""

from __future__ import annotations

import os

os.environ["DEEPERT_ENABLE_FLOAT64"] = "1"
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
from pathlib import Path
import time

import numpy as np

from deepert.dataset.generate import FlatLineSetup
from deepert.dataset.geology import GeologyConfig
from deepert.supervised.coverage import save_coverage, survey_coverage


def _settings(shard: Path) -> tuple[FlatLineSetup, GeologyConfig]:
    with np.load(shard) as stored:
        setup = json.loads(str(stored["setup"]))
        config = json.loads(str(stored["config"]))
    setup = FlatLineSetup(**{k: tuple(v) if isinstance(v, list) else v for k, v in setup.items()})
    config = GeologyConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config.items()})
    return setup, config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir")
    args = parser.parse_args()
    shards = sorted(Path(args.data_dir).glob("*.npz"))
    shards = [s for s in shards if s.name != "coverage.npz" and ".partial" not in s.name]
    if not shards:
        raise SystemExit(f"no shards in {args.data_dir}")
    setup, config = _settings(shards[0])

    started = time.time()
    coverage = survey_coverage(setup, config)
    path = save_coverage(args.data_dir, coverage)
    mask = coverage["mask"]
    print(f"{path}: {mask.sum()} of {mask.size} output cells covered ({mask.mean():.1%}), "
          f"{time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
