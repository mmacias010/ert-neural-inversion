"""Train a supervised inversion network on a dataset group, then evaluate it on the test split.

    .venv\\Scripts\\python.exe train_network.py ersinvnet --data data/c1 --out runs/c1_ersinvnet
    .venv\\Scripts\\python.exe train_network.py ersinvnet --limit-train 256 --limit-val 64 --epochs 2 --base-channels 16   # quick CPU check

``--resume`` continues from ``<out>/last.pt``
after a job hits its time limit. Evaluation alone: ``--eval-only``.
"""

from __future__ import annotations

import os

# deepert imports JAX through its forward solver; keep it off the GPU that PyTorch trains on.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
from dataclasses import fields

from deepert.supervised.train import TrainConfig, evaluate_run, train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("network", choices=["ersinvnet"])
    parser.add_argument("--out", default=None, help="run directory (default runs/<data name>_<network>)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--rescore", action="store_true",
                        help="recompute metrics from <out>/eval_test/predictions.npz (implies --eval-only)")
    defaults = TrainConfig()
    for item in fields(TrainConfig):
        if item.name == "network":
            continue
        parser.add_argument("--" + item.name.replace("_", "-"), type=type(getattr(defaults, item.name)),
                            default=getattr(defaults, item.name))
    args = parser.parse_args()
    config = TrainConfig(**{item.name: getattr(args, item.name) for item in fields(TrainConfig)})
    out = args.out or os.path.join("runs", f"{os.path.basename(os.path.normpath(config.data))}_{config.network}")

    if not (args.eval_only or args.rescore):
        train(config, out, device=args.device, resume=args.resume, log=lambda m: print(m, flush=True))
    if not args.no_eval:
        evaluate_run(out, device=args.device, rescore=args.rescore, log=lambda m: print(m, flush=True))
        print(f"summary: {os.path.join(out, 'eval_test', 'summary.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
