"""Training and evaluation loop shared by the supervised networks.

The whole dataset is small (10,000 samples ~ 200 MB in float32), so it is
moved to the device once and batches are sliced from it; noise, log10,
normalization and the network's input format run on the device every batch.

Written for PyTorch 2.6 (Argon) as well as 2.12 (laptop): only APIs that exist
in both, checkpoints holding plain tensors and Python numbers so
``torch.load(weights_only=True)`` reads them.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from deepert.dataset.geology import ANOMALY_CLASSES, BACKGROUNDS
from deepert.supervised.data import (
    NOISE_LEVELS,
    Normalization,
    ShardSet,
    add_training_noise,
    noisy_fixed,
    validation_levels,
)
from deepert.supervised.metrics import anomaly_truth, evaluate


def strict_float32() -> None:
    """Keep float32 matmuls and convolutions in full float32 (no TF32) on Ampere GPUs such as the A40.

    PyTorch enables TF32 for cuDNN convolutions by default, which carries only
    10 mantissa bits; the comparison is specified in float32.
    """

    torch.set_float32_matmul_precision("highest")
    conv = getattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision", None)
    if conv is not None:                       # PyTorch >= 2.9
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    else:                                      # PyTorch 2.6
        torch.backends.cudnn.allow_tf32 = False


@dataclass
class TrainConfig:
    network: str = "ersinvnet"
    data: str = "data/c1"
    epochs: int = 200
    batch_size: int = 32
    optimizer: str = "adam"          # adam | sgd (the paper's: lr 0.1, momentum 0.9, wd 1e-4)
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 25               # early stopping, epochs without validation improvement
    lr_patience: int = 10            # halve the learning rate after this many
    seed: int = 0
    limit_train: int = 0             # >0: use only this many training samples (debugging)
    limit_val: int = 0
    base_channels: int = 64


def build(network: str, shards: ShardSet, device, base_channels: int = 64):
    """Model, input format and loss for one network."""

    grid = tuple(shards.setup["grid"])
    if network == "ersinvnet":
        from deepert.supervised.ersinvnet import ERSInvNet, ersinvnet_loss
        from deepert.supervised.formats import ERSInvNetInput

        fmt = ERSInvNetInput(shards.survey, grid, device=device)
        model = ERSInvNet(in_channels=fmt.channels, base=base_channels).to(device)
        return model, fmt, ersinvnet_loss
    raise ValueError(f"unknown network {network!r}")


def _rmse_log10(pred: torch.Tensor, target: torch.Tensor, norm: Normalization, mask=None) -> float:
    """Mean over samples of per-sample RMSE in log10 units, as in the test summary."""

    error = ((pred - target) * norm.std) ** 2                   # (n, 1, nz, nx)
    per_sample = error[..., mask].mean(dim=-1) if mask is not None else error.mean(dim=(-2, -1))
    return float(torch.sqrt(per_sample).mean())


def train(config: TrainConfig, out_dir: str | Path, device=None, resume: bool = False, log=print) -> Path:
    """Train one network; writes ``config.json``, ``log.csv``, ``best.pt`` and ``last.pt`` to ``out_dir``."""

    strict_float32()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    shards = ShardSet.load(config.data)
    train_rows = shards.indices("train")
    val_rows = shards.indices("val")
    if config.limit_train:
        train_rows = np.sort(rng.choice(train_rows, config.limit_train, replace=False))
    if config.limit_val:
        val_rows = val_rows[: config.limit_val]
    norm = shards.normalization(train_rows)
    coverage = _coverage_or_none(config.data)

    model, fmt, loss_fn = build(config.network, shards, device, config.base_channels)
    n_params = sum(p.numel() for p in model.parameters())
    meta = {
        "config": asdict(config),
        "normalization": norm.to_dict(),
        "n_train": int(len(train_rows)),
        "n_val": int(len(val_rows)),
        "n_parameters": int(n_params),
        "solver_dtype": shards.solver_dtype,
        "torch": torch.__version__,
        "device": str(device) + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""),
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    log(f"{config.network}: {n_params / 1e6:.1f} M parameters on {meta['device']}; "
        f"{len(train_rows)} train / {len(val_rows)} val; normalization {norm}")

    # Data on the device. Validation inputs are fixed: seed-determined level and realization.
    train_rhoa = torch.as_tensor(shards.rhoa[train_rows], device=device)
    train_label = torch.as_tensor(norm.label(shards.label[train_rows]), device=device)[:, None]
    val_noisy = noisy_fixed(shards.rhoa[val_rows], shards.seeds[val_rows], validation_levels(shards.seeds[val_rows]))
    val_input = torch.as_tensor(norm.log_rhoa(val_noisy).astype(np.float32), device=device)
    val_label = torch.as_tensor(norm.label(shards.label[val_rows]), device=device)[:, None]
    cov_t = None if coverage is None else torch.as_tensor(coverage, device=device)

    if config.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    elif config.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9, weight_decay=config.weight_decay)
    else:
        raise ValueError(f"unknown optimizer {config.optimizer!r}")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=config.lr_patience)
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)

    start_epoch, best, stale = 1, math.inf, 0
    if resume and (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["generator"].cpu())          # generator states are CPU byte tensors
        start_epoch, best, stale = int(state["epoch"]) + 1, float(state["best"]), int(state["stale"])
        log(f"resumed after epoch {start_epoch - 1} (best validation loss {best:.5f})")

    log_path = out / "log.csv"
    fields = ["epoch", "train_loss", "val_loss", "val_rmse_all", "val_rmse_covered", "lr", "seconds"]
    if start_epoch == 1:
        with log_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(fields)

    n = len(train_rows)
    for epoch in range(start_epoch, config.epochs + 1):
        started = time.time()
        model.train()
        order = torch.randperm(n, device=device, generator=generator)
        total, count = 0.0, 0
        for first in range(0, n, config.batch_size):
            batch = order[first:first + config.batch_size]
            if len(batch) < 2:              # BatchNorm needs more than one sample
                continue
            noisy = add_training_noise(train_rhoa[batch], generator)
            pred = model(fmt(norm.log_rhoa(noisy)))
            loss = loss_fn(pred, train_label[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            count += len(batch)
        if not math.isfinite(total):
            raise FloatingPointError(f"training loss is not finite in epoch {epoch}")

        val_loss, val_pred = _predict(model, fmt, loss_fn, val_input, val_label, config.batch_size)
        scheduler.step(val_loss)
        row = {
            "epoch": epoch,
            "train_loss": total / max(count, 1),
            "val_loss": val_loss,
            "val_rmse_all": _rmse_log10(val_pred, val_label, norm),
            "val_rmse_covered": _rmse_log10(val_pred, val_label, norm, cov_t) if cov_t is not None else float("nan"),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started,
        }
        with log_path.open("a", newline="") as handle:
            csv.writer(handle).writerow([f"{row[k]:.6g}" if isinstance(row[k], float) else row[k] for k in fields])

        improved = val_loss < best
        if improved:
            best, stale = val_loss, 0
            torch.save({"model": model.state_dict(), "epoch": epoch}, out / "best.pt")
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "generator": generator.get_state(),
                    "epoch": epoch, "best": best, "stale": stale}, out / "last.pt")
        log(f"epoch {epoch:4d}  train {row['train_loss']:.5f}  val {val_loss:.5f}  "
            f"rmse {row['val_rmse_all']:.4f} / covered {row['val_rmse_covered']:.4f}  "
            f"lr {row['lr']:.2e}  {row['seconds']:.1f} s{'  *' if improved else ''}")
        if stale >= config.patience:
            log(f"early stop: no validation improvement for {config.patience} epochs")
            break
    return out


@torch.no_grad()
def _predict(model, fmt, loss_fn, inputs, labels, batch_size):
    model.eval()
    preds, total = [], 0.0
    for first in range(0, len(inputs), batch_size):
        pred = model(fmt(inputs[first:first + batch_size]))
        preds.append(pred)
        if labels is not None:
            total += float(loss_fn(pred, labels[first:first + batch_size])) * len(pred)
    return total / len(inputs), torch.cat(preds)


def _coverage_or_none(data_dir):
    from deepert.supervised.coverage import load_coverage

    try:
        return load_coverage(data_dir)
    except FileNotFoundError:
        return None


# --- evaluation --------------------------------------------------------------


def _level_key(level: float) -> str:
    return f"noise_{int(round(level * 100)):02d}"


def evaluate_run(run_dir: str | Path, data: str | None = None, split: str = "test", device=None,
                 checkpoint: str = "best.pt", rescore: bool = False, log=print) -> dict:
    """Test-set metrics at each noise level, unmasked and over coverage.

    Writes ``<run>/eval_<split>/per_sample.csv`` (one row per sample and noise
    level), ``predictions.npz`` and ``summary.md``, and returns the summary
    table as a dict. ``rescore=True`` recomputes the metrics from an existing
    ``predictions.npz`` instead of running the network (no checkpoint or GPU needed).
    """

    strict_float32()
    run = Path(run_dir)
    meta = json.loads((run / "config.json").read_text())
    config = TrainConfig(**meta["config"])
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    shards = ShardSet.load(data or config.data)
    norm = Normalization(**meta["normalization"])
    from deepert.supervised.coverage import load_coverage

    coverage = load_coverage(data or config.data)
    rows = shards.indices(split)
    seeds = shards.seeds[rows]
    true = shards.label[rows].astype(np.float64)
    grid = tuple(shards.setup["grid"])
    doi = float(shards.config["doi"])
    truth = anomaly_truth([shards.params[r] for r in rows], grid, doi)
    out = run / f"eval_{split}"
    out.mkdir(exist_ok=True)

    if rescore:
        with np.load(out / "predictions.npz") as stored:
            if not np.array_equal(stored["seeds"], seeds):
                raise ValueError("stored predictions are for different samples than the current split")
            saved = {level: stored[_level_key(level)].astype(np.float64) for level in NOISE_LEVELS}
            timing = stored["seconds_per_sample"] if "seconds_per_sample" in stored.files else None
    else:
        model, fmt, _ = build(config.network, shards, device, config.base_channels)
        state = torch.load(run / checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        model.eval()

    records, preds_by_level, seconds = [], {}, {}
    for k, level in enumerate(NOISE_LEVELS):
        if rescore:
            pred = saved[level]
            seconds[level] = float(timing[k]) if timing is not None else float("nan")
        else:
            noisy = noisy_fixed(shards.rhoa[rows], seeds, level)
            inputs = torch.as_tensor(norm.log_rhoa(noisy).astype(np.float32), device=device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.time()
            _, pred = _predict(model, fmt, lambda *_: torch.zeros(()), inputs, None, 256)
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds[level] = (time.time() - started) / len(rows)
            pred = norm.to_log10(pred[:, 0].double().cpu().numpy())
        preds_by_level[level] = pred
        metrics = evaluate(pred, true, coverage, truth, doi)
        for i, row in enumerate(rows):
            record = {"seed": int(shards.seeds[row]), "noise": level,
                      "background": BACKGROUNDS[shards.background[row]],
                      "anomaly_class": ANOMALY_CLASSES[shards.anomaly_class[row]]}
            record.update({key: float(values[i]) for key, values in metrics.items()})
            records.append(record)
        log(f"noise {level:4.0%}: rmse {np.nanmean(metrics['rmse_all']):.4f} all, "
            f"{np.nanmean(metrics['rmse_covered']):.4f} covered; ssim {np.nanmean(metrics['ssim_covered']):.3f}; "
            f"iou {np.nanmean(metrics['iou_covered']):.3f}")

    with (out / "per_sample.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if not rescore:
        np.savez_compressed(out / "predictions.npz", seeds=seeds,
                            seconds_per_sample=np.asarray([seconds[l] for l in NOISE_LEVELS]),
                            **{_level_key(l): p.astype(np.float32) for l, p in preds_by_level.items()})

    # Reference: predicting the training mean everywhere.
    constant = np.full_like(true, norm.mean)
    reference = evaluate(constant, true, coverage, None)
    summary = _summarize(records, reference, seconds, meta, split)
    (out / "summary.md").write_text(summary["markdown"])
    _example_figure(out / "examples.png", shards, rows, preds_by_level, coverage)
    return summary


_METRICS = ("rmse", "mae", "ssim", "iou", "centroid_error", "magnitude")


def _summarize(records, reference, seconds, meta, split) -> dict:
    """Mean of every metric by noise level (all / covered), plus by class at 0% and 5% noise."""

    def mean(rows, key):
        values = np.asarray([r[key] for r in rows], dtype=float)
        return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")

    lines = [f"# {meta['config']['network']} on {meta['config']['data']} ({split} split)", "",
             f"{meta['n_train']} training samples, {meta['n_parameters'] / 1e6:.1f} M parameters, "
             f"forward data in {meta['solver_dtype']}, trained on {meta['device']} with torch {meta['torch']}.", "",
             "Metrics are means over samples. log10 errors in log10(ohm-m); centroid error in units of line "
             "length; anomaly metrics only over samples with bodies. `covered` = survey coverage mask.", "",
             f"Reference (predict the training mean everywhere): rmse {np.nanmean(reference['rmse_all']):.4f} all, "
             f"{np.nanmean(reference['rmse_covered']):.4f} covered.", ""]
    header = "| noise | " + " | ".join(f"{m} all | {m} cov" for m in _METRICS) + " | ms/sample |"
    lines += [header, "|" + "---|" * (2 * len(_METRICS) + 2)]
    table = {}
    for level in NOISE_LEVELS:
        subset = [r for r in records if r["noise"] == level]
        values = {f"{m}_{s}": mean(subset, f"{m}_{s}") for m in _METRICS for s in ("all", "covered")}
        table[level] = values
        cells = " | ".join(f"{values[f'{m}_all']:.4f} | {values[f'{m}_covered']:.4f}" for m in _METRICS)
        lines.append(f"| {level:.0%} | {cells} | {1000 * seconds[level]:.2f} |")
    for level in (0.0, 0.05):
        for group, names in (("background", BACKGROUNDS), ("anomaly_class", ANOMALY_CLASSES)):
            lines += ["", f"## By {group}, {level:.0%} noise", "",
                      "| class | n | rmse all | rmse cov | ssim cov | iou cov | magnitude cov |", "|---|---|---|---|---|---|---|"]
            for name in names:
                subset = [r for r in records if r["noise"] == level and r[group] == name]
                if subset:
                    lines.append(f"| {name} | {len(subset)} | {mean(subset, 'rmse_all'):.4f} | "
                                 f"{mean(subset, 'rmse_covered'):.4f} | {mean(subset, 'ssim_covered'):.3f} | "
                                 f"{mean(subset, 'iou_covered'):.3f} | {mean(subset, 'magnitude_covered'):.3f} |")
    return {"markdown": "\n".join(lines) + "\n", "table": table}


def _example_figure(path, shards, rows, preds_by_level, coverage, n=6):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = np.linspace(0, len(rows) - 1, n).astype(int)
    fig, axes = plt.subplots(n, 3, figsize=(13, 1.6 * n), squeeze=False)
    for k, pick in enumerate(picks):
        row = rows[pick]
        true = shards.label[row]
        vmin, vmax = float(true.min()), float(true.max())
        panels = [(true, "true"), (preds_by_level[0.0][pick], "0% noise"), (preds_by_level[0.05][pick], "5% noise")]
        for ax, (image, title) in zip(axes[k], panels):
            ax.imshow(image, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
            ax.contour(coverage, levels=[0.5], colors="w", linewidths=0.6)
            ax.set_xticks([]), ax.set_yticks([])
            p = shards.params[row]
            ax.set_title(f"seed {shards.seeds[row]} {p['background']['kind']}/{p['anomaly_class']}: {title}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
