# Neural reparameterization for ERT inversion

Benchmarking deep-learning frameworks for electrical resistivity tomography
(ERT) inversion, holding the physics fixed and changing only how the subsurface
model is represented.

Miranda Macias, University of Texas at El Paso
RESESS internship 2026, hosted by the University of Iowa

**Status: work in progress.** The project has two parts:

| part | approach | status |
|---|---|---|
| Stage 1 | neural networks fitted to one dataset at a time, inside a physics-based inversion | complete; results below |
| Group 3 | supervised networks trained on a large synthetic dataset | in progress; see [Current work](#current-work-group-3-supervised-benchmark) |

---

## The question

ERT inversion is underdetermined: 35 measurements constrain roughly 1000 mesh
cells, so many different subsurface models reproduce the same surface data. To
choose one, an inversion must assume something about the ground. Conventional
methods impose smoothness explicitly through a regularization term.

This work asks whether a **neural network's architecture** can supply that
assumption instead. The physics-based forward solver is unchanged; the only
substitution is the model description. Instead of one resistivity value per mesh
cell, a network maps position to resistivity and the inversion optimizes network
weights:

```
conventional :  m (one value per cell)  ->  G(m)  ->  predicted data
neural       :  (x, z) -> f_theta -> m  ->  G(m)  ->  predicted data
```

In Stage 1 there is no pre-training and no database. Each inversion fits one
dataset from scratch, in the deep-image-prior sense.

## Seven methods, identical conditions

Same forward solver, mesh, survey (16-electrode Wenner, 35 measurements), noise
(1.5%), starting model, and stopping rule. All compared at **matched data fit**
(chi^2 = 1), not matched iteration count.

**Group 1 — conventional, explicit regularization**
smooth-L2 · total variation

**Group 2 — neural, optimized per dataset**
ReLU · tanh · SIREN · Fourier-feature · CNN deep image prior

## Main results

Full write-ups in [`docs/`](docs/). Headline findings:

**Configuration dominated the comparison more than architecture did.** Under a
shared network capacity and iteration budget, total variation appeared ~50% more
accurate than any network. Six conclusions drawn under that protocol turned out
to measure the shared setting rather than the architecture — including one
network reported as unable to fit the data at all, which fits 5/5 seeds once its
learning-rate schedule is not derived from a budget chosen for a different
method.

**Configuration can be chosen without ground truth — for some architectures.**
Selecting capacity, frequency scale, and budget on a separate calibration target
reproduced ground-truth-tuned accuracy exactly for the Fourier network (0.4046
and 0.5451 against 0.405 and 0.545), which then matched TV on the hillslope
target. The same protocol cost SIREN 18.6% and moved TV by nothing measurable.

**Fitting the data is not recovering the model.** Two models at identical
chi^2 = 1 predicted data within 1.46% of each other — below the 1.5% measurement
noise — while differing by 1.34 in log-RMS and carrying model errors of 0.731 and
1.221. Average error and anomaly geometry also converge differently: the leading
network matched TV on model error while placing anomaly centroids 2.8x farther
from truth.

## Current work: Group 3 supervised benchmark

The second part compares supervised inversion networks: each is trained on many
synthetic subsurface models and their simulated surveys, then predicts a
resistivity section directly from new data. The goal is to compare published
architectures on identical data, splits, noise and metrics.

- **Dataset:** random layered and faulted geology with buried anomalies,
  simulated with the same 2.5D finite-element solver. The first group, C1, uses
  flat ground and one fixed survey: 48 electrodes, Wenner and dipole-dipole,
  1,026 measurements per sample. Specification and status:
  [`docs/group3_dataset_spec.md`](docs/group3_dataset_spec.md).
- **Loader:** an 80/10/10 train/validation/test split assigned by seed, noise
  added at load time (0–10%), one shared normalization, and metrics reported
  over the whole section and over a coverage mask of the cells the survey
  actually resolves.
- **Networks:** ERSInvNet (a U-Net on pseudosection images) is implemented and
  runs end to end. Next: the Aleardi CNN, ERT-TransNet and a hybrid vision
  transformer. See [`docs/group3_network_comparison.md`](docs/group3_network_comparison.md).
- **Not yet reportable:** the 10,000-sample C1 pilot has a known forward-modeling
  error where strong resistivity contrasts reach the surface, so results on it
  validate the pipeline only. The full 30,000-sample set waits on that fix.

## Install

Requires Python >= 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mmacias010/ert-neural-inversion.git
cd ert-neural-inversion
uv sync
uv run pytest                         # check the install
```

### Hardware

Everything runs on an ordinary laptop. No cluster or GPU is required.

- **Neural-inversion benchmark** (the results above): CPU only. The smoke test
  takes minutes. The full Stage 1b sweep is 287 runs and took a few hours on
  40 cores, so on a laptop expect it to run overnight or longer. The number
  after `stage1b.py all` is the worker count; set it to your core count.
- **Supervised network training** (`train_network.py`, in progress): uses an
  NVIDIA GPU automatically if PyTorch can see one, otherwise the CPU (slowly).
  Train in float32; consumer GPUs are much slower in float64.

On Windows, `uv sync` installs the CPU-only PyTorch build. To use an NVIDIA GPU,
replace it with a CUDA build:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu126 --reinstall
uv run python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

## Reproducing

```bash
uv run python step0_regression.py     # regression gate -- run this first
uv run python inr_benchmark.py smoke  # quick single-architecture check

uv run python stage1b.py all 8        # probe -> capacity -> tune -> eval -> conventional (8 workers)
uv run python stage1b_geometry.py     # IoU, centroid error, SSIM, magnitude
uv run python overfit_check.py        # does optimizing past the noise level hurt?
```

Group 3 synthetic dataset and supervised network (work in progress). A small
end-to-end run, all on CPU:

```bash
uv run python make_dataset.py 0 100 --workers 4 --out data/c1      # 100 samples (seeds 0-99), ~5 min
uv run python check_dataset.py data/c1                             # integrity checks and figures
uv run python make_coverage.py data/c1                             # coverage mask, needed for evaluation
uv run python train_network.py ersinvnet --data data/c1 --limit-train 64 --limit-val 16 --epochs 2 --base-channels 16   # quick check
```

The full C1 set is 10,000 samples (about 9 core-hours to simulate); a real
ERSInvNet training run took about 20 minutes on a data-center GPU.

## Layout

| path | contents |
|---|---|
| `deepert/inr/` | architectures, physics-coupled training loop, targets |
| `deepert/dataset/` | random subsurface models for the supervised-inversion dataset (in progress) |
| `deepert/supervised/` | data loader, ERSInvNet, training and evaluation for the supervised network (in progress) |
| `docs/` | methods, Stage 1 and Stage 1b results, dataset spec, draft conclusions |
| `inr_results/` | saved runs, including recovered resistivity fields |
| `*.py` | benchmark harnesses and analysis scripts |
| `tests/` | regression and smoke tests |

Architectures live in [`deepert/inr/networks.py`](deepert/inr/networks.py); the
training loop that couples Torch autograd to the NumPy/SciPy forward solver is in
[`deepert/inr/train.py`](deepert/inr/train.py).

## Attribution

The `deepert/` forward-modelling and inversion library — everything outside
`deepert/inr/`, `deepert/dataset/` and `deepert/supervised/` — was developed by
**Hang Chen's group at the University of Iowa** and is vendored here so this
repository runs standalone. It is their work, not mine.

My contribution is the neural reparameterization layer (`deepert/inr/`), the
synthetic-dataset generator (`deepert/dataset/`), the supervised-training
pipeline (`deepert/supervised/`), the benchmark harnesses, the analysis
scripts, and the write-ups in `docs/`.

`resistivity_models_2d/` contains a single ParFlow-derived timestep used as an
evaluation target, included with permission; the raw simulation output stays in
the group's repository.

## Caveats

Synthetic data are generated with the same mesh and solver used to invert them
(an *inverse crime*). Every method inherits that bias identically, so it is fair
for ranking them, but these numbers are not evidence about absolute inversion
accuracy on field data.

Five seeds resolve differences above ~0.09 in model error. Several reported gaps
are smaller than that and are stated as ties.

## Acknowledgements

Hang Chen, Zhengyang Fang, Weiyu Guo, and Chen Xiong at the University of Iowa.

This work was conducted as part of the RESESS (Research Experiences in Solid
Earth Sciences for Students) internship program, supported by the NSF National
Geophysical Facility operated by EarthScope Consortium (NSF award 2435260).
