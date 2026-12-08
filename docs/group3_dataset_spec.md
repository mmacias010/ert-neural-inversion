# Static ERT dataset: draft specification

Miranda Macias · DRAFT, updated after discussion with Zhengyang (October 2026) and after checking the C1 pilot (December 2026)

Synthetic dataset for comparing supervised ERT inversion networks (see `group3_network_comparison.md`). Follows Zhengyang's three levels of variability: geology (A), anomalies (B), acquisition and topography (C). Time-lapse data are a second stage and not covered here.

## Decisions so far

- **2D profiles** (2.5D forward modeling, as in the deepert solver).
- **Resistivity, contrast and size ranges** below are confirmed as reasonable.
- **30,000 samples per dataset group.**
- **Three acquisition groups:** C1 (flat, fixed survey), C2 (flat, varied survey) and C3 (topography, varied survey).
- **No existing group dataset or generator;** the generator is built from scratch in `deepert/dataset/`.

Items still marked "proposed" are open.

## Design principles

1. **Train on what you test.** CNN-3D-ERT trained on random fields and failed on simple layered models (R² = −1.94). The dataset must contain every structure class we evaluate on.
2. **Separate the sources of error.** Survey and topography variability are kept in separate groups, so errors from geology can be told apart from errors from acquisition.
3. **Avoid the inverse crime.** Data are simulated on a separate mesh, never on the output grid, and part of the test set may use a second solver.
4. **Store data in a survey-agnostic form.** Every measurement is saved with its four electrode positions, so any network can be fed from the same files.
5. **Keep data clean; add noise when loading.** Noise level becomes a training/testing choice, not a property baked into the files.

## Level A: background geology

Each sample draws one background class. Resistivities are drawn log-uniformly from 10–2000 Ω·m (confirmed).

| Class | Geometry parameters (proposed ranges) |
|---|---|
| **Layered** | 2–5 layers; interface depths 5–100% of the depth of investigation (DOI), at least 10% of DOI apart; interfaces parallel, flat or gently dipping (0–10°) |
| **Faulted** | Two homogeneous blocks of different resistivity juxtaposed across one planar fault; position anywhere along the central 80% of the line; dip 30–90° |
| **Layered + faulted** | Layered sequence offset by 1–2 faults; dip 30–90°; throw 5–50% of DOI, normal or reverse |

Neighbouring layers or blocks differ by at least a factor of 1.5 in resistivity (proposed), so every interface is a real contrast. "Faulted" and "layered + faulted" are kept distinct: the first is a single contact between two rock bodies, the second is a sequence displaced by faults.

**Texture (on by default, can be switched off):** a mild Gaussian random field (σ = 0.1 in log₁₀ ρ, correlation length 5% of the line) is added to every background, so no layer is perfectly uniform.

## Level B: local anomalies

| Type | Share | Parameters (proposed ranges) |
|---|---|---|
| **No anomaly** | 20% | — |
| **Rectangle** | 20% | |
| **Triangle** | 20% | |
| **Circle / ellipse** | 20% | |
| **Mixed (2–3 anomalies of any shape)** | 20% | No overlap |

For every anomaly (size and contrast ranges confirmed):
- **Centre:** horizontal position within the central 80% of the line; depth 5–80% of DOI
- **Size:** longest dimension 3–30% of line length, log-uniform so small anomalies are well represented (the ViT paper lost small targets)
- **Shape:** aspect ratio (longest / shortest) 1–3, log-uniform (proposed); triangles have a random apex position
- **Orientation:** 0–180°
- **Contrast:** log-uniform; conductive 0.02–0.5 × background, resistive 2–50 × background; 50/50 conductive/resistive. Measured against the background at the anomaly's centre, so each body has one uniform value
- **Mixed:** each body draws its own shape and contrast; bodies never overlap (enforced with enclosing circles)

Bodies near the surface are cut off at the ground, like an outcrop.

The "no anomaly" share stops networks from assuming every section contains a body.

## Level C: acquisition and topography

| Group | Topography | Survey | Purpose |
|---|---|---|---|
| **C1** | Flat | **Fixed:** 48 electrodes, 2 m spacing (94 m line); Wenner (a = 1–15, 360 measurements) + dipole-dipole (a = 1–3, n = 1–6, 666 measurements) = 1,026 measurements | Baseline; all four networks run unmodified |
| **C2** | Flat | **Variable** (below) | Acquisition generalization alone |
| **C3** | **Variable** | **Variable** | Topography + acquisition |

C2 (decided) isolates the survey's effect from the topography's.

**Variable survey ranges:**
- Electrodes: 24–96
- Spacing: 0.5–5 m (so line lengths ≈ 12–475 m)
- Arrays: **open** (Zhengyang: "maybe"). Until decided, C2 and C3 keep C1's Wenner + dipole-dipole and vary only electrode count, spacing and line length; adding Schlumberger or varying the mix can be switched on later.

Because DC resistivity is exactly scale-invariant (scaling all lengths by k leaves apparent resistivity unchanged), geology is defined **relative to line length and DOI**, not in metres. Varying the line length then tests whether networks handle different *relative* resolution, not just different numbers. The DOI is taken as one sixth of the line length (proposed), roughly right for Wenner and dipole-dipole and matching the ~20 m sensed by the current 120 m benchmark line.

**Topography (C3):**
- Smooth random profiles: sums of a few sinusoids or Gaussian bumps; maximum slope 0–30°
- Real terrain cross-sections from the ParFlow model (`deepert/workflows/terrain.py` already builds these meshes)

## Noise

- Added at load time as relative Gaussian noise per measurement: d_noisy = d_clean · (1 + η·ε), ε ~ N(0, 1)
- **Levels:** 0, 1, 3, 5, 10%
- **Training:** a random level per sample per epoch (so networks see the full range)
- **Testing:** each level reported separately

## Forward modeling

- **Solver:** deepert's 2.5D finite-element forward solver (`ERTForward2p5D`, from Hang Chen's group), the same one used in Stage 1.
- **Simulation mesh (C1):** triangulated grid with 0.5 m cells under the line down to 1.5 × DOI, coarsening outward to 200 m of padding (~29,000 cells). Each cell's resistivity is averaged over its area, not sampled at its centre, so a boundary crossing a cell counts in proportion.
- **Precision:** the forward solve runs in float64. deepert's flat-ground solver defaults to float32, which adds up to ~2.5% error to deep dipole-dipole measurements (small voltage differences), so `make_dataset.py` switches float64 on (`DEEPERT_ENABLE_FLOAT64=1`) and every shard records the precision used. The C1 pilot was generated before this change, in float32.
- **Accuracy check (C1):** against a mesh with 6× as many cells, most measurements agree within 0.3–3%. Anomalies are kept at least 1% of the line length below the surface, because a body touching an electrode made results mesh-dependent.
- **Accuracy problem (open):** strong contacts that reach the surface (fault traces, outcropping layer edges) still make some measurements mesh-dependent. In 60 random pilot samples, re-simulated on a mesh with 3× as many cells:
  - 17 of 60 had at least one measurement that changed by more than 10%, and 31 by more than 5%. The worst changed by 127%. Typical changes stay small: the median per sample is 0.15%.
  - The trigger is a strong contrast (3× or more) reaching the surface anywhere along the line. Contacts 0.5–1 m from the nearest electrode (one to two cells) gave errors above 10% as often as closer ones. Samples without one stayed within 11%.
  - In the whole pilot, 5,250 of 10,000 samples have such a contact.
  - The error can be seen in the data: apparent resistivity cannot fall far below the lowest resistivity in the model, yet in 613 pilot samples it is more than 1.5× below, and 580 of these have a strong surface contact. The worst (seed 9592) is 16× below.
  - So keeping contacts a cell away from electrodes would not be enough. Candidate fixes: refine the mesh near the surface, flag affected measurements, or keep strong contacts off the surface. Any fix should be checked by repeating the coarse-vs-fine comparison.
- **Second solver (open, Zhengyang: "maybe"):** generate part of the test set with **pyGIMLi** (already installed), an independent 2.5D finite-element code that refines its mesh around electrodes automatically. It would check that networks have not learned deepert-specific numerical quirks, and give an independent reference for the accuracy check above.
- **Output grid:** fixed in normalized coordinates, e.g. 128 × 32 cells spanning the line and down to the DOI

## Dataset size and splits

| Group | Pilot | Full (decided) |
|---|---|---|
| C1 | 10,000 | 30,000 |
| C2 | — | 30,000 |
| C3 | — | 30,000 |

- **Size study:** train on 10k / 20k / 30k subsets of each group, to show whether 30,000 is enough. CNN-3D-ERT was still improving at 30k, so this is worth reporting rather than assuming.
- **Standard split:** 80 / 10 / 10 per group, i.e. 24,000 / 3,000 / 3,000 (train / validation / test).
- **Held-out tests** (never seen in training):
  - one structure class (e.g. train without layered + faulted, test on it)
  - one anomaly shape (e.g. train without triangles)
  - unseen survey sizes (e.g. electrode counts outside the training range)
  - unseen topography (ParFlow terrain only in testing)

**Compute (measured for C1):** a forward solve for all 1,026 measurements takes about 3.2 s in float64 on the ~30,000-cell simulation mesh (2.65 s in float32; one core, Windows laptop). 10,000 samples is therefore roughly 9 core-hours, about 15 minutes on 40 cores (`make_dataset.py --workers 40`). A finer mesh near the surface will add to this: a mesh with 3× as many cells took 11–18 s per sample.

## File format

Compressed `.npz` shards of 250 consecutive samples, written by `make_dataset.py`. A sample's random seed is its index, so ranges never overlap and existing shards are skipped when a job is resubmitted.

| Field | Contents |
|---|---|
| `seeds` | Sample index = random seed, per sample |
| `label` | log₁₀ ρ on the 128 × 32 output grid (the training label), per sample |
| `rhoa` | Clean apparent resistivity for every measurement, per sample (noise is added when loading) |
| `params` | JSON: background class, anomaly types and all geometric parameters, per sample |
| `electrodes`, `abmn`, `array`, `geometric_factor` | Survey: electrode positions, A/B/M/N indices, array name and geometric factor per measurement |
| `setup`, `config` | JSON: survey and mesh settings, and the geology sampling ranges |
| `mesh_cells`, `solver_dtype` | Number of simulation-mesh cells; forward-solve precision (`float64`; pilot shards predate this field and were float32) |

About 19 kB per sample (≈ 190 MB per 10,000).

Every sample can be regenerated from its seed and the stored settings (to within solver round-off, which differs slightly between machines), and its true model rebuilt from `params` on any mesh or grid. That is why the resistivity on the simulation mesh is **not** stored: it would add ~120 kB per sample for something reproducible exactly. The **coverage mask** (output-grid cells the survey resolves) is computed once per dataset directory by `make_coverage.py` and stored next to the shards as `coverage.npz`; see `deepert/supervised/coverage.py` for the rule.

## Implementation order

1. Model generator for levels A and B, with unit tests and visual checks: **done** (`deepert/dataset/geology.py`, `tests/test_geology.py`, gallery from `geology_samples.py`)
2. C1 forward modeling, pilot of 10,000 samples: **done** (`deepert/dataset/acquisition.py`, `deepert/dataset/generate.py`, `make_dataset.py`). The pilot was run on Argon before the electrode-contact issue was settled, and in float32. It passed the integrity checks (no missing seeds, no invalid values, classes balanced; `check_dataset.py`, figures in `inr_results/dataset_c1/`). It carries the accuracy problem described under Forward modeling, so it serves for building the pipeline but not for reported results.
3. Noise-adding data loader and 80/10/10 split; train one network on the pilot to validate the pipeline end to end: **done** (`deepert/supervised/`: split, load-time noise and normalization in `data.py`, network input formats in `formats.py`, ERSInvNet in `ersinvnet.py`, metrics with and without the coverage mask in `metrics.py` and `coverage.py`, training and evaluation in `train.py`; entry points `make_coverage.py` and `train_network.py`; `tests/test_supervised.py`). ERSInvNet trained and evaluated on the pilot end to end. Because the pilot carries the contact error, these runs check the pipeline only and are not reported as results. Remaining loader work: held-out class sets and the 10k/20k/30k size-study subsets.
4. Fix the surface-contact accuracy problem and check it against a finer mesh; then the size study and the full C1 set, regenerated in float64
5. C2 and C3
6. Time-lapse dataset (stage 2)

## Open questions for Zhengyang

1. Should array type vary in C2/C3, or only electrode count, spacing and length? (Answer so far: "maybe".)
2. Use a second solver (pyGIMLi) for part of the test set? (Answer so far: "maybe".)
3. Are the geology geometry ranges (layer counts, fault dip and throw) and the defaults chosen in code reasonable: "faulted" as two blocks, DOI = L/6, neighbouring layers at least 1.5× apart, anomalies buried at least 1% of L?
4. Strong contacts reaching the surface make up to a quarter of samples carry some measurements that are off by more than 10% (see Forward modeling). A minimum distance from electrodes is not enough. Should we refine the mesh near the surface (more compute per sample), flag the affected measurements, or keep strong contacts from reaching the surface (less realistic geology)?
