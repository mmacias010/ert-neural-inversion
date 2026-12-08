# Supervised ERT inversion networks: comparison and implementation plan

Miranda Macias · DRAFT, updated after discussion with Zhengyang (October 2026)

Four supervised networks to compare on the shared dataset (see `group3_dataset_spec.md`). Two reference papers inform the design but are not compared: CNN-3D-ERT (dataset strategy) and RDON (survey and scale independence).

## Decisions so far

- **Network B is the Aleardi et al. CNN,** reimplemented faithfully (DCT compression + 1-D CNN).
- **One network for all surveys.** Each network is trained once per dataset group, on every survey in that group, and never retrained per survey configuration. The comparison therefore tests survey generalization directly.
- **2D profiles** (see the dataset spec).

## At a glance

| | A. ERSInvNet | B. Aleardi CNN | C. Hybrid ViT | D. ERT-TransNet |
|---|---|---|---|---|
| **Paper** | Liu et al., IEEE TGRS 2020 | Aleardi, Vinciguerra & Hojat, J. Appl. Geophys. 2021 | Yin et al., JGR: MLC 2025 | Pu et al., Measurement 2026 |
| **Input** | Pseudosection image (2 arrays) + tier map, 3 × 64 × 304 | Flattened pseudosection → 1-D DCT, 150 coefficients | Pseudosection rendered as RGB image, 744 × 154 | Point cloud of (x, y, log ρₐ), padded to 570 + mask |
| **Output** | Image, 64 × 304 | 4 × 5 2-D DCT coefficients of the model | Image, 744 × 154, 8-bit grayscale | log ρ at query points (x, z) |
| **Architecture** | U-Net, 64 → 1024 channels, residual blocks | 2 Conv1d blocks + fully connected | Conv patch embedding (16 × 16, dim 64), 4 transformer encoders × 4 heads, transposed-conv decoder | 6-layer × 8-head Transformer encoder → CLS token (128) → MLP decoder on [x, z, CLS] |
| **Loss** | Depth-weighted MSE + α·TV | RMSE on coefficients | MSE | RMSE on log₁₀ ρ |
| **Handles a new survey without retraining?** | Only via interpolation to its fixed grid | Only via interpolation to a fixed grid before the DCT | Only via interpolation to its fixed grid | **Yes** (point cloud + mask) |
| **Original dataset** | 36,214; homogeneous background, 1–3 rectangles or staircase bodies, 6 fixed values | 20,000 Gaussian random fields | 1–5 rectangles, homogeneous background | 10,000; 1–2 conductive anomalies of 5 shape types |
| **Public code** | None found | None found (Matlab) | **Yes**: Figshare notebooks, CC BY 4.0 (doi:10.6084/m9.figshare.28746353) | None; data on request |
| **Implementation effort** | Medium (fully specified) | Low (tiny network) | Low–medium (adapt notebooks) | Low (small, fully specified, uses pyGIMLi) |

## Changes needed for a fair comparison

Each paper evaluated under its own preprocessing, metrics and baselines, so their published numbers are not comparable. In the benchmark, every network gets:

1. **The same data:** identical train/validation/test samples, from the shared dataset.
2. **The same normalization:** one global log₁₀ scale for inputs and outputs. **Never per-sample min/max that includes the true model.** (The ViT's colormap does this; see below.)
3. **The same output:** log₁₀ ρ on one fixed output grid in normalized coordinates, so every method is scored on identical cells.
4. **The same tuning budget:** hyperparameters chosen on the validation set with an equal number of trials per network. Early stopping on validation loss for all.
5. **The same metrics:** coverage-masked log-RMSE, SSIM, IoU, centroid error, recovered magnitude, data misfit after re-forward-modeling, and runtime. Reported per structure class and per anomaly type.
6. **Multiple seeds:** at least 3 training seeds per network, reporting mean ± SD.

### Per-network adaptations

**A. ERSInvNet**
- Rebuild the input at the dataset's grid size; keep the tier-map channel (a depth-level positional encoding).
- Keep depth weighting and the TV term (β = 1, λ = 8, α = 0.2 as starting values).
- Replace "dBw" noise with the dataset's relative-% noise.

**B. Aleardi CNN (decided: faithful reimplementation)**
- Rebuild the published pipeline: flattened pseudosection → 1-D DCT → 2 Conv1d blocks → fully connected → 2-D DCT coefficients of the model → inverse DCT onto the shared output grid for scoring.
- Pooling uses stride 1, and the convolutions use no padding (Linear input 1420 = 10 × 142 for the original 150 data coefficients). Layer sizes change with the number of retained coefficients.
- **Variable surveys:** interpolate each pseudosection onto one fixed grid before flattening, so the DCT input always has the same length. One network covers every survey in a group.
- **Decision needed:** how many model coefficients to keep. The original 4 × 5 can't represent sharp boundaries by design, so B would mainly test a "compressed-output" approach. Keeping more coefficients makes it more competitive on blocky targets but less faithful.

**C. Hybrid ViT**
- Keep the architecture; **replace the input**. Use single-channel log ρₐ on a fixed grid instead of a colormap-rendered RGB image. The paper's colormap range is min/max over *both* true and apparent resistivity, so the input encodes the answer.
- Predict log ρ directly instead of 8-bit grayscale (removes the 256-level limit).
- Train with the same data and schedule as everyone else. The paper trained its baselines on 1–2-target subsets only, while the ViT got the full 1→5 curriculum.

**D. ERT-TransNet**
- Extend each point's features from (x, y, log ρₐ) to the four electrode positions (x_A, x_B, x_M, x_N), plus elevations with topography, plus log ρₐ. This covers any array type, which the original pseudosection position does not.
- Keep per-sample coordinate normalization: DC resistivity is exactly scale-invariant (scaling every length by k leaves ρₐ unchanged), so nothing physical is lost.
- Use a grouped train/validation split. The paper's random sample-level split put augmented copies of the same measurement on both sides.

### Feeding variable-survey data to fixed-size networks (A, B, C)

Networks A–C need a fixed-size input (B because its DCT input length is fixed). **Decided: one network per dataset group, trained on all its surveys; no per-survey retraining.** So for groups with varying surveys:
- Interpolate each pseudosection onto one fixed grid in normalized coordinates (horizontal position along the line, pseudo-depth relative to line length), as CNN-3D-ERT and the ViT do.
- Add a **mask channel** marking where real data exist.
- D takes the measurements directly and needs no interpolation.

This makes survey generalization part of what is measured. D is designed for it; A–C depend on the interpolation, so the comparison also tests how much information that step loses.

## Baselines from Stage 1 (proposed)

On a subset of the test set (e.g. 200 samples):
- **TV inversion**, λ chosen on the validation set. None of the four papers compared against a tuned conventional inversion.
- **Fourier-feature INR** from Stage 1 (per-dataset, physics-fitted), on a smaller subset (~50) since each run takes ~10 min.

These connect the existing Groups 1–2 work to the supervised comparison, and answer whether trained networks actually beat a well-tuned TV.

## Open questions for Zhengyang

1. Should TV and the Fourier INR be included as baselines on a test subset?
2. The RDON code has no license. Can we read and adapt it, or should we contact the authors first?
3. Should we ask the ERSInvNet and ERT-TransNet authors for code before reimplementing?
4. For the Aleardi CNN, keep the original 4 × 5 model coefficients, or retain more so it can represent sharper structure?
