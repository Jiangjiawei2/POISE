# Reproducibility Map

All commands assume execution from the repository root.  Replace data/checkpoint
paths locally.  `--num_images 1` is appropriate for verification; use the paper
subset size for aggregate results.

## Core paper configuration

The common frozen configuration is encoded in `scripts/common_env.sh` and the
entry-point defaults:

```text
DDIM steps=10, differentiable calls=3, max iterations=800, state LR=0.005
ALES=(W=10, delta_v=1e-3, tau=1e-3, P=20, E_min=30)
```

With the 1,000-step linear schedule, `--timestep 10 --iter_step 3`
makes three differentiable calls and uses a warmed state at original DDPM
index 200. The paper denotes this three-call setting as `0.3T`; the state
index and the count of reverse calls represent different quantities.

## Face restoration

| Paper task | Task configuration | Entry point |
|---|---|---|
| 4x super-resolution | `configs/super_resolution_config.yaml` | `ffhq_sample_condition.py` |
| 8x super-resolution | `configs/super_resolution_8x_config.yaml` | `ffhq_sample_condition.py` |
| Gaussian deblurring | `configs/gaussian_deblur_config.yaml` | `ffhq_sample_condition.py` |
| Motion deblurring | `configs/motion_deblur_config.yaml` | `ffhq_sample_condition.py` |
| Inpainting | `configs/inpainting_config.yaml` | `ffhq_sample_condition.py` |
| Denoising | `configs/denoising_config.yaml` | `ffhq_sample_condition.py` |
| Nonlinear deblurring | `configs/nonlinear_deblur_config.yaml` | `ffhq_sample_condition.py` |
| Phase retrieval | `configs/phase_retrieval_config.yaml` | `ffhq_sample_condition.py` |
| BID with turbulence | `configs/turbulence_config.yaml` | `ffhq_sample_condition.py` |

The normal-scale suite is `scripts/run_restoration_suite.sh`.  Turbulence uses
the dedicated `POISE_Turbulence` path, which jointly optimizes the equilibrium
state, blur kernel, and tilt map.  The data-consistency fusion coefficient is
fixed at `POISE_FUSION_WEIGHT=0.5`; values outside `(0, 1]` are rejected.
The turbulence path uses the same stopped-gradient correction as the DDIM
core so that it can run with PyTorch's grid sampler. The phase-retrieval
example uses the same DDIM-compatible conditioning as the linear tasks.

## Unknown-noise robustness

`scripts/run_unknown_noise_suite.sh` evaluates 4x super-resolution and nonlinear
deblurring under Gaussian, impulse, and speckle corruption.  The noise type and
reported intensity are passed explicitly through `--noise_type` and
`--noise_scale`; no method is given the clean image for the ALES stop decision.

## MRI acceleration

Use:

```bash
MRI_ACCELERATION=4 bash scripts/run_mri.sh
MRI_ACCELERATION=8 bash scripts/run_mri.sh
```

The entry point is `sample_condition_mri.py`, the task configuration is
`configs/mri_acceleration_config.yaml`, and the data format is documented in
`DATA_AND_CHECKPOINTS.md`.

## Mechanism and matched-compute checks

- Full POISE: default environment.
- Without ALES: `POISE_USE_ALES=0`. Historical fixed-budget output uses
  the best reference PSNR across the optimization trajectory.
- Cold start: `POISE_WARM_START=0`.
- Without data-consistency fusion: `POISE_USE_EXTRAPOLATION=0`.
- Approximately 999 differentiable denoiser evaluations:
  `POISE_USE_ALES=0 --iter 333 --iter_step 3`.

The starting-index sweep is obtained by changing `--iter_step` while keeping
the measurement, seed, and all other settings fixed.

## Outputs and aggregation

Each run writes an output directory with files such as the following.

```text
outputs/.../
  input/
  label/
  recon/
  recon_poise_results/
  progress/
  psnr_logs/
  metrics_results.csv
  tensorboard_logs/
```

`metrics_results.csv` contains per-image PSNR, SSIM, and LPIPS. The face-restoration CSV also includes execution time.
Aggregate mean and standard deviation are written to the run log and
TensorBoard.
