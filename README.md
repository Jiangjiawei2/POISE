# POISE

**Start Where Signal Meets Noise: Equilibrium-State Optimization for
Diffusion-Based Inverse Problems** · AAAI-27 · Paper 20061

Jiawei Jiang, Chang Yu, Kaihao Zhang, Yuchao Feng, Hong Qiu, Jianwei Zheng,
and Chunhua Shen.

POISE optimizes an intermediate state of a pretrained diffusion prior for
inverse problems. This repository is based on the July 2026 submission
supplement and includes fixes to the runnable entry points.

## What is included

- POISE equilibrium-state optimization and ALES adaptive stopping.
- DDPM sampling, measurement operators, metrics, and deterministic data loaders.
- Configurations for 4x/8x super-resolution, denoising, inpainting, Gaussian
  and motion deblurring, nonlinear deblurring, phase retrieval, turbulence, and
  multi-coil MRI acceleration.
- A one-image GPU demo and scripts for task sweeps.
- A claim-to-command map in `REPRODUCIBILITY.md`.

The source file `util/algo/sesd.py` retains an internal development filename for
backward compatibility.  Its `POISE`, `POISE_MRI`, and ALES paths implement the
DDIM implementation packaged with the submission.

## Environment

Use Python 3.10 and install the PyTorch and torchvision builds for your CUDA
version. The GPU demo was checked on an RTX A6000 with PyTorch 2.1.1 and CUDA
12.1. A Python 3.10 environment was also used for static validation and CPU
checks.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the static package checks before inference:

```bash
python scripts/validate_supplement.py
```

## Prepare local inputs

Create the following layout and place locally obtained files in it:

```text
models/
  diffusion_prior_256.pt
  nonlinear_blur_prior.pth       # only for nonlinear deblurring
data/
  celeba/                        # JPG images
  ffhq/                          # PNG images
  m4raw/                         # paired T1/T2 HDF5 volumes
```

See `DATA_AND_CHECKPOINTS.md` for formats.  Paths can be overridden from the
command line, so the files do not need to be copied into this directory.

## One-image demo

Run 4x super-resolution with one 256x256 FFHQ image and a compatible
pretrained checkpoint.

```bash
GPU_ID=0 \
MODEL_PATH=/path/to/ffhq_10m.pt \
DATA_ROOT=/path/to/ffhq256 \
DATASET_NAME=ffhq \
bash scripts/run_quick_demo.sh
```

Check `outputs/` for the reconstruction and a populated
`metrics_results.csv`. LPIPS uses pretrained AlexNet weights through
torchvision. If the weights are unavailable, POISE can still reconstruct
and reports LPIPS as `NaN`.

## Task sweeps

```bash
bash scripts/run_restoration_suite.sh
bash scripts/run_unknown_noise_suite.sh
MRI_ACCELERATION=4 bash scripts/run_mri.sh
MRI_ACCELERATION=8 bash scripts/run_mri.sh
```

Set local checkpoint and dataset paths before running. The MRI script uses
`MRI_DATA_ROOT`. Set `NUM_IMAGES` for a larger run. The default is one image
(or one paired MRI volume) per configuration.

The defaults used by all scripts are:

- total diffusion steps: 10;
- differentiable DDIM calls per iteration: 3;
- maximum optimization iterations: 800;
- Adam learning rate for the intermediate state: `5e-3`;
- reconstruction loss: L1;
- ALES: `W=10`, variance threshold `1e-3`, improvement threshold `1e-3`,
  patience `20`, and minimum iterations `30`;
- deterministic seed: `42 + image_index`.

The historical fixed-budget command (`POISE_USE_ALES=0`) selects the
highest-PSNR iterate using the reference image. Use its metrics only for
explicitly labeled best-over-trajectory evaluation. With ALES enabled, POISE
returns the stopping iterate. See [the reproducibility notes](REPRODUCIBILITY.md)
for the DDIM entry index and evaluation coverage.

## Expected hardware and runtime

The reported experiments used a single 48 GB GPU.  The one-image check is
intended only to verify installation and output generation.  Paper-scale runs
are substantially longer and require the corresponding evaluation subsets.

## Reproduction scope

The scripts cover the face-restoration tasks and the supplemental DDIM MRI
pipeline. Full camera-ready table reproduction requires the original test
subsets and experiment protocols. The CT and EDM pipelines, baseline
repositories, datasets, and checkpoints are outside this package. See
[inputs and checkpoints](DATA_AND_CHECKPOINTS.md) and
[third-party notices](THIRD_PARTY_NOTICES.md).
