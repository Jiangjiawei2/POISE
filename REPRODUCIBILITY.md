# Experiments

## Face restoration

Use 256×256 RGB images. The FFHQ loader reads PNGs from [FFHQ](https://github.com/NVlabs/ffhq-dataset). The CelebA loader reads JPGs from [CelebA-HQ](https://github.com/switchablenorms/CelebAMask-HQ). The loaders sort paths and take the first `NUM_IMAGES` images, so use the intended evaluation subset when comparing scores.

```bash
export MODEL_PATH=./models/ffhq_10m.pt
export DATA_ROOT=./data/ffhq DATASET_NAME=ffhq NUM_IMAGES=1

bash scripts/run_restoration_suite.sh
bash scripts/run_unknown_noise_suite.sh
```

The first script runs super-resolution, deblurring, inpainting, denoising, phase retrieval, and blind deblurring with turbulence. The second runs 4× super-resolution and nonlinear deblurring with Gaussian, impulse, and speckle noise. Both scripts require the KernelWizard checkpoint for the nonlinear deblurring run. For CelebA-HQ, set `DATASET_NAME=celeba` and point `MODEL_PATH` and `DATA_ROOT` to the corresponding weights and images.

## MRI

Download multi-coil data from [M4Raw](https://doi.org/10.5281/zenodo.8056074). Put paired T1 and T2 `.h5` files with 256×256 slices in the same folder. The filenames should differ only by `T1` versus `T2`. The loader reads a complex `kspace` array with shape `[slices, coils, height, width]`, reconstructs one T2 slice per pair, and creates a mask using the nominal acceleration.

```bash
MODEL_PATH=./models/mri_prior.pt MRI_DATA_ROOT=./data/m4raw MRI_ACCELERATION=4 \
  bash scripts/run_mri.sh
```

Supply an MRI checkpoint compatible with [the 256×256 U-Net](configs/model_config.yaml) and set `MRI_ACCELERATION=8` for the other mask. The MRI probe used a diffusion prior fine-tuned on M4Raw. The project does not have a public download link for that checkpoint.

## DDIM settings

The scripts use 10 DDIM steps, three differentiable calls per iteration, up to 800 Adam iterations at `0.005`, fixed fusion at `0.5`, and ALES. On the 1,000-step linear schedule, the warmed state for `--iter_step 3` lies at index 200. The three retained reverse calls correspond to the paper's `0.3T` notation.

- `POISE_WARM_START=0` starts from noise.
- `POISE_USE_EXTRAPOLATION=0` turns off data-consistency fusion in the standard DDIM path.
- `POISE_USE_ALES=0` enables fixed-budget evaluation. The standard DDIM path then selects the highest reference PSNR along the trajectory. Use `--iter 333 --iter_step 3` for 999 differentiable calls.

The CT and EDM runners are outside this release. The EDM appendix uses NVIDIA's FFHQ-64 checkpoints with [VP](https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-ffhq-64x64-uncond-vp.pkl) and [VE](https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-ffhq-64x64-uncond-ve.pkl) preconditioning.
