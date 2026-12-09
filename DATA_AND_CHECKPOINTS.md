# Data and Checkpoint Manifest

Obtain datasets and pretrained checkpoints from their original providers.
The scripts load the resulting local files.

## Diffusion prior

Default path:

```text
models/diffusion_prior_256.pt
```

The checkpoint must be a PyTorch state dictionary compatible with
`configs/model_config.yaml`: 256x256 unconditional U-Net, 128 base channels,
one residual block, learned variance, and the listed attention/channel
settings.  A different local path may be supplied with `--model_path` or the
`MODEL_PATH` shell variable. The FFHQ demo uses `ffhq_10m.pt`. The
[DPS checkpoint instructions](https://github.com/DPS2022/diffusion-posterior-sampling#2-download-pretrained-checkpoint)
link to that file.

## Nonlinear-blur prior

Required only by `configs/nonlinear_deblur_config.yaml`:

```text
models/nonlinear_blur_prior.pth
```

This file must contain the pretrained KernelWizard state expected by
`bkse/options/generate_blur/default.yml`. See the
[KernelWizard repository](https://github.com/VinAIResearch/blur-kernel-space-exploring)
for the upstream model.  Change the `pretrained` field when
using a different local path.

## CelebA images

Prepare 256x256 RGB images from the appropriate evaluation split.

Default root:

```text
data/celeba/
```

The loader recursively reads JPG files, sorts full paths lexicographically, and
processes the first `--num_images` files.  Images are converted to RGB and
normalized from `[0,1]` to `[-1,1]`.

## FFHQ images

Prepare 256x256 RGB images from the [FFHQ dataset](https://github.com/NVlabs/ffhq-dataset).

Default root:

```text
data/ffhq/
```

The loader recursively reads PNG files and uses the same deterministic ordering
and normalization as CelebA.  Use `--dataset_name ffhq --data_root PATH`.

## M4Raw MRI

Default root:

```text
data/m4raw/
```

Expected files are paired HDF5 volumes whose stems differ by `T1` versus `T2`.
Each file must contain:

```text
kspace: complex array [slices, coils, height, width]
```

The T2 volume is reconstructed.  For pair index `i`, the loader selects slice
`i mod number_of_slices`, estimates coil sensitivity maps from the fully
sampled k-space, and generates a deterministic mask with center fraction 0.08 and seed `i`.
`MRI_ACCELERATION` sets the nominal acceleration of the supplemental
mask generator to 4 or 8. It keeps a central band and samples the remaining
columns at the requested rate.  The returned dictionary includes the reference RSS image,
undersampled RSS image, masked k-space, coil maps, mask, and normalization
bounds required by `sample_condition_mri.py`.

## Clinical CT

The camera-ready CT experiment uses AAPM LDCT data and a Radon operator.
The CT input wrapper and Radon pipeline are outside this supplement.
