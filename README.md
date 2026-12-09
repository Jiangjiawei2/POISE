# POISE

*Start Where Signal Meets Noise: Equilibrium-State Optimization for Diffusion-Based Inverse Problems* · AAAI 2027

POISE reconstructs an image from its measurements by optimizing an intermediate state of a pretrained diffusion model. Starting where signal and noise have similar strength leaves a short DDIM trajectory to optimize. ALES decides when to stop.

## Installation

Run these commands from the repository root on Linux with an NVIDIA GPU. The example uses Python 3.10 and the PyTorch 2.1.1 CUDA 12.1 build. For another CUDA build, use the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v211).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install "numpy<2" -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## Download the weights

| Task | Checkpoint | Download |
| --- | --- | --- |
| FFHQ restoration and the demo | `ffhq_10m.pt` · unconditional FFHQ-256 diffusion prior from DPS | [DPS weights](https://drive.google.com/drive/folders/1jElnRoFv7b31fG0v6pTSQkelbSX3xGZh) |
| CelebA-HQ restoration | `celebahq_p2.pt` · unconditional CelebA-HQ-256 diffusion prior from P2 | [Checkpoint folder](https://drive.google.com/drive/folders/15sp0fzSvITsu77ZETEaJf6y9G3HJAjai) · [P2 project](https://github.com/jychoi118/P2-weighting#pre-trained-models) |
| Nonlinear deblurring | `GOPRO_wVAE.pth` · KernelWizard blur model, used alongside the diffusion prior | [VinAI weights](https://drive.google.com/file/d/1vRoDpIsrTRYZKsOMPNbPcMtFDpCT6Foy/view) |

Both face priors use the unconditional 256×256 U-Net in [`configs/model_config.yaml`](configs/model_config.yaml). Set `MODEL_PATH` for the shell scripts or pass `--model_path` to the Python entry points. For nonlinear deblurring, save the KernelWizard file as `models/nonlinear_blur_prior.pth` or set its path in [`bkse/options/generate_blur/default.yml`](bkse/options/generate_blur/default.yml).

## Run one image

Download `ffhq_10m.pt` from the table. Replace `/path/to/downloads` with the folder that contains it.

```bash
mkdir -p models data/ffhq
cp /path/to/downloads/ffhq_10m.pt models/
curl -fL https://raw.githubusercontent.com/DPS2022/diffusion-posterior-sampling/main/data/samples/00003.png \
  -o data/ffhq/00003.png
MODEL_PATH=./models/ffhq_10m.pt DATA_ROOT=./data/ffhq DATASET_NAME=ffhq \
  bash scripts/run_quick_demo.sh
```

The demo runs 4× super-resolution on one image and writes the reconstruction and `metrics_results.csv` under `outputs/`. Torchvision fetches [AlexNet weights](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) for LPIPS on first use. Without those weights, reconstruction still runs and LPIPS is reported as `NaN`.

See the [experiment guide](REPRODUCIBILITY.md) for data downloads, restoration sweeps, MRI setup, and the DDIM settings.
