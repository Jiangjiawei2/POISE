"""POISE variant for blind image deblurring with atmospheric turbulence."""

import os

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from util.algo.utils import ESWithWMV, compute_metrics
from util.img_utils import clear_color


def _env(name: str, default: str) -> str:
    return os.environ.get(f"POISE_{name}", os.environ.get(f"SESD_{name}", default))


def POISE_Turbulence(
    model,
    sampler,
    measurement_cond_fn,
    ref_img,
    y_n,
    device,
    model_config,
    measure_config,
    task_config,
    operator,
    fname,
    kernel_ref,
    iter_step=3,
    iteration=800,
    denoiser_step=10,
    lr=0.005,
    out_path="./outputs/",
    mask=None,
    random_seed=None,
    writer=None,
    img_index=None,
    loss_fn_alex=None,
    **kwargs,
):
    """Jointly optimize the equilibrium state, blur kernel, and tilt map."""

    if random_seed is not None:
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random_seed)

    kernel_size = int(task_config["kernel_size"])
    state = torch.randn(
        (1, 3, model_config["image_size"], model_config["image_size"]),
        device=device,
    )

    if _env("WARM_START", "1").lower() in {"1", "true", "yes", "on"}:
        with torch.no_grad():
            for timestep in range(denoiser_step - 1, iter_step - 1, -1):
                time = torch.tensor([timestep], device=device)
                state, _ = sampler.p_sample(
                    model=model,
                    x=state,
                    t=time,
                    measurement=y_n,
                    measurement_cond_fn=measurement_cond_fn,
                    mask=mask,
                )

    state = state.detach().clone().requires_grad_(True)
    kernel_logits = torch.zeros(
        (1, kernel_size * kernel_size), device=device, requires_grad=True
    )
    tilt = (torch.randn(
        (1, 2, model_config["image_size"], model_config["image_size"]),
        device=device,
    ) * 0.01).requires_grad_(True)
    fusion_weight = float(_env("FUSION_WEIGHT", "0.5"))
    if not 0.0 < fusion_weight <= 1.0:
        raise ValueError("POISE_FUSION_WEIGHT must lie in (0, 1].")

    optimizer = torch.optim.Adam(
        [
            {"params": state, "lr": lr},
            {"params": kernel_logits, "lr": 1e-1},
            {"params": tilt, "lr": 1e-7},
        ]
    )
    fidelity = nn.L1Loss().to(device)

    use_ales = _env("USE_ALES", "1").lower() in {"1", "true", "yes", "on"}
    stopper = None
    if use_ales:
        stopper = ESWithWMV(
            window_size=int(_env("ALES_WINDOW", "10")),
            var_threshold=float(_env("ALES_VAR_THRESHOLD", "1e-3")),
            alpha=float(_env("ALES_ALPHA", "1e-3")),
            patience=int(_env("ALES_PATIENCE", "20")),
            min_epochs=int(_env("ALES_MIN_EPOCHS", "30")),
            verbose=False,
        )

    final_sample = state
    final_kernel = torch.softmax(kernel_logits, dim=1).view(
        1, 1, kernel_size, kernel_size
    )
    final_metrics = None
    psnrs = []

    progress = tqdm(range(iteration), desc=f"POISE turbulence image {img_index or 0}")
    for epoch in progress:
        optimizer.zero_grad()
        decoded = state
        for timestep in range(iter_step - 1, -1, -1):
            time = torch.tensor([timestep], device=device)
            decoded, _ = sampler.p_sample(
                model=model,
                x=decoded,
                t=time,
                measurement=y_n,
                measurement_cond_fn=measurement_cond_fn,
                mask=mask,
            )
        decoded = decoded.clamp(-1, 1)

        kernel = torch.softmax(kernel_logits, dim=1).view(
            1, 1, kernel_size, kernel_size
        )
        # Match the detached data-consistency correction in the POISE core.
        # The outer fidelity loss updates the state, kernel, and tilt.
        correction_input = decoded.detach().requires_grad_(True)
        measured = operator.forward(correction_input, kernel.detach(), tilt.detach())
        measurement_norm = torch.linalg.norm(y_n - measured)
        measurement_grad = torch.autograd.grad(measurement_norm, correction_input)[0]
        reconstruction = decoded - (1.0 - fusion_weight) * measurement_grad

        loss = fidelity(operator.forward(reconstruction, kernel, tilt), y_n)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            final_sample = reconstruction.detach()
            final_kernel = kernel.detach()
            final_metrics = compute_metrics(
                sample=final_sample,
                ref_img=ref_img,
                device=device,
                loss_fn_alex=loss_fn_alex,
            )
            current_psnr = float(final_metrics.get("psnr", float("nan")))
            psnrs.append(current_psnr)
            progress.set_postfix(
                loss=float(loss.item()),
                fusion=fusion_weight,
                psnr=current_psnr,
            )
            if writer is not None and img_index is not None:
                writer.add_scalar(
                    f"POISE_Turbulence/Image_{img_index}/Loss", loss.item(), epoch
                )
                writer.add_scalar(
                    f"POISE_Turbulence/Image_{img_index}/PSNR", current_psnr, epoch
                )
            if stopper is not None and stopper(
                epoch, final_sample, float(loss.item())
            ):
                break

    recon_dir = os.path.join(out_path, "recon_poise_turbulence")
    os.makedirs(recon_dir, exist_ok=True)
    import matplotlib.pyplot as plt

    plt.imsave(os.path.join(recon_dir, fname), clear_color(final_sample))
    plt.imsave(
        os.path.join(recon_dir, f"kernel_{fname}"),
        final_kernel.squeeze().cpu().numpy(),
        cmap="gray",
    )
    if kernel_ref is not None:
        plt.imsave(
            os.path.join(recon_dir, f"kernel_reference_{fname}"),
            kernel_ref.detach().squeeze().cpu().numpy(),
            cmap="gray",
        )

    return final_sample, final_metrics, {"psnrs": psnrs}

