import torch
import torch.nn as nn
import numpy as np
import os
import traceback
from tqdm import tqdm
import lpips
from util.algo.utils import ESWithWMV, compute_metrics as compute_metrics_util, log_metrics_to_tensorboard

try:
    import fastmri
except ImportError:
    fastmri = None


def _require_fastmri():
    if fastmri is None:
        raise ImportError("fastmri is required only for SESD MRI operators.")
    return fastmri

# --- Abstraction: Measurement Operator ---
class MeasurementOperator:
    """Base class for measurement operators in SESD."""
    def forward(self, x, mask=None):
        raise NotImplementedError
    
    def project(self, x, y, mask=None, alpha=None):
        """
        Projects x onto the measurement manifold defined by y.
        Returns the data consistency update v_k.
        """
        raise NotImplementedError

class StandardOperator(MeasurementOperator):
    """
    Standard operator for deblurring, super-resolution, inpainting.
    """
    def __init__(self, operator_module, device, mu=1.0):
        self.operator = operator_module
        self.device = device
        self.mu = torch.tensor(mu, device=device)

    def forward(self, x, mask=None):
        return self.operator.forward(x, mask=mask) if mask is not None else self.operator.forward(x)

    def project(self, x, y, mask=None, alpha=None):
        # Gradient descent based projection (for general linear/nonlinear problems)
        with torch.enable_grad():
            x_in = x.detach().clone().requires_grad_(True)
            Ax = self.forward(x_in, mask)
            
            # Using MSE-like gradient for stability
            loss = torch.linalg.norm(y - Ax)
            grad = torch.autograd.grad(loss, x_in)[0]
            
            v_k = x - self.mu * grad
        return v_k

class MRIOperator(MeasurementOperator):
    """
    MRI specific operator handling Multi-coil k-space data.
    """
    def __init__(self, device, k_under, mask_dc, csm, img_min, img_max):
        self.device = device
        self.k_under = k_under
        self.mask_dc = mask_dc
        self.csm = csm
        self.img_min = img_min
        self.img_max = img_max
        
        # Internal modules
        self.dc_layer = DC_layer_CSM().to(device)
        self.mri_fwd = mri_forward().to(device)

    def forward(self, x, mask=None):
        return self.mri_fwd(x, self.mask_dc, self.csm, self.img_min, self.img_max)

    def project(self, x, y, mask=None, alpha=None):
        # Data Consistency Layer
        # Note: x is [B, C, H, W]. MRI code uses x[:, 0:1, ...]
        x_single = x[:, 0:1, :, :]
        v_k_single = self.dc_layer(x_single, self.k_under, self.mask_dc, self.csm, self.img_min, self.img_max)
        
        # Broadcast back to C channels if necessary (e.g. for model input)
        v_k = v_k_single.repeat(1, x.shape[1], 1, 1).contiguous()
        return v_k


# --- Core Algorithm: SESD ---
def SESD_Core(
    model, sampler, measurement_cond_fn, ref_img, y_n,
    model_config, operator: MeasurementOperator, fname,
    iter_step, iteration, denoiser_step, lr, out_path,
    loss_fn_alex, device, mask_sampling=None, random_seed=None,
    writer=None, img_index=None
):
    """
    SESD: Score Evolved Shortcut Diffusion.
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(random_seed)
        np.random.seed(random_seed)

    def poise_env(name, default):
        return os.environ.get(f"POISE_{name}", os.environ.get(f"SESD_{name}", default))

    use_ales = poise_env("USE_ALES", "1").lower() in {"1", "true", "yes", "on"}
    ales_window = int(poise_env("ALES_WINDOW", "10"))
    ales_var_threshold = float(poise_env("ALES_VAR_THRESHOLD", "1e-3"))
    ales_alpha = float(poise_env("ALES_ALPHA", "1e-3"))
    ales_patience = int(poise_env("ALES_PATIENCE", "20"))
    ales_min_epochs = int(poise_env("ALES_MIN_EPOCHS", "30"))
    # Component-attribution ablation switches (default = full SESD behavior).
    use_extrap = poise_env("USE_EXTRAPOLATION", "1").lower() in {"1", "true", "yes", "on"}
    warm_start = poise_env("WARM_START", "1").lower() in {"1", "true", "yes", "on"}
    save_psnr_log = poise_env("SAVE_PSNR_LOG", "1").lower() in {"1", "true", "yes", "on"}
    fusion_weight = float(poise_env("FUSION_WEIGHT", "0.5"))
    if not 0.0 < fusion_weight <= 1.0:
        raise ValueError("POISE_FUSION_WEIGHT must lie in (0, 1].")

    # Setup Logging
    algo_name = "SESD"
    if writer and img_index is not None:
        config_text = (f'Algorithm: {algo_name}\nIterations: {iteration}\nLR: {lr}\n'
                       f'Shortcut Step t*: {iter_step}\nTotal Steps T: {denoiser_step}\n'
                       f'ALES enabled: {use_ales}\nFixed fusion weight: {fusion_weight}')
        writer.add_text(f'{algo_name}/Image_{img_index}/Config', config_text, 0)

    # 1. Initialize Z at t* (Shortcut)
    # We perform forward diffusion from random noise to reach the state at t*.
    
    Z_channels = 3 # Standard
    Z = torch.randn((1, Z_channels, model_config['image_size'], model_config['image_size']), device=device)
    
    current_state = Z
    if warm_start:
        with torch.no_grad():
            # Shortcut: sampling from T down to t* (iter_step)
            for i in range(denoiser_step - 1, iter_step - 1, -1):
                t_val = torch.tensor([i] * Z.shape[0], device=device)
                current_state, _ = sampler.p_sample(
                    model=model, x=current_state, t=t_val,
                    measurement=y_n, measurement_cond_fn=measurement_cond_fn, mask=mask_sampling
                )
    # else: cold start, optimize a raw Gaussian state at t* (ablation arm).

    initial_shortcut_state = current_state.detach().clone()
    
    # 2. Optimization
    x_opt = initial_shortcut_state.requires_grad_(True)

    # Keep the fusion coefficient fixed and strictly positive. If project()
    # is exact, learning it from post-fusion data loss admits alpha -> 0.
    current_alpha = torch.tensor(fusion_weight, device=device, dtype=x_opt.dtype)
    optimizer = torch.optim.Adam([{'params': x_opt, 'lr': lr}])
    
    data_fidelity_loss_fn = nn.L1Loss().to(device)
    
    best_psnr = -float('inf')
    best_sample = None
    best_metrics = None
    best_epoch = 0
    latest_sample = None
    latest_metrics = None
    latest_epoch = 0
    
    psnrs_log = []
    early_stopper = None
    if use_ales:
        early_stopper = ESWithWMV(
            window_size=ales_window,
            var_threshold=ales_var_threshold,
            alpha=ales_alpha,
            patience=ales_patience,
            min_epochs=ales_min_epochs,
            verbose=False,
        )
    
    pbar = tqdm(range(iteration), desc=f"SESD Opt. Img {img_index or ''}")
    for epoch in pbar:
        model.eval()
        optimizer.zero_grad()
        
        # A. Denoise from current x_{t*} to x_0 (approx)
        denoised_state = x_opt
        for i in range(iter_step - 1, -1, -1):
             t_val = torch.tensor([i] * denoised_state.shape[0], device=device)
             denoised_state, _ = sampler.p_sample(
                 model=model, x=denoised_state, t=t_val,
                 measurement=y_n, measurement_cond_fn=measurement_cond_fn, mask=mask_sampling
             )
        
        if use_extrap:
            # B. Data-consistency correction
            v_k = operator.project(denoised_state, y_n, mask=mask_sampling)
            # C. Fusion
            x_k_fusion = current_alpha * denoised_state + (1 - current_alpha) * v_k
        else:
            # Ablation arm: no data-consistency fusion; use the denoised state directly.
            x_k_fusion = denoised_state
        
        # D. Loss calculation
        est_measurement = operator.forward(x_k_fusion, mask=mask_sampling)
        loss = data_fidelity_loss_fn(est_measurement, y_n)
        
        # Backprop
        loss.backward()
        optimizer.step()
        
        # E. Logging & Metrics
        with torch.no_grad():
            sample_eval = x_k_fusion
            if ref_img.shape[1] == 1 and x_k_fusion.shape[1] == 3:
                sample_eval = x_k_fusion[:, 0:1, :, :]
                
            curr_metrics = compute_metrics_util(sample=sample_eval, ref_img=ref_img, device=device, loss_fn_alex=loss_fn_alex)
            curr_psnr = curr_metrics.get('psnr', float('nan'))
            psnrs_log.append(curr_psnr)
            latest_sample = x_k_fusion.detach().clone()
            latest_metrics = curr_metrics.copy()
            latest_epoch = epoch
            
            pbar.set_postfix({'loss': loss.item(), 'lambda': current_alpha.item(), 'psnr': curr_psnr})
            
            if not np.isnan(curr_psnr) and curr_psnr > best_psnr:
                best_psnr = curr_psnr
                best_sample = x_k_fusion.detach().clone()
                best_metrics = curr_metrics.copy()
                best_epoch = epoch
                
            if writer and img_index is not None:
                log_metrics_to_tensorboard(writer, {
                    'Loss': loss.item(), 
                    'PSNR': curr_psnr, 
                    'SSIM': curr_metrics.get('ssim'),
                    'FusionWeight': current_alpha.item()
                }, epoch, img_index, prefix=f'{algo_name}/Epoch')

            if early_stopper is not None and early_stopper(epoch, sample_eval.detach(), float(loss.item())):
                if writer and img_index is not None:
                    writer.add_scalar(f'{algo_name}/Image_{img_index}/ALES_Stop_Epoch', epoch, 0)
                break

    # Normal POISE operation returns the ALES stopping iterate.  Ground-truth
    # metrics are diagnostic only and never select that iterate.  Fixed-budget
    # matched-compute evaluations (ALES disabled) retain best-over-trajectory
    # scoring, as specified by that evaluation protocol.
    if use_ales and latest_sample is not None:
        output_sample = latest_sample
        output_metrics = latest_metrics
        output_epoch = latest_epoch
    else:
        output_sample = best_sample if best_sample is not None else x_k_fusion.detach()
        output_metrics = best_metrics if best_metrics is not None else latest_metrics
        output_epoch = best_epoch

    if save_psnr_log:
        try:
            log_dir = os.path.join(out_path, 'psnr_logs')
            os.makedirs(log_dir, exist_ok=True)
            log_name = os.path.splitext(os.path.basename(fname))[0]
            with open(os.path.join(log_dir, f'{log_name}_psnr.csv'), 'w') as f_log:
                f_log.write('iter,psnr\n')
                for i_e, p_v in enumerate(psnrs_log):
                    f_log.write(f'{i_e},{p_v}\n')
        except Exception as e:
            print(f'[SESD] PSNR trajectory log save failed: {e}')

    # Save images
    save_subdir = 'poise_results'
    _save_algo_image(output_sample, os.path.join(out_path, f'recon_{save_subdir}', fname), is_mri_grayscale=(ref_img.shape[1]==1))
    
    print(f"POISE Final {fname}: selected epoch {output_epoch}; diagnostic best PSNR {best_psnr:.4f}")
    
    return output_sample, output_metrics, {'psnrs': psnrs_log}


# --- Wrappers for Compatibility ---
_DEFAULT_LPIPS = object()

def SESD(
    model, sampler, measurement_cond_fn, ref_img, y_n, device, 
    model_config, measure_config, operator, fname, # Note: `operator` arg name from caller
    iter_step=3, iteration=300, denoiser_step=10, lr=0.02, 
    out_path='./outputs/', mask=None, random_seed=None, 
    writer=None, img_index=None, loss_fn_alex=_DEFAULT_LPIPS, **kwargs
):
    """
    Standard SESD wrapper (Super-res, Inpainting, Deblurring).
    Renamed from acce_RED_diff but kept compatible args roughly.
    """
    if loss_fn_alex is _DEFAULT_LPIPS:
        loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    
    # Create Standard Operator
    std_operator = StandardOperator(operator, device)
    
    return SESD_Core(
        model, sampler, measurement_cond_fn, ref_img, y_n,
        model_config, std_operator, fname,
        iter_step, iteration, denoiser_step, lr, out_path,
        loss_fn_alex, device, mask_sampling=mask, random_seed=random_seed,
        writer=writer, img_index=img_index
    )

def SESD_MRI(
    model, sampler, measurement_cond_fn, ref_img, y_n, 
    k_under, mask_dc, csm, img_min, img_max,
    device, model_config, measure_config, operator, fname,
    iter_step=3, iteration=300, denoiser_step=10, lr=0.02,
    out_path='./outputs/', random_seed=None,
    writer=None, img_index=None, loss_fn_alex=_DEFAULT_LPIPS, **kwargs
):
    """
    MRI specific SESD wrapper.
    """
    if loss_fn_alex is _DEFAULT_LPIPS:
        loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    
    # Create MRI Operator
    mri_operator = MRIOperator(device, k_under, mask_dc, csm, img_min, img_max)
    
    return SESD_Core(
        model, sampler, measurement_cond_fn, ref_img, y_n,
        model_config, mri_operator, fname,
        iter_step, iteration, denoiser_step, lr, out_path,
        loss_fn_alex, device, mask_sampling=mask_dc, random_seed=random_seed,
        writer=writer, img_index=img_index
    )

# Aliases for legacy support (if needed, but better to update callers)
acce_RED_diff = SESD
acce_RED_diff_mri = SESD_MRI


# --- Helper Methods ---

def _save_algo_image(tensor_data, file_path, is_kernel=False, is_mri_grayscale=False):
    import matplotlib.pyplot as plt
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        img = tensor_data.detach().cpu()
        if img.dim() == 4: img = img[0]
        if is_mri_grayscale: 
             if img.dim() == 3 and img.shape[0] == 3: img = img[0] 
             if img.dim() == 3: img = img.squeeze(0)
             plt.imsave(file_path, img.numpy(), cmap='gray')
        else:
             if img.dim() == 3 and img.shape[0] == 1: 
                 img = img.squeeze(0)
                 plt.imsave(file_path, img.numpy(), cmap='gray')
             else:
                 img = img.permute(1, 2, 0).numpy()
                 img = (img + 1) / 2
                 img = np.clip(img, 0, 1)
                 plt.imsave(file_path, img)
    except Exception as e:
        print(f"Error saving {file_path}: {e}")

# MRI Utilities (Minimal set needed for Operator)
def kspace2rss(kspace_data_real): 
    fastmri_module = _require_fastmri()
    image_space_coils = fastmri_module.ifft2c(kspace_data_real.contiguous())
    abs_coil_images = fastmri_module.complex_abs(image_space_coils)
    rss_image = fastmri_module.rss(abs_coil_images, dim=1) 
    return rss_image.unsqueeze(1) 

def rss_to_kspace(rss_image_normalized, csm, img_min, img_max):
    fastmri_module = _require_fastmri()
    rss_image = ((rss_image_normalized.squeeze(1) + 1.0) / 2.0) * (img_max.view(-1,1,1) - img_min.view(-1,1,1)) + img_min.view(-1,1,1)
    csm_complex = torch.view_as_complex(csm.contiguous())
    coil_images = csm_complex * rss_image.unsqueeze(1)
    coil_images_real = torch.view_as_real(coil_images.contiguous())
    return fastmri_module.fft2c(coil_images_real)

class DC_layer_CSM(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, x_rss, k_under, mask, csm, img_min, img_max):
        k_est = rss_to_kspace(x_rss, csm, img_min, img_max)
        mask_bool = mask.squeeze(-1)
        k_dc = (1 - mask_bool.float()) * torch.view_as_complex(k_est.contiguous()) + \
               mask_bool.float() * torch.view_as_complex(k_under.contiguous())
        rss_new = kspace2rss(torch.view_as_real(k_dc))
        denom = (img_max.view(-1,1,1,1) - img_min.view(-1,1,1,1) + 1e-7)
        rss_norm = ((rss_new - img_min.view(-1,1,1,1)) / denom) * 2.0 - 1.0
        return torch.clamp(rss_norm, -1.0, 1.0)

class mri_forward(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, x_rss, mask, csm, img_min, img_max):
        if x_rss.shape[1] == 3:
            x_rss = x_rss[:, 0:1, :, :]
        k_full = rss_to_kspace(x_rss, csm, img_min, img_max)
        mask_to_apply = mask
        if mask_to_apply.dim() == 2: mask_to_apply = mask_to_apply.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        if mask_to_apply.shape[-1] == 1: mask_to_apply = mask_to_apply.squeeze(-1)
        k_under = torch.view_as_complex(k_full.contiguous()) * mask_to_apply.unsqueeze(1)
        rss_under = kspace2rss(torch.view_as_real(k_under))
        denom = (img_max.view(-1,1,1,1) - img_min.view(-1,1,1,1) + 1e-7)
        rss_norm = ((rss_under - img_min.view(-1,1,1,1)) / denom) * 2.0 - 1.0
        return torch.clamp(rss_norm, -1.0, 1.0)
