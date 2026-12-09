from glob import glob
import os
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import VisionDataset

try:
    import fastmri
    import h5py
except ImportError:
    fastmri = None
    h5py = None


__DATASET__ = {}


def register_dataset(name: str):
    def wrapper(cls):
        if __DATASET__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __DATASET__[name] = cls
        return cls

    return wrapper


def get_dataset(name: str, root: str, **kwargs):
    if __DATASET__.get(name, None) is None:
        raise NameError(f"Dataset {name} is not defined.")
    return __DATASET__[name](root=root, **kwargs)


def get_dataloader(dataset: VisionDataset, batch_size: int, num_workers: int, train: bool):
    return DataLoader(
        dataset,
        batch_size,
        shuffle=train,
        num_workers=num_workers,
        drop_last=train,
    )


@register_dataset(name="celeba")
class CELEBDataset(VisionDataset):
    def __init__(self, root: str, transforms: Optional[Callable] = None):
        super().__init__(root, transforms)
        self.fpaths = sorted(glob(root + "/**/*.jpg", recursive=True))
        assert len(self.fpaths) > 0, "File list is empty. Check the root."

    def __len__(self):
        return len(self.fpaths)

    def __getitem__(self, index: int):
        img = Image.open(self.fpaths[index]).convert("RGB")
        if self.transforms is not None:
            img = self.transforms(img)
        return img


@register_dataset(name="ffhq")
class FFHQDataset(VisionDataset):
    def __init__(self, root: str, transforms: Optional[Callable] = None):
        super().__init__(root, transforms)
        self.fpaths = sorted(glob(root + "/**/*.png", recursive=True))
        assert len(self.fpaths) > 0, "File list is empty. Check the root."

    def __len__(self):
        return len(self.fpaths)

    def __getitem__(self, index: int):
        img = Image.open(self.fpaths[index]).convert("RGB")
        if self.transforms is not None:
            img = self.transforms(img)
        return img


class _ImageNormalizer:
    """Per-image min/max normalization used by the MRI inference protocol."""

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def normalize(self, image: torch.Tensor):
        image_min = image.min()
        image_max = image.max()
        scale = torch.clamp(image_max - image_min, min=self.eps)
        normalized = 2.0 * (image - image_min) / scale - 1.0
        return normalized, image_min, image_max


@register_dataset(name="m4raw")
class M4RawDataset(VisionDataset):
    """Deterministic paired T1/T2 multi-coil MRI inference dataset.

    Each paired HDF5 file must contain a complex-valued ``kspace`` array with
    shape ``[slices, coils, height, width]``.  The T2 volume is reconstructed;
    the T1 filename is used only to establish subject pairing.
    """

    def __init__(
        self,
        root: str,
        transforms: Optional[Callable] = None,
        acceleration: int = 8,
        center_fraction: float = 0.08,
    ):
        super().__init__(root, transforms)
        if fastmri is None or h5py is None:
            raise ImportError("MRI reconstruction requires fastmri and h5py.")

        self.data_dir = root
        self.acceleration = acceleration
        self.center_fraction = center_fraction
        self.normalizer = _ImageNormalizer()

        filenames = sorted(os.listdir(root))
        t1_stems = {os.path.splitext(name)[0] for name in filenames if "T1" in name}
        t2_stems = {os.path.splitext(name)[0] for name in filenames if "T2" in name}
        self.pairs = []
        for t1_stem in sorted(t1_stems):
            t2_stem = t1_stem.replace("T1", "T2")
            if t2_stem in t2_stems:
                self.pairs.append((t1_stem, t2_stem))
        if not self.pairs:
            raise ValueError(f"No paired T1/T2 HDF5 files found under {root}.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index: int):
        _, t2_stem = self.pairs[index]
        t2_path = os.path.join(self.data_dir, f"{t2_stem}.h5")
        with h5py.File(t2_path, "r") as t2_file:
            kspace_volume = t2_file["kspace"][()]

        slice_index = index % kspace_volume.shape[0]
        full_kspace_complex = torch.from_numpy(kspace_volume[slice_index])
        csm = self._estimate_csm(full_kspace_complex)
        mask = self._make_mask(
            full_kspace_complex.shape[-1],
            acceleration=self.acceleration,
            center_fraction=self.center_fraction,
            seed=index,
        )
        under_kspace = self._apply_mask(full_kspace_complex, mask)

        full_rss = self._kspace_to_rss(torch.view_as_real(full_kspace_complex))
        under_rss = self._kspace_to_rss(under_kspace)
        full_tensor = full_rss.float().unsqueeze(0)
        under_tensor = under_rss.float().unsqueeze(0)
        full_normalized, image_min, image_max = self.normalizer.normalize(full_tensor)
        under_normalized, _, _ = self.normalizer.normalize(under_tensor)

        return {
            "original_img": full_normalized,
            "undersampled_img": under_normalized,
            "under_kspace": under_kspace,
            "csm": csm,
            "mask": mask,
            "filename": f"{t2_stem}_slice{slice_index:03d}",
            "img_min": image_min,
            "img_max": image_max,
        }

    @staticmethod
    def _estimate_csm(kspace: torch.Tensor):
        kspace_real = torch.view_as_real(kspace) if torch.is_complex(kspace) else kspace
        image_space = fastmri.ifft2c(kspace_real)
        rss = fastmri.rss(fastmri.complex_abs(image_space), dim=0)
        return image_space / (rss.unsqueeze(-1) + 1e-8)

    @staticmethod
    def _kspace_to_rss(kspace: torch.Tensor):
        image_space = fastmri.ifft2c(kspace)
        return fastmri.rss(fastmri.complex_abs(image_space), dim=0)

    @staticmethod
    def _make_mask(width: int, acceleration: int, center_fraction: float, seed: int):
        generator = torch.Generator().manual_seed(seed)
        num_low_frequencies = max(1, int(width * center_fraction))
        mask = torch.zeros(width)
        start = (width - num_low_frequencies) // 2
        mask[start : start + num_low_frequencies] = 1
        probability = 1.0 - mask
        num_samples = int((width - num_low_frequencies) / acceleration)
        sampled = torch.multinomial(
            probability, num_samples, replacement=False, generator=generator
        )
        mask[sampled] = 1
        return mask.view(1, width, 1)

    @staticmethod
    def _apply_mask(kspace: torch.Tensor, mask: torch.Tensor):
        kspace_complex = torch.view_as_complex(kspace) if kspace.ndim == 4 else kspace
        return torch.view_as_real((kspace_complex * mask.squeeze()).contiguous())
