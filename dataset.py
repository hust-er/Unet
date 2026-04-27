import os
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def default_transform(image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    if image_array.ndim == 2:
        image_array = image_array[:, :, None]
    image_tensor = torch.from_numpy(np.ascontiguousarray(image_array.transpose(2, 0, 1)))

    mask_array = np.asarray(mask, dtype=np.float32)
    if mask_array.ndim == 3:
        mask_array = mask_array[..., 0]
    mask_array /= 255.0
    mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_array)).unsqueeze(0)

    return image_tensor, mask_tensor


class SegmentationDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        filenames: Optional[Sequence[str]] = None,
        transform: Optional[Callable[[Image.Image, Image.Image], Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform or default_transform

        if filenames is None:
            filenames = sorted(
                file_name
                for file_name in os.listdir(image_dir)
                if os.path.isfile(os.path.join(image_dir, file_name))
            )

        self.filenames: List[str] = [file_name for file_name in filenames if self._mask_exists(file_name)]
        if not self.filenames:
            raise RuntimeError(f"No paired image/mask files found in {image_dir} and {mask_dir}.")

    def _mask_exists(self, file_name: str) -> bool:
        return os.path.isfile(os.path.join(self.mask_dir, file_name))

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        file_name = self.filenames[index]
        image_path = os.path.join(self.image_dir, file_name)
        mask_path = os.path.join(self.mask_dir, file_name)

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image_tensor, mask_tensor = self.transform(image, mask)
        return image_tensor, mask_tensor
