"""Shared Kornia augmentation pipeline for Sen2Venµs v1 and v2 datasets.

Imported lazily by ``Sen2VenusSite`` and ``Sen2VenusV2`` when ``augment=True``,
so ``kornia`` is never required unless augmentations are enabled. Defining
``RandomRot90`` at module level ensures datasets remain picklable for
multiprocessing ``DataLoader`` workers (``spawn`` / ``forkserver``).
"""

import kornia as K
import torch
from kornia.augmentation import AugmentationSequential


# from https://github.com/kornia/kornia/issues/1531
class RandomRot90(K.augmentation.AugmentationBase2D):
    """Randomly rotate each square sample in a batch by 0°, 90°, 180°, or 270°."""

    def generate_parameters(self, input_shape):
        assert len(input_shape) == 4
        assert input_shape[-1] == input_shape[-2], input_shape  # has to be square
        k = torch.randint(0, 4, (input_shape[0],))
        return dict(k=k)

    def apply_transform(self, input, params, *args, **kwargs):
        outputs = [torch.rot90(item, int(k), dims=(-1, -2)) for item, k in zip(input, params["k"])]
        return torch.stack(outputs, dim=0)


def build_augmentations() -> AugmentationSequential:
    """Build the Kornia augmentation pipeline (random 90° rotation + flips)."""
    return AugmentationSequential(
        RandomRot90(p=0.5),
        K.augmentation.RandomVerticalFlip(p=0.5),
        K.augmentation.RandomHorizontalFlip(p=0.5),
        same_on_batch=False,
    )


_build_augmentations = build_augmentations
