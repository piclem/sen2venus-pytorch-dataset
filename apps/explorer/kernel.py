"""Deep linear network blur-kernel estimator and synthetic HR/LR generator.

A bias-free, activation-free stack of 2D convolutions is mathematically
equivalent to a single linear convolution operator. Fitting it to map HR -> LR
(blur + subsample) and taking its impulse response recovers the composite
degradation kernel.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def build_deep_linear_net(num_layers: int, kernel_size: int, hidden: int, scale: int):
    """Build a bias-free, activation-free conv stack followed by ``scale`` subsampling.

    Because there are no nonlinearities and no biases, the whole network is a
    single 2D convolution followed by ``scale``-strided subsampling. Its
    *effective* (blur) kernel is recovered exactly as the network's impulse
    response — see :func:`effective_kernel`.
    """
    import torch.nn as nn

    layers: list[nn.Module] = []
    c_in = 1
    for i in range(num_layers):
        c_out = 1 if i == num_layers - 1 else hidden
        layers.append(
            nn.Conv2d(c_in, c_out, kernel_size, padding=kernel_size // 2, bias=False)
        )
        c_in = c_out

    class DeepLinearKernel(nn.Module):
        def __init__(self):
            super().__init__()
            self.convs = nn.ModuleList(layers)
            self.scale = scale

        def features(self, x):  # linear conv stack, no activations
            for conv in self.convs:
                x = conv(x)
            return x

        def forward(self, x):
            x = self.features(x)
            return x[..., :: self.scale, :: self.scale]

    return DeepLinearKernel()


def effective_kernel(net) -> np.ndarray:
    """Recover the composite blur kernel as the network's impulse response."""
    import torch

    rf = sum(c.kernel_size[0] - 1 for c in net.convs) + 1
    size = rf + 4 + (1 - (rf + 4) % 2)  # odd, with margin
    imp = torch.zeros(1, 1, size, size, device=next(net.parameters()).device)
    imp[0, 0, size // 2, size // 2] = 1.0
    with torch.no_grad():
        k = net.features(imp)[0, 0].cpu().numpy()
    # crop to the receptive field around the centre
    c = size // 2
    half = rf // 2
    return k[c - half : c + half + 1, c - half : c + half + 1]


def estimate_kernel(
    hr: np.ndarray,
    lr: np.ndarray,
    *,
    num_layers: int,
    kernel_size: int,
    hidden: int,
    iters: int,
    learning_rate: float,
    scale: int = 2,
    progress_callback: Callable[[float, str], None] | None = None,
):
    """Fit a deep linear net so that ``net(HR) ≈ LR`` and return ``(net, losses)``.

    A border margin equal to the receptive-field radius is cropped from the loss
    to avoid zero-padding boundary artefacts contaminating the kernel estimate.
    """
    import torch
    import torch.nn.functional as F

    hr_t = torch.from_numpy(np.ascontiguousarray(hr))[None, None].float()
    lr_t = torch.from_numpy(np.ascontiguousarray(lr))[None, None].float()

    net = build_deep_linear_net(num_layers, kernel_size, hidden, scale)
    opt = torch.optim.Adam(net.parameters(), lr=learning_rate)

    rf = num_layers * (kernel_size - 1) + 1
    margin = max(1, rf // 2)
    losses: list[float] = []
    for i in range(iters):
        opt.zero_grad()
        pred = net(hr_t)
        h = min(pred.shape[-2], lr_t.shape[-2])
        w = min(pred.shape[-1], lr_t.shape[-1])
        p = pred[..., margin : h - margin, margin : w - margin]
        t = lr_t[..., margin : h - margin, margin : w - margin]
        loss = F.mse_loss(p, t)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if progress_callback is not None and (i % max(1, iters // 100) == 0 or i == iters - 1):
            progress_callback((i + 1) / iters, f"iter {i + 1}/{iters} — loss {loss.item():.2e}")
    return net, losses


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Return a normalised 2D isotropic Gaussian kernel of shape ``(size, size)``."""
    ax = np.arange(size) - (size - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return k / k.sum()


def make_synthetic_hr(size: int = 256, seed: int = 0) -> np.ndarray:
    """Generate a structured, band-limited HR image for the offline demo."""
    rng = np.random.default_rng(seed)
    img = rng.standard_normal((size, size)).astype(np.float32)
    # low-pass it a little so it has structure rather than pure white noise
    f = np.fft.fftshift(np.fft.fft2(img))
    yy, xx = np.mgrid[0:size, 0:size] - size / 2
    f *= np.exp(-(xx**2 + yy**2) / (2 * (size / 12) ** 2))
    img = np.real(np.fft.ifft2(np.fft.ifftshift(f)))
    # add a few sharp edges (squares) to exercise high frequencies
    for _ in range(8):
        y, x = rng.integers(0, size - 40, 2)
        s = rng.integers(10, 40)
        img[y : y + s, x : x + s] += rng.uniform(1, 3)
    img -= img.min()
    img /= img.max() + 1e-8
    return img.astype(np.float32)


def degrade(hr: np.ndarray, kernel: np.ndarray, scale: int = 2) -> np.ndarray:
    """Apply a known blur kernel then subsample — the synthetic LR generator."""
    import torch
    import torch.nn.functional as F

    hr_t = torch.from_numpy(hr)[None, None].float()
    k = torch.from_numpy(kernel)[None, None].float()
    pad = kernel.shape[0] // 2
    blurred = F.conv2d(F.pad(hr_t, (pad, pad, pad, pad), mode="reflect"), k)
    return blurred[0, 0, ::scale, ::scale].numpy()


def kernel_l1_error(estimated: np.ndarray, ground_truth: np.ndarray) -> float:
    """Compute L1 error between centre-aligned normalised kernels."""
    e = estimated / (estimated.sum() + 1e-8)
    g = ground_truth / (ground_truth.sum() + 1e-8)
    n = max(e.shape[0], g.shape[0])

    def _pad_to(k: np.ndarray, size: int) -> np.ndarray:
        p = (size - k.shape[0]) // 2
        return np.pad(k, ((p, size - k.shape[0] - p),) * 2)

    return float(np.abs(_pad_to(e, n) - _pad_to(g, n)).sum())
