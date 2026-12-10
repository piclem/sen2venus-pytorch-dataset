"""Visualisation and matplotlib figure helpers for the Sen2Venµs explorer."""

from __future__ import annotations

import numpy as np

SCALE_VMAX = 0.6  # reflectance display ceiling used throughout the package examples


def rgb_band_indices(band_names: list[str]) -> tuple[int, int, int] | None:
    """Find R/G/B indices (B4/B3/B2, case-insensitive) in a band-name list."""
    lower = [b.lower() for b in band_names]

    def find(*candidates: str) -> int | None:
        for c in candidates:
            if c in lower:
                return lower.index(c)
        return None

    r = find("b4", "b04", "red")
    g = find("b3", "b03", "green")
    b = find("b2", "b02", "blue")
    if None in (r, g, b):
        return None
    return r, g, b  # type: ignore[return-value]


def stretch_percentile(arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    """Percentile contrast stretch to [0, 1] for display."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr)
    lo, hi = np.percentile(finite, [p_low, p_high])
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def to_rgb(cube: np.ndarray, band_names: list[str], stretch: str = "percentile") -> np.ndarray:
    """Build an (H, W, 3) RGB image from a (C, H, W) reflectance cube.

    Falls back to the first three bands (as a false-colour composite) when the
    B4/B3/B2 triplet is not available (e.g. the ``rededge`` subset).
    """
    idx = rgb_band_indices(band_names)
    if idx is None:
        idx = (0, 1, 2) if cube.shape[0] >= 3 else (0, 0, 0)
    rgb = np.stack([cube[i] for i in idx], axis=-1)
    if stretch == "percentile":
        return stretch_percentile(rgb)
    return np.clip(rgb / SCALE_VMAX, 0.0, 1.0)


def fig_rgb(cube: np.ndarray, band_names: list[str], title: str, stretch: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.imshow(to_rgb(cube, band_names, stretch))
    ax.set_title(f"{title}\n{cube.shape[1]}×{cube.shape[2]} px, {cube.shape[0]} bands")
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_band_grid(cube: np.ndarray, band_names: list[str], title: str, vmax: float):
    import matplotlib.pyplot as plt

    n = cube.shape[0]
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for i in range(rows * cols):
        ax = axes[i // cols][i % cols]
        ax.axis("off")
        if i < n:
            ax.imshow(cube[i], cmap="gray", vmin=0, vmax=vmax)
            ax.set_title(band_names[i], fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def fig_kernel(kernel: np.ndarray, title: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im = axes[0].imshow(kernel, cmap="viridis")
    axes[0].set_title(f"{title}\nsum={kernel.sum():.3f}")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    # central slices
    c = kernel.shape[0] // 2
    axes[1].plot(kernel[c], "-o", ms=3, label="horizontal")
    axes[1].plot(kernel[:, c], "-s", ms=3, label="vertical")
    axes[1].set_title("central profiles")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # frequency response
    f = np.abs(np.fft.fftshift(np.fft.fft2(kernel, s=(64, 64))))
    im2 = axes[2].imshow(np.log1p(f), cmap="magma", extent=[-0.5, 0.5, -0.5, 0.5])
    axes[2].set_title("frequency response (log|FFT|)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    return fig
