"""Offline unit tests for the explorer's kernel estimator and RGB helpers."""

import numpy as np
import torch

from apps.explorer.kernel import (
    build_deep_linear_net,
    degrade,
    effective_kernel,
    estimate_kernel,
    gaussian_kernel,
    kernel_l1_error,
    make_synthetic_hr,
)
from apps.explorer.viz import rgb_band_indices, to_rgb


def test_gaussian_kernel_is_normalised_and_symmetric():
    k = gaussian_kernel(9, 1.5)
    assert k.shape == (9, 9)
    assert np.isclose(k.sum(), 1.0)
    assert np.allclose(k, k.T)


def test_effective_kernel_matches_receptive_field_and_conv():
    torch.manual_seed(0)
    net = build_deep_linear_net(num_layers=3, kernel_size=5, hidden=4, scale=2)
    k = effective_kernel(net)
    # 3 layers of 5x5 -> receptive field = 3 * (5 - 1) + 1 = 13
    assert k.shape == (13, 13)
    # Verify exact linear equivalence on an interior pixel (no boundary padding effects)
    x = torch.randn(1, 1, 33, 33)
    with torch.no_grad():
        y_net = net.features(x)[0, 0, 16, 16].item()
    # Conv2d correlates x with k rotated 180 deg, i.e. impulse response is flipped relative to correlation
    patch = x[0, 0, 16 - 6 : 16 + 7, 16 - 6 : 16 + 7].numpy()
    y_imp = float(np.sum(patch * k[::-1, ::-1]))
    assert np.isclose(y_net, y_imp, atol=1e-4)


def test_estimate_kernel_reduces_loss_on_synthetic_pair():
    torch.manual_seed(0)
    hr = make_synthetic_hr(size=64, seed=0)
    gt = gaussian_kernel(size=5, sigma=1.2)
    lr = degrade(hr, gt, scale=2)
    assert hr.shape == (64, 64)
    assert lr.shape == (32, 32)

    ticks = []
    net, losses = estimate_kernel(
        hr,
        lr,
        num_layers=2,
        kernel_size=3,
        hidden=4,
        iters=40,
        learning_rate=1e-2,
        scale=2,
        progress_callback=lambda frac, text: ticks.append((frac, text)),
    )
    assert len(losses) == 40
    assert losses[-1] < losses[0] * 0.1
    assert ticks and ticks[-1][0] == 1.0

    est = effective_kernel(net)
    assert est.shape == (5, 5)
    assert kernel_l1_error(gt, gt) == 0.0
    padded_gt = np.pad(gt, ((2, 2), (2, 2)))
    assert np.isclose(kernel_l1_error(gt, padded_gt), 0.0)


def test_rgb_helpers_handle_true_and_false_colour():
    assert rgb_band_indices(["B2", "B3", "B4", "B8"]) == (2, 1, 0)
    assert rgb_band_indices(["re1", "re2", "re3", "re4 (b8a)"]) is None

    cube = np.linspace(0.0, 0.5, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    rgb = to_rgb(cube, ["b2", "b3", "b4", "b8"], stretch="fixed")
    assert rgb.shape == (8, 8, 3)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0

    false_color = to_rgb(cube, ["re1", "re2", "re3", "re4"], stretch="percentile")
    assert false_color.shape == (8, 8, 3)
