"""Streamlit explorer for the sen2venus-pytorch-dataset package.

Run with:

    streamlit run apps/explorer/app.py

Or, once the optional ``app`` extra is installed:

    pip install -e '.[app,v2]'
    streamlit run apps/explorer/app.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import streamlit as st
from kernel import (
    degrade,
    effective_kernel,
    estimate_kernel,
    gaussian_kernel,
    kernel_l1_error,
    make_synthetic_hr,
)
from viz import (
    SCALE_VMAX,
    fig_band_grid,
    fig_kernel,
    fig_rgb,
    rgb_band_indices,
    to_rgb,
)

from sen2venus.catalog import BAND_REFERENCE, Sen2VenusURLs

st.set_page_config(
    page_title="Sen2Venµs explorer",
    page_icon="🛰️",
    layout="wide",
)

V1_SITES = Sen2VenusURLs().get_sites_list()
SUBSETS = ("rgbnir", "rededge", "all")


# ---------------------------------------------------------------------------
# Dataset loading (cached)
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    lr: np.ndarray          # (C, h, w) reflectance
    hr: np.ndarray          # (C, H, W) reflectance
    lr_bands: list[str]
    hr_bands: list[str]
    crs: str | None = None


@st.cache_resource(show_spinner=True)
def load_v1_site(root: str, site: str, subset: str, re_upsampling_mode: str):
    """Instantiate (and download, on first call) a v1 single-site dataset."""
    from sen2venus import Sen2VenusSite

    return Sen2VenusSite(
        root,
        site,
        load_geometry=True,
        subset=subset,
        re_upsampling_mode=re_upsampling_mode,
    )


@st.cache_resource(show_spinner=True)
def load_v2(site: str | None, subset: str, include_swir: bool):
    """Instantiate a v2 (tacoreader) dataset, optionally restricted to one site."""
    from sen2venus import Sen2VenusV2

    return Sen2VenusV2(
        site_names=site,
        subset=subset,
        include_swir=include_swir,
    )


@st.cache_data(show_spinner=True)
def v1_sample(root: str, site: str, subset: str, mode: str, idx: int) -> Sample:
    ds = load_v1_site(root, site, subset, mode)
    da_in, da_tg = ds.getitem_xarray(idx)
    return Sample(
        lr=np.asarray(da_in.values, dtype=np.float32),
        hr=np.asarray(da_tg.values, dtype=np.float32),
        lr_bands=[str(b) for b in da_in.band.values],
        hr_bands=[str(b) for b in da_tg.band.values],
        crs=str(da_in.rio.crs) if da_in.rio.crs is not None else None,
    )


@st.cache_data(show_spinner=True)
def v2_sample(site: str | None, subset: str, include_swir: bool, idx: int) -> Sample:
    ds = load_v2(site, subset, include_swir)
    da_in, da_tg = ds.getitem_xarray(idx)
    return Sample(
        lr=np.asarray(da_in.values, dtype=np.float32),
        hr=np.asarray(da_tg.values, dtype=np.float32),
        lr_bands=[str(b) for b in da_in.band.values],
        hr_bands=[str(b) for b in da_tg.band.values],
        crs=str(da_in.rio.crs) if da_in.rio.crs is not None else None,
    )


# ---------------------------------------------------------------------------
# Sidebar — data source selection
# ---------------------------------------------------------------------------

st.sidebar.title("🛰️ Sen2Venµs explorer")
st.sidebar.caption("Explore the `sen2venus-pytorch-dataset` package")

version = st.sidebar.radio(
    "Dataset version",
    ["v1 (Zenodo · .pt)", "v2 (tacoreader · GeoTIFF)"],
    help="v1 downloads .7z archives from Zenodo. v2 streams GeoTIFFs via tacoreader "
    "and additionally exposes the SWIR bands.",
)
is_v1 = version.startswith("v1")

subset = st.sidebar.selectbox("Band subset", SUBSETS, index=2)

if is_v1:
    root = st.sidebar.text_input("Download root", value="./data")
    site = st.sidebar.selectbox("Site", V1_SITES, index=V1_SITES.index("SUDOUE-4"))
    re_mode = st.sidebar.selectbox(
        "Red-edge re-upsampling", ["bicubic", "bilinear", "nearest"], index=0,
        help="Only used for subset='all', where the 20 m red-edge bands are "
        "upsampled to the 10 m grid before stacking.",
    )
    include_swir = False
else:
    root = None
    re_mode = None
    site_all = st.sidebar.checkbox("All sites", value=True)
    site = None if site_all else st.sidebar.selectbox("Site", V1_SITES, index=V1_SITES.index("SUDOUE-4"))
    include_swir = st.sidebar.checkbox(
        "Include SWIR (B11, B12)", value=False,
        help="Appends B11/B12 to the Sentinel-2 (LR) tensor only — Venµs (HR) has no SWIR.",
    )

idx = st.sidebar.number_input("Sample index", min_value=0, value=0, step=1)
st.sidebar.divider()
st.sidebar.caption(
    "First load of a v1 site downloads a multi-GB .7z archive from Zenodo. "
    "v2 requires `pip install 'sen2venus-pytorch-dataset[v2]'`."
)


def load_current_sample() -> Sample | None:
    """Load the currently-selected sample, surfacing errors in the UI."""
    try:
        if is_v1:
            return v1_sample(root, site, subset, re_mode, int(idx))
        return v2_sample(site, subset, include_swir, int(idx))
    except ImportError as e:
        st.error(
            "Missing optional dependency for v2.\n\n"
            "Install with `pip install 'sen2venus-pytorch-dataset[v2]'`.\n\n"
            f"```\n{e}\n```"
        )
    except Exception as e:  # noqa: BLE001 — surface any load/download error to the user
        st.error(f"Failed to load sample: `{type(e).__name__}: {e}`")
    return None


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_about, tab_bands, tab_view, tab_compare, tab_kernel = st.tabs(
    ["📖 About", "🎚️ Bands & resolutions", "🖼️ Sample viewer", "🔍 LR vs HR", "🌀 Kernel estimation"]
)


# --- About -----------------------------------------------------------------
with tab_about:
    st.header("Sen2Venµs PyTorch dataset")
    st.markdown(
        """
        A super-resolution dataset pairing **Sentinel-2** (low resolution, *LR*)
        with **Venµs** (high resolution, *HR*) imagery. The package exposes both
        releases through PyTorch `Dataset` classes.

        | | **v1** | **v2** |
        |---|---|---|
        | Class | `Sen2VenusSite`, `Sen2Venus` | `Sen2VenusV2` |
        | Storage | stacked `.pt` tensors | per-patch GeoTIFFs |
        | Access | Zenodo `.7z` download | `tacoreader` (tortilla) streaming |
        | Sites | 29 | 28 |
        | LR patch | varies by subset | 128×128 @ 10 m |
        | HR patch | varies by subset | 256×256 @ 5 m |
        | Upscale factor | ×2 (rgbnir) / ×4 (rededge) | ×2 |
        | SWIR (B11/B12) | ✗ | ✓ (LR side only) |
        | Reflectance | scaled to `[0, 1]` (÷10000) | scaled to `[0, 1]` (÷10000) |

        **Band subsets** (`subset=`):
        * `rgbnir` — B2, B3, B4, B8 (Sentinel-2 @ 10 m → Venµs @ 5 m, ×2)
        * `rededge` — B5, B6, B7, B8A (Sentinel-2 @ 20 m → Venµs @ 5 m, ×4)
        * `all` — the eight bands together (red-edge upsampled to the 10 m grid in v1)

        Use the **sidebar** to pick a version, site, subset and sample index, then
        head to the *Sample viewer*, *LR vs HR* and *Kernel estimation* tabs.
        """
    )
    st.info(
        "The **Kernel estimation** tab includes a fully offline *synthetic demo* — "
        "you can try it immediately without downloading any data.",
        icon="💡",
    )


# --- Bands & resolutions ---------------------------------------------------
with tab_bands:
    st.header("Bands & resolutions")
    import pandas as pd

    df = pd.DataFrame(
        BAND_REFERENCE,
        columns=["S2 band", "Name", "λ centre (nm)", "S2 native GSD", "Subset"],
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Subset → bands")
    st.markdown(
        """
        | subset | bands | LR GSD | HR GSD | factor |
        |---|---|---|---|---|
        | `rgbnir` | B2 B3 B4 B8 | 10 m | 5 m | ×2 |
        | `rededge` | B5 B6 B7 B8A | 20 m | 5 m | ×4 |
        | `all` | B2 B3 B4 B5 B6 B7 B8 B8A | 10 m¹ | 5 m | ×2 |

        ¹ In v1, the 20 m red-edge bands are upsampled to the 10 m grid
        (`re_upsampling_mode`) before being stacked with the 10 m bands.
        """
    )
    st.subheader("SWIR (v2 only)")
    st.markdown(
        "B11 (1610 nm) and B12 (2190 nm) are available **only on the Sentinel-2 "
        "(LR) side** in v2 — Venµs carries no SWIR. With `include_swir=True` the LR "
        "tensor gains 2 channels while the HR tensor is unchanged, so LR and HR end "
        "up with a different number of bands."
    )


# --- Sample viewer ---------------------------------------------------------
with tab_view:
    st.header("Sample viewer")
    stretch = st.radio(
        "Display stretch", ["percentile", "fixed (0–0.6 reflectance)"],
        horizontal=True,
    )
    stretch_key = "percentile" if stretch.startswith("percentile") else "fixed"

    if st.button("Load sample", type="primary", key="load_view"):
        st.session_state["sample"] = load_current_sample()

    sample: Sample | None = st.session_state.get("sample")
    if sample is None:
        st.info("Pick options in the sidebar and click **Load sample**.")
    else:
        meta_cols = st.columns(4)
        meta_cols[0].metric("LR shape", "×".join(map(str, sample.lr.shape)))
        meta_cols[1].metric("HR shape", "×".join(map(str, sample.hr.shape)))
        meta_cols[2].metric("LR bands", str(len(sample.lr_bands)))
        meta_cols[3].metric("CRS", sample.crs or "—")

        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(fig_rgb(sample.lr, sample.lr_bands, "LR — Sentinel-2", stretch_key))
        with c2:
            st.pyplot(fig_rgb(sample.hr, sample.hr_bands, "HR — Venµs", stretch_key))

        st.subheader("Per-band grids")
        st.pyplot(fig_band_grid(sample.lr, sample.lr_bands, "LR bands", SCALE_VMAX))
        st.pyplot(fig_band_grid(sample.hr, sample.hr_bands, "HR bands", SCALE_VMAX))

        with st.expander("Per-band statistics (reflectance)"):
            import pandas as pd

            rows = [
                {"side": "LR", "band": b, "min": float(sample.lr[i].min()),
                 "mean": float(sample.lr[i].mean()), "max": float(sample.lr[i].max())}
                for i, b in enumerate(sample.lr_bands)
            ] + [
                {"side": "HR", "band": b, "min": float(sample.hr[i].min()),
                 "mean": float(sample.hr[i].mean()), "max": float(sample.hr[i].max())}
                for i, b in enumerate(sample.hr_bands)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# --- LR vs HR --------------------------------------------------------------
with tab_compare:
    st.header("LR vs HR — bicubic baseline")
    st.caption(
        "Naïve bicubic upsampling of the LR is the baseline any super-resolution "
        "model must beat. The difference map shows where the Venµs detail lives."
    )
    sample = st.session_state.get("sample")
    if sample is None:
        st.info("Load a sample in the **Sample viewer** tab first.")
    else:
        import matplotlib.pyplot as plt
        import torch
        import torch.nn.functional as F

        factor = sample.hr.shape[-1] // sample.lr.shape[-1]
        lr_rgb = to_rgb(sample.lr, sample.lr_bands, "percentile")
        hr_rgb = to_rgb(sample.hr, sample.hr_bands, "percentile")
        up = F.interpolate(
            torch.from_numpy(lr_rgb.transpose(2, 0, 1))[None].float(),
            scale_factor=factor, mode="bicubic", align_corners=False,
        )[0].clamp(0, 1).permute(1, 2, 0).numpy()

        cols = st.columns(3)
        for ax_img, title, col in zip(
            [lr_rgb, up, hr_rgb],
            [f"LR ({sample.lr.shape[-1]}px)", f"LR ↑×{factor} bicubic", f"HR ({sample.hr.shape[-1]}px)"],
            cols,
        ):
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(ax_img)
            ax.set_title(title)
            ax.axis("off")
            col.pyplot(fig)

        # difference (HR - bicubic) on luminance
        if up.shape == hr_rgb.shape:
            diff = np.abs(hr_rgb.mean(-1) - up.mean(-1))
            fig, ax = plt.subplots(figsize=(5, 5))
            im = ax.imshow(diff, cmap="inferno")
            ax.set_title("|HR − bicubic| (luminance) — detail recoverable by SR")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046)
            st.pyplot(fig)


# --- Kernel estimation -----------------------------------------------------
with tab_kernel:
    st.header("Kernel estimation via a deep linear network")
    st.markdown(
        """
        A **deep linear network** is a stack of convolutions with **no biases and
        no activations**. Such a network is mathematically equivalent to a *single*
        convolution, so we can fit it to map **HR → LR** (blur + subsample) and then
        read off the composite **blur / degradation kernel** as the network's
        **impulse response**. Over-parameterising the single kernel as several
        layers is known to ease and stabilise the optimisation.
        """
    )

    source = st.radio(
        "HR/LR pair source",
        ["Synthetic demo (offline, known ground-truth kernel)", "Loaded sample"],
        help="The synthetic demo blurs a generated HR image with a known Gaussian "
        "kernel, so you can check the estimate against ground truth.",
    )
    synthetic = source.startswith("Synthetic")

    c = st.columns(3)
    num_layers = c[0].slider("Conv layers", 1, 6, 3)
    kernel_size = c[1].slider("Per-layer kernel size", 3, 9, 5, step=2)
    hidden = c[2].slider("Hidden channels", 1, 32, 8)
    c2 = st.columns(3)
    iters = c2[0].slider("Iterations", 50, 2000, 600, step=50)
    lr_rate = c2[1].select_slider(
        "Learning rate", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], value=3e-3,
    )
    rf = num_layers * (kernel_size - 1) + 1
    c2[2].metric("Effective kernel size", f"{rf}×{rf}")

    if synthetic:
        cs = st.columns(2)
        gt_size = cs[0].slider("GT kernel size", 3, 15, 9, step=2)
        gt_sigma = cs[1].slider("GT Gaussian σ", 0.5, 4.0, 1.6, step=0.1)

    if st.button("Estimate kernel", type="primary", key="run_kernel"):
        if synthetic:
            hr = make_synthetic_hr(256)
            gt = gaussian_kernel(gt_size, gt_sigma)
            lr = degrade(hr, gt, scale=2)
            band_label = "synthetic"
        else:
            sample = st.session_state.get("sample")
            if sample is None:
                st.warning("Load a sample in the **Sample viewer** tab first, or use the synthetic demo.")
                st.stop()
            # use the red band if present, else band 0; HR/LR must be the same band
            ri = rgb_band_indices(sample.hr_bands)
            band = ri[0] if ri else 0
            hr = sample.hr[band].astype(np.float32)
            lr = sample.lr[band].astype(np.float32)
            band_label = sample.hr_bands[band]
            if hr.shape[-1] // lr.shape[-1] != 2:
                st.warning(
                    f"This subset has a ×{hr.shape[-1] // lr.shape[-1]} ratio; the demo "
                    "assumes ×2. Results may be off — try the `rgbnir` or `all` subset."
                )

        prog = st.progress(0.0, text="optimising…")
        net, losses = estimate_kernel(
            hr,
            lr,
            num_layers=num_layers,
            kernel_size=kernel_size,
            hidden=hidden,
            iters=iters,
            learning_rate=float(lr_rate),
            scale=2,
            progress_callback=lambda frac, text: prog.progress(frac, text=text),
        )
        prog.empty()

        est = effective_kernel(net)
        st.session_state["kernel_result"] = {
            "est": est,
            "losses": losses,
            "hr": hr,
            "lr": lr,
            "band": band_label,
            "gt": gt if synthetic else None,
            "net_pred": None,
        }
        # reconstruction
        import torch

        with torch.no_grad():
            pred = net(torch.from_numpy(hr)[None, None].float())[0, 0].numpy()
        st.session_state["kernel_result"]["net_pred"] = pred

    res = st.session_state.get("kernel_result")
    if res:
        st.subheader(f"Result — band: {res['band']}")
        st.caption(f"final loss (MSE): {res['losses'][-1]:.3e}")
        st.line_chart({"MSE loss": res["losses"]})

        st.pyplot(fig_kernel(res["est"], "Estimated blur kernel"))

        if res["gt"] is not None:
            st.subheader("Ground truth vs estimate")
            st.pyplot(fig_kernel(res["gt"], "Ground-truth Gaussian kernel"))
            st.metric("Kernel L1 error (normalised)", f"{kernel_l1_error(res['est'], res['gt']):.4f}")

        st.subheader("Reconstruction: net(HR) vs LR")
        import matplotlib.pyplot as plt

        pred = res["net_pred"]
        h = min(pred.shape[0], res["lr"].shape[0])
        w = min(pred.shape[1], res["lr"].shape[1])
        vmax = float(np.percentile(res["lr"], 99))
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(res["lr"][:h, :w], cmap="gray", vmin=0, vmax=vmax)
        axes[0].set_title("LR (target)")
        axes[1].imshow(pred[:h, :w], cmap="gray", vmin=0, vmax=vmax)
        axes[1].set_title("net(HR) (predicted LR)")
        im = axes[2].imshow(np.abs(res["lr"][:h, :w] - pred[:h, :w]), cmap="inferno")
        axes[2].set_title("|residual|")
        for ax in axes:
            ax.axis("off")
        fig.colorbar(im, ax=axes[2], fraction=0.046)
        fig.tight_layout()
        st.pyplot(fig)
