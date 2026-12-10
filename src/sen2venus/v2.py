"""PyTorch dataset for the Sen2Venµs v2.0 release (tacoreader / GeoTIFF)."""

import numpy as np
import rioxarray as rxr  # noqa: F401  (registers the .rio xarray accessor)
import torch
import xarray as xr
from torch.utils.data import Dataset


class Sen2VenusV2(Dataset):
    """PyTorch dataset for the Sen2Venµs **v2.0** release.

    Unlike the v1 dataset (stacked ``.pt`` tensors downloaded from Zenodo), v2 is
    distributed as per-patch GeoTIFFs and accessed through ``tacoreader`` from the
    `tacofoundation <https://huggingface.co/datasets/tacofoundation/sen2venus>`_
    mirror. ``tacoreader`` transparently handles streaming/caching of the remote
    GeoTIFFs, so this class is a thin adapter that turns each sample into
    ``(lr, hr)`` torch tensors with the same conventions as the v1
    :class:`Sen2VenusSite` (reflectance scaled to ``[0, 1]``, ``subset`` band
    selection, optional Kornia augmentation, xarray export).

    .. important::
        The ``tacofoundation:sen2venus`` dataset uses the legacy "tortilla"
        format, which is **only readable by** ``tacoreader < 1.0``. tacoreader
        2.0+ dropped support for it. Install the right version with
        ``pip install 'sen2venus-pytorch-dataset[v2]'``.

    Sample geometry (verified live): LR (Sentinel-2) is 128×128 @ 10 m with 10
    bands; HR (Venµs) is 256×256 @ 5 m with 8 bands; ~124k patches over 28 sites,
    all in the ``train`` split.

    Key differences vs v1 to be aware of:

    - **SWIR bands** (B11, B12) are available in v2, but **only on the Sentinel-2
      (LR) side** — Venµs has no SWIR. They are *off by default* to match v1; set
      ``include_swir=True`` to append them to the LR tensor. The HR tensor is
      unaffected, so when SWIR is enabled the LR and HR tensors have a different
      number of bands (LR = subset + 2, HR = subset).
    - **Band order** follows the native v2 GeoTIFF order
      ``[B2, B3, B4, B5, B6, B7, B8, B8A, (B11, B12)]``, which differs from v1's
      ``all`` ordering. The selected band names are exposed on ``self.lr_bands`` /
      ``self.hr_bands``.
    - No per-band upsampling is needed: each LR GeoTIFF is already a single
      harmonized grid, so the v1 ``re_upsampling_mode`` argument does not apply.

    Args:
        source (str, optional): tacoreader dataset identifier. Defaults to
            ``"tacofoundation:sen2venus"``.
        site_names (str | list[str] | None, optional): restrict the dataset to one
            or more sites (e.g. ``"SUDOUE-4"``). Matched against the site prefix of
            each sample id. See :meth:`available_sites`. Defaults to ``None`` (all
            28 sites).
        subset (str, optional): band subset, one of ``('rgbnir', 'rededge',
            'all')``. Defaults to ``'all'`` (same as v1).
        include_swir (bool, optional): append the SWIR bands B11 & B12 to the LR
            tensor. Only meaningful for the Sentinel-2 side. Defaults to ``False``.
        return_type (str, optional): ``'tuple'`` -> ``(lr, hr)`` or ``'dict'`` ->
            ``{'lr': ..., 'hr': ...}``. Defaults to ``'tuple'``.
        device (str, optional): device to load tensors onto. Defaults to ``'cpu'``.
        augment (bool, optional): apply Kornia augmentations (flips + 90° rotation).
            Defaults to ``False``.
        scale (float, optional): reflectance scaling divisor. Defaults to
            ``10000.0``.
        nodata (int, optional): no-data value to mask to 0 before scaling. Defaults
            to ``65535`` (the v2 GeoTIFF no-data value).
    """

    # Native band order of the v2 GeoTIFFs (1-based indices used by rasterio).
    LR_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    HR_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A"]
    SWIR_BANDS = ["B11", "B12"]
    SUBSETS = {
        "rgbnir": ["B2", "B3", "B4", "B8"],
        "rededge": ["B5", "B6", "B7", "B8A"],
        "all": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A"],
    }

    def __init__(
        self,
        source="tacofoundation:sen2venus",
        site_names=None,
        subset="all",
        include_swir=False,
        return_type="tuple",
        device="cpu",
        augment=False,
        scale=10000.0,
        nodata=65535,
    ):
        if subset not in self.SUBSETS:
            raise NotImplementedError(
                f'Subset "{subset}" not implemented, use one of {tuple(self.SUBSETS)}'
            )
        if return_type not in ("tuple", "dict"):
            raise NotImplementedError(f'Return type "{return_type}" not implemented')

        self.source = source
        self.subset = subset
        self.include_swir = include_swir
        self.return_type = return_type
        self.device = device
        self.augment = augment
        self.scale = scale
        self.nodata = nodata

        # Resolve the band names / 1-based rasterio indices for each side.
        self.lr_bands = list(self.SUBSETS[subset]) + (self.SWIR_BANDS if include_swir else [])
        self.hr_bands = list(self.SUBSETS[subset])
        self._lr_idx = [self.LR_BANDS.index(b) + 1 for b in self.lr_bands]
        self._hr_idx = [self.HR_BANDS.index(b) + 1 for b in self.hr_bands]

        self.taco = self._load(source)
        self.indices = self._filter_sites(site_names)

        if augment:
            from sen2venus.transforms import build_augmentations

            self.augmentations = build_augmentations()

    @staticmethod
    def _load(source):
        """Load the tortilla dataframe, with friendly errors for the common pitfalls."""
        try:
            import tacoreader
        except ImportError as e:
            raise ImportError(
                "Sen2VenusV2 requires the 'tacoreader' package (and fsspec/requests/"
                "aiohttp for remote reads). Install it with: "
                "pip install 'sen2venus-pytorch-dataset[v2]'"
            ) from e
        try:
            return tacoreader.load(source)
        except Exception as e:
            # tacoreader >= 1.0 dropped support for the legacy 'tortilla' format
            # that tacofoundation:sen2venus uses, raising a format error here.
            version = getattr(tacoreader, "__version__", "?")
            raise RuntimeError(
                f"Failed to load '{source}' with tacoreader {version}. "
                "The tacofoundation:sen2venus dataset uses the legacy tortilla "
                "format, which is only readable by tacoreader < 1.0. "
                "Install a compatible version with: "
                "pip install 'sen2venus-pytorch-dataset[v2]' "
                "(or: pip install 'tacoreader<1.0' fsspec requests aiohttp)."
            ) from e

    @staticmethod
    def _site_of(sample_id):
        """Site name is the prefix of the sample id, e.g. 'SUDOUE-4_225_...' -> 'SUDOUE-4'."""
        return str(sample_id).split("_")[0]

    def available_sites(self):
        """Return the sorted list of site names present in the loaded dataset."""
        return sorted({self._site_of(i) for i in self.taco["tortilla:id"]})

    def _filter_sites(self, site_names):
        """Return the list of underlying row indices, optionally filtered by site."""
        n = len(self.taco)
        if not site_names:
            return list(range(n))
        if isinstance(site_names, str):
            site_names = [site_names]
        site_names = set(site_names)
        ids = [str(v) for v in self.taco["tortilla:id"]]
        indices = [i for i, v in enumerate(ids) if self._site_of(v) in site_names]
        if not indices:
            available = sorted({self._site_of(v) for v in ids})
            raise ValueError(
                f"No samples found for sites {sorted(site_names)}. "
                f"Available sites: {available}"
            )
        return indices

    def _read_src(self, src, band_indices):
        """Read selected bands from an open rasterio dataset as scaled float32."""
        arr = src.read(band_indices).astype(np.float32)
        if self.nodata is not None:
            arr[arr == self.nodata] = 0.0
        arr /= self.scale
        return arr

    def _load_arrays(self, idx):
        """Load the (lr, hr) arrays and their geotransform/crs for a sample."""
        import rasterio as rio

        row = self.taco.read(self.indices[idx])
        lr_path, hr_path = row.read(0), row.read(1)
        with rio.open(lr_path) as src_lr, rio.open(hr_path) as src_hr:
            lr = self._read_src(src_lr, self._lr_idx)
            hr = self._read_src(src_hr, self._hr_idx)
            lr_meta = (src_lr.transform, src_lr.crs)
            hr_meta = (src_hr.transform, src_hr.crs)
        return lr, hr, lr_meta, hr_meta

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        lr, hr, _, _ = self._load_arrays(idx)
        input_tensor = torch.from_numpy(lr).to(self.device)
        target_tensor = torch.from_numpy(hr).to(self.device)

        if self.augment:
            with torch.no_grad():
                input_tensor = self.augmentations(input_tensor)[0]
                target_tensor = self.augmentations(target_tensor, params=self.augmentations._params)[0]

        if self.return_type == "tuple":
            return input_tensor, target_tensor
        return {"lr": input_tensor, "hr": target_tensor}

    def _to_dataarray(self, arr, meta, band_names):
        transform, crs = meta
        _, height, width = arr.shape
        # pixel-centre coordinates from the affine geotransform
        xs = transform.c + transform.a * (np.arange(width) + 0.5)
        ys = transform.f + transform.e * (np.arange(height) + 0.5)
        da = xr.DataArray(
            arr,
            dims=["band", "y", "x"],
            coords={"band": band_names, "y": ys, "x": xs},
        )
        return da.rio.write_crs(crs)

    def getitem_xarray(self, idx):
        """Return the (lr, hr) sample as georeferenced xarray ``DataArray``s."""
        lr, hr, lr_meta, hr_meta = self._load_arrays(idx)
        da_input = self._to_dataarray(lr, lr_meta, self.lr_bands)
        da_target = self._to_dataarray(hr, hr_meta, self.hr_bands)
        return da_input, da_target
