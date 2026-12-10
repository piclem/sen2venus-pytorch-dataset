"""PyTorch datasets for the Sen2Venµs v1 release (Zenodo ``.7z`` / ``.pt``)."""

import json
import os
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import rioxarray as rxr  # noqa: F401  (registers the .rio xarray accessor)
import torch
import xarray as xr
from torch.utils.data import ConcatDataset, Dataset
from torchvision.datasets.utils import download_url
from tqdm.contrib.concurrent import thread_map

from sen2venus.catalog import Sen2VenusSubsetSuffixes, Sen2VenusURLs


class Sen2VenusSite(Dataset):
    def __init__(
        self,
        root,
        site_name,
        load_geometry=False,
        subset="all",
        force_download=False,
        re_upsampling_mode="bicubic",
        return_type="tuple",
        device="cpu",
        augment=False,
    ):
        """Class for single Site Dataset.

        Args:
            root: local download root path.
            site_name: Venus site name. Use ``Sen2VenusURLs().get_sites_list()`` for a complete list of available sites.
            load_geometry (bool, optional): return the geospatial geometry for each batch. Defaults to False.
            subset (str, optional): bands subset, one of ``('rgbnir', 'rededge', 'all')``. Defaults to ``'all'``.
            force_download (bool, optional): Force download and extraction even if files already exist locally in the root folder. Defaults to False.
            re_upsampling_mode (str, optional): upsampling mode for the red edge bands (20m > 10m). Defaults to ``'bicubic'``.
            return_type (str, optional): return type of the ``__getitem__`` method. Defaults to ``'tuple'``. Use ``'dict'`` to return a dictionary with the keys ``'lr'`` and ``'hr'``.
            device (str, optional): device to load the data to. Defaults to ``'cpu'``.
            augment (bool, optional): apply Kornia augmentations to the data (flip and 90 rotation). Defaults to False.

        Raises:
            NotImplementedError: if subset is not in ``('rgbnir', 'rededge', 'all')``.
        """
        self.url = Sen2VenusURLs().get_url(site_name)
        self.site_name = site_name
        self.root = root
        self.site_root = Path(self.root) / self.site_name
        if subset not in ("rgbnir", "rededge", "all"):
            raise NotImplementedError(f'Subset "{subset}" not implemented')
        self.subset = subset
        self.SCALE = 10000.0
        self.samples = []
        self.total_samples = 0
        self.load_geometry = load_geometry
        self.return_type = return_type
        self.device = device
        self.augment = augment
        if augment:
            from sen2venus.transforms import build_augmentations

            self.augmentations = build_augmentations()
        self.re_upsampling_mode = re_upsampling_mode

        self.download(force_download)
        for attempt in range(2):
            try:
                self.parse()
            except Exception as e:
                if attempt > 0:
                    print(f"Download failed for {self.site_name} - aborting.\nException: {e}")
                    raise
                print(f"attempt {attempt + 1} failed, trying re-download.")
                self.download(force_download=True)
                continue
            break

    def parse(self):
        """Parse the downloaded files and create a list of samples."""
        self.total_samples = 0
        self.samples = []

        pt_files = sorted(self.site_root.glob("*.pt"))
        unique_prefixes = set(["_".join(f.stem.split("_")[:-2]) for f in pt_files])

        for p in unique_prefixes:
            input_files = [
                self.site_root / (p + Sen2VenusSubsetSuffixes.sen_rgbnir),
                self.site_root / (p + Sen2VenusSubsetSuffixes.sen_rededge),
            ]
            target_files = [
                self.site_root / (p + Sen2VenusSubsetSuffixes.venus_rgbnir),
                self.site_root / (p + Sen2VenusSubsetSuffixes.venus_rededge),
            ]

            b = self.get_num_samples(input_files[0])
            for batch_pos in range(b):
                self.samples.append((input_files, target_files, batch_pos))
            self.total_samples += b

    def find_matching_gpkg(self, input_file):
        """Find the matching gpkg file for a given input file.

        Args:
            input_file (str): path to a .pt file

        Returns:
            str: path to corresponding .gpkg file
        """
        matching_gpkg = "_".join(str(input_file).split("_")[:-2]) + "_patches.gpkg"
        return matching_gpkg

    def get_num_samples(self, file_path):
        """Get the number of samples in batch dimension in a given .pt file.

        Args:
            file_path (str): path to .pt file

        Returns:
            int: number of batches or dimension 0 size
        """
        tensor = torch.load(file_path, map_location="cpu", mmap=True, weights_only=True)
        return tensor.size(0)

    def is_already_downloaded(self):
        return self.site_root.with_suffix(".7z").exists()

    def is_already_extracted(self):
        return self.site_root.is_dir() and self.is_folder_valid()

    def is_folder_valid(self, strict=False):
        """Check whether the folder contains index.csv, LICENCE, 4*N .pt files and N .gpkg files, unless strict=False for the latest."""
        if not (self.site_root / "index.csv").exists():
            return False
        if not (self.site_root / "LICENCE").exists():
            return False
        num_pt = len(list(self.site_root.glob("*.pt")))
        num_gpkg = len(list(self.site_root.glob("*.gpkg")))
        return num_pt > 0 and num_gpkg > 0 and (num_pt == 4 * num_gpkg or not strict)

    def download(self, force_download=False):
        import py7zr

        # self.url may be a bare URL string or a (url, md5[, filename]) tuple.
        # Resolve url/md5sum/filename unconditionally so the extract-only path
        # (archive already downloaded but not yet extracted) has a valid filename.
        if isinstance(self.url, str):
            url = self.url
            md5sum = None
            filename = os.path.basename(url)
        else:
            url = self.url[0]
            md5sum = self.url[1] if len(self.url) > 1 else None
            filename = self.url[2] if len(self.url) > 2 else os.path.basename(url)[:-11]

        if not (self.is_already_extracted() or self.is_already_downloaded()) or force_download:
            download_url(url, self.root, filename=filename, md5=md5sum)
        if (not self.is_already_extracted()) or force_download:
            f = Path(self.root) / filename
            with py7zr.SevenZipFile(f, mode="r") as z:
                target = (Path(self.root) / filename).with_suffix("")
                if target.exists():
                    print(f"Removing existing folder: {f}")
                    shutil.rmtree(target)
                print("Extracting 7zip archive")
                z.extractall(self.root)

            f.unlink()

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        input_files, target_files, batch_pos = self.samples[idx]
        if self.subset == "rgbnir":
            input_tensor = torch.load(input_files[0], map_location=self.device, mmap=True, weights_only=True)[batch_pos] / self.SCALE
            target_tensor = torch.load(target_files[0], map_location=self.device, mmap=True, weights_only=True)[batch_pos] / self.SCALE
        if self.subset == "rededge":
            input_tensor = torch.load(input_files[1], map_location=self.device, mmap=True, weights_only=True)[batch_pos] / self.SCALE
            target_tensor = torch.load(target_files[1], map_location=self.device, mmap=True, weights_only=True)[batch_pos] / self.SCALE
        if self.subset == "all":
            # load 20m sen rededge and upscale using bicubic interpolation
            input_tensor = torch.concat(
                (
                    torch.load(input_files[0], map_location=self.device, mmap=True, weights_only=True)[batch_pos] / self.SCALE,
                    torch.nn.functional.interpolate(
                        torch.load(input_files[1], map_location=self.device, mmap=True, weights_only=True)[batch_pos].unsqueeze(0) / self.SCALE,
                        scale_factor=(2, 2),
                        mode=self.re_upsampling_mode,
                    ).squeeze(0),
                ),
                dim=0,
            )
            target_tensor = torch.concat(
                (
                    torch.load(target_files[0], map_location=self.device, mmap=True, weights_only=True)[batch_pos] / self.SCALE,
                    torch.load(target_files[1], map_location=self.device, mmap=True, weights_only=True)[batch_pos] / self.SCALE,
                ),
                dim=0,
            )
        # augmentations
        if self.augment:
            with torch.no_grad():
                input_tensor = self.augmentations(input_tensor)[0]
                target_tensor = self.augmentations(target_tensor, params=self.augmentations._params)[0]

        if self.load_geometry:
            geometry = gpd.read_file(self.find_matching_gpkg(input_files[0]), rows=slice(batch_pos, batch_pos + 1))
            return input_tensor, target_tensor, (geometry.to_json(), geometry.crs)
        if self.return_type == "tuple":
            return input_tensor, target_tensor
        elif self.return_type == "dict":
            return {"lr": input_tensor, "hr": target_tensor}
        else:
            raise NotImplementedError(f'Return type "{self.return_type}" not implemented')

    def getitem_xarray(self, idx):
        assert self.load_geometry, (
            "Cannot use `getitem_xarray()` if `load_geometry` is False, use `load_geometry = True` when instantiating the dataset."
        )
        inputs, targets, geometry = self.__getitem__(idx)
        gdf = gpd.GeoDataFrame.from_features(json.loads(geometry[0]), crs=geometry[1])

        minx, miny, maxx, maxy = gdf.total_bounds
        # inputs
        gsd = (maxx - minx) / (inputs.shape[-1])
        xs = np.arange(minx, maxx, gsd) + gsd / 2
        ys = np.arange(maxy, miny, -gsd) - gsd / 2
        if self.subset == "rgbnir":
            band_names = ["b2", "b3", "b4", "b8"]
        elif self.subset == "rededge":
            band_names = ["re1", "re2", "re3", "re4 (b8a)"]
        elif self.subset == "all":
            band_names = ["b2", "b3", "b4", "b8", "re1", "re2", "re3", "re4 (b8a)"]
        else:
            raise NotImplementedError(f'Subset "{self.subset}" not implemented')
        da_input = xr.DataArray(inputs, dims=["band", "y", "x"], coords={"band": band_names, "y": ys, "x": xs})
        da_input = da_input.rio.write_crs(gdf.crs)

        # targets
        gsd = (maxx - minx) / (targets.shape[-1])
        xs = np.arange(minx, maxx, gsd) + gsd / 2
        ys = np.arange(maxy, miny, -gsd) - gsd / 2
        da_target = xr.DataArray(targets, dims=["band", "y", "x"], coords={"band": band_names, "y": ys, "x": xs})
        da_target = da_target.rio.write_crs(gdf.crs)

        return da_input, da_target


class Sen2Venus(ConcatDataset):
    def __init__(self, root, site_names=[], subset="rgbnir", **kwargs):
        # create Sen2VenusSite list
        self.subset = subset
        self.datasets = []

        def _get_sen2venus_site_instance(site_name):
            return Sen2VenusSite(root, site_name, subset=subset, **kwargs)

        self.datasets = thread_map(_get_sen2venus_site_instance, site_names)
        super().__init__(self.datasets)
