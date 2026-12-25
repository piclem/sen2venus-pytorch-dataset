from sen2venus import Sen2Venus, Sen2VenusURLs, Sen2VenusV2
import fire
import os
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent / 'sr-pytorch-lightning'))
from models import SRGAN
from lightning import Trainer
from lightning.pytorch.loggers import TensorBoardLogger, MLFlowLogger
import torch
from torch.utils.data import DataLoader


# 8-band order of the Sen2Venus 'all' subset:
# - v1: b2,b3,b4,b8 then the (upsampled) 20m bands re1,re2,re3,re4(=b8a)
# - v2: native GeoTIFF order B2,B3,B4,B5,B6,B7,B8,B8A
# Earth-search common-name asset keys below are listed in the exact same order
# so the model receives channels as trained.
STAC_BANDS_V1 = ["blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08"]
STAC_BANDS_V2 = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08"]
STAC_BANDS = STAC_BANDS_V1
# Sentinel-2 reflectance is stored as DN; divide by this to get [0, 1].
SCALE = 10000.0
# SCL classes to drop when masking clouds: 0 no-data, 1 defective, 3 cloud shadow,
# 8/9 cloud medium/high prob, 10 thin cirrus, 11 snow/ice.
SCL_INVALID = [0, 1, 3, 8, 9, 10, 11]


def _stac_bands_for(version: str) -> list[str]:
    if version == 'v1':
        return STAC_BANDS_V1
    if version == 'v2':
        return STAC_BANDS_V2
    raise ValueError(f"Unsupported version {version!r}; expected 'v1' or 'v2'.")


def _parse_site_names(site_names):
    if site_names is None:
        return None
    if isinstance(site_names, str):
        return [s.strip() for s in site_names.split(',') if s.strip()]
    return list(site_names)


def train(device='cpu', datasets_root='.', version='v1', site_names=None, download=False,
          batch_size=20, num_workers=0, max_epochs=-1, max_steps=-1,
          log_every_n_steps=100, experiment_name='sen2venus-srgan', run_name=None,
          mlflow_tracking_uri=None, log_dir='lightning_logs', save_checkpoint=None):
    """Train SRGAN on the Sen2Venus v1 or v2 dataset.

    Args:
        device: torch device ('cpu' or 'cuda').
        datasets_root: local dataset folder. For v2, sites found there are read
            locally and the others are streamed.
        version: dataset version, 'v1' or 'v2'.
        site_names: comma-separated site names. Defaults to all sites.
        download: v2 only, download the missing sites to datasets_root first (about
            104 GB for all sites). v1 always downloads.
        batch_size: samples per batch.
        num_workers: DataLoader worker processes.
        max_epochs: maximum number of epochs (-1 for no limit).
        max_steps: maximum number of *optimizer* steps (-1 for no limit). SRGAN steps
            both the generator and the discriminator on every batch, so N batches
            need max_steps = 2 * N.
        log_every_n_steps: logging interval.
        experiment_name: TensorBoard / MLflow experiment name.
        run_name: MLflow run name. Defaults to 'srgan-<version>'.
        mlflow_tracking_uri: MLflow tracking URI. Defaults to a SQLite database,
            'mlflow.db', in the current directory.
        log_dir: TensorBoard log directory.
        save_checkpoint: optional path to save the final checkpoint to.
    """
    sites = _parse_site_names(site_names)
    if version == 'v1':
        sites = sites or Sen2VenusURLs().get_sites_list()
        dataset = Sen2Venus(
            datasets_root,
            sites,
            subset='all',
            load_geometry=False,
            return_type='dict',
            device='cpu',
            augment=True,
        )
    elif version == 'v2':
        dataset = Sen2VenusV2(
            root=datasets_root,
            download=download,
            site_names=sites,
            subset='all',
            include_swir=False,
            return_type='dict',
            device='cpu',
            augment=True,
        )
    else:
        raise ValueError(f"Unsupported version {version!r}; expected 'v1' or 'v2'.")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(dataset) >= batch_size,
        num_workers=num_workers,
    )
    model = SRGAN(scale_factor=2, channels=8, batch_size=batch_size, max_epochs=max_epochs)
    model.automatic_optimization = False

    # NOTE: TensorBoardLogger MUST stay first in the list. SRGAN.training_step logs
    # images via `self.logger.experiment.add_image(...)`, and `self.logger` resolves to
    # loggers[0]; MLFlowLogger.experiment has no add_image and would crash training.
    # Scalar metrics logged via `log_dict` are fanned out to ALL loggers, so MLflow
    # still receives every metric.
    tb_logger = TensorBoardLogger(save_dir=log_dir, name=experiment_name)
    mlf_logger = MLFlowLogger(
        experiment_name=experiment_name,
        run_name=run_name or f"srgan-{version}",
        # Recent MLflow releases refuse the plain-filesystem ('file:./mlruns') backend.
        tracking_uri=mlflow_tracking_uri or f"sqlite:///{os.path.abspath('mlflow.db')}",
        log_model=False,
    )
    # Log dataset/run params not already recorded by SRModel.save_hyperparameters()
    # (MLflow rejects re-logging an existing param with a different value).
    mlf_logger.log_hyperparams({
        'dataset_version': version,
        'dataset_sites': ','.join(sites) if sites else 'all',
        'num_samples': len(dataset),
        'num_workers': num_workers,
        'subset': 'all',
        'augment': True,
        'device': device,
        'max_steps': max_steps,
        'g_lr': 1e-4,
        'd_lr': 1e-4,
        'gan_mode': 'wgangp',
    })

    trainer = Trainer(
        accelerator='gpu' if str(device).startswith('cuda') else 'cpu',
        devices=1,
        max_epochs=max_epochs,
        max_steps=max_steps,
        log_every_n_steps=log_every_n_steps,
        logger=[tb_logger, mlf_logger],
    )
    trainer.fit(model, train_dataloaders=dataloader)

    if save_checkpoint:
        Path(save_checkpoint).parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(save_checkpoint)
        print(f"Saved checkpoint to {save_checkpoint}")

    return mlf_logger.run_id


def test(checkpoint, device='cpu', datasets_root='.'):
    raise NotImplementedError()


def predict(checkpoint, device='cpu', version='v1', aoi=(1.563, 43.675, 1.594, 43.697), toi='2023-07',
            max_cloud_cover=20, max_scenes=None, output_path=None, save_input_tifs=True, mask_clouds=True,
            harmonize_offset=True, stac_url='https://earth-search.aws.element84.com/v1',
            collection='sentinel-2-c1-l2a', mlflow_tracking_uri=None, mlflow_run_id=None):
    """Super-resolve Sentinel-2 imagery pulled from a public STAC catalog.

    Args:
        checkpoint: path to a trained SRGAN Lightning checkpoint.
        device: torch device ('cpu' or 'cuda').
        version: dataset version the checkpoint was trained on ('v1' or 'v2');
            selects the matching 8-band channel ordering.
        aoi: (minx, miny, maxx, maxy) bounding box in lon/lat (EPSG:4326).
        toi: time of interest as a STAC datetime / interval (e.g. '2023-07').
        max_cloud_cover: keep only scenes with eo:cloud_cover below this percentage.
        max_scenes: optional cap on the number of scenes to process. Applied before
            cloud masking, so fully masked scenes count towards it.
        output_path: output folder/prefix. Defaults to a hash of aoi+toi.
        save_input_tifs: also write the (10m) model input as GeoTIFF.
        mask_clouds: mask invalid SCL classes (sets them to 0 before inference).
        harmonize_offset: subtract the BOA add-offset (baseline 04.00+ scenes carry
            -1000 DN) before scaling, to match the Sen2Venus training distribution.
        stac_url: STAC API root.
        collection: STAC collection id.
        mlflow_tracking_uri: optional MLflow URI to log inference preview & metrics.
        mlflow_run_id: optional MLflow run id to attach inference artifacts to.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr
    import rioxarray  # noqa: F401  (registers the .rio accessor)
    import odc.stac
    from pystac_client import Client

    stac_bands = _stac_bands_for(version)
    print(f"Searching STAC catalog (version={version}, bands={stac_bands})...")
    catalog = Client.open(stac_url)
    search = catalog.search(
        collections=[collection],
        bbox=aoi,
        datetime=toi,
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    )
    items = list(search.items())
    if not items:
        raise SystemExit(f"No scenes found for bbox={aoi} datetime={toi} cloud<{max_cloud_cover}%.")
    if max_scenes is not None:
        items = items[:int(max_scenes)]
    print(f"Found {len(items)} scene(s).")

    # Resolve the BOA add-offset from the first item's metadata (falls back to -1000,
    # the standard value for processing baseline >= 04.00). Earth-search delivers raw DN.
    offset = 0.0
    if harmonize_offset:
        offset = -1000.0
        try:
            rb = items[0].assets[stac_bands[0]].extra_fields.get("raster:bands")
            if rb and rb[0].get("offset") is not None:
                offset = float(rb[0]["offset"]) * SCALE  # offset is in reflectance units
        except (KeyError, IndexError, TypeError):
            pass
    print(f"Using BOA offset = {offset} DN, scale = {SCALE}.")

    print("Loading imagery (10m, cubic upsampling of 20m bands)...")
    resampling = {b: "cubic" for b in ("rededge1", "rededge2", "rededge3", "nir08")}
    resampling.update({"scl": "nearest", "*": "nearest"})
    ds = odc.stac.load(
        items,
        bands=stac_bands + (["scl"] if mask_clouds else []),
        bbox=aoi,
        resolution=10,
        resampling=resampling,
        groupby="solar_day",
        chunks={},
        dtype="float32",
    )

    da = ds[stac_bands].to_array("band").transpose("time", "band", "y", "x")
    da = (da + offset) / SCALE
    if mask_clouds:
        valid = ~ds["scl"].isin(SCL_INVALID)
        da = da.where(valid)
    da = da.clip(0, 1).compute()
    print(f"Loaded cube: {dict(da.sizes)}")

    print("Loading model...")
    model = SRGAN.load_from_checkpoint(checkpoint, map_location=device)
    model.to(device).eval()

    # Build a corner-aligned output grid at native_res / scale_factor. We do NOT use
    # np.linspace(x[0], x[-1], n*2): that spans center-to-center and offsets/under-covers
    # the upsampled grid by half a coarse pixel.
    sf = 2
    res = float(abs(da.x[1] - da.x[0]))  # native pixel size (10m)
    new_res = res / sf
    nx, ny = da.sizes["x"] * sf, da.sizes["y"] * sf
    new_x = float(da.x[0]) - res / 2 + new_res / 2 + np.arange(nx) * new_res
    new_y = float(da.y[0]) + res / 2 - new_res / 2 - np.arange(ny) * new_res

    if output_path is None:
        output_path = '_'.join(['-'.join(str(c) for c in aoi), toi])
    os.makedirs(output_path, exist_ok=True)
    base = os.path.basename(output_path.rstrip('/')) or 'sr'

    written_files = []
    preview_paths = []
    print("Predicting per date...")
    for t in da.time.values:
        date = str(t)[:10]
        da_t = da.sel(time=t)
        arr = np.nan_to_num(da_t.values, nan=0.0).astype("float32")
        if not np.any(arr):
            print(f"  {date}: fully masked/empty, skipping.")
            continue
        x = torch.from_numpy(arr).unsqueeze(0).to(device)  # (1, band, y, x)
        with torch.no_grad():
            y = model(x).squeeze(0).cpu().numpy()  # (band, 2y, 2x)

        sr_tif = os.path.join(output_path, f"{base}_{date}_sr.tif")
        out = xr.DataArray(
            y, dims=["band", "y", "x"],
            coords={"band": stac_bands, "y": new_y, "x": new_x},
        ).rio.write_crs(da.rio.crs)
        out.rio.to_raster(sr_tif)
        written_files.append(sr_tif)
        if save_input_tifs:
            in_tif = os.path.join(output_path, f"{base}_{date}_input.tif")
            da_t.rio.write_crs(da.rio.crs).rio.to_raster(in_tif)
            written_files.append(in_tif)

        # Save RGB preview: input + fixed-scale SR + percentile-stretched SR
        # (R=index 2, G=index 1, B=index 0 in both v1 and v2)
        in_raw = arr[[2, 1, 0]].transpose(1, 2, 0)
        sr_raw = y[[2, 1, 0]].transpose(1, 2, 0)
        in_rgb = np.clip(in_raw / 0.35, 0, 1)
        sr_rgb_fixed = np.clip(sr_raw / 0.35, 0, 1)
        p2, p98 = np.percentile(sr_raw, [2, 98])
        sr_rgb_stretch = np.clip((sr_raw - p2) / max(p98 - p2, 1e-6), 0, 1)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(in_rgb)
        axes[0].set_title(
            f"EarthSearch S2 10m ({date})\nRGB [{in_raw.min():.3f}, {in_raw.max():.3f}]"
        )
        axes[1].imshow(sr_rgb_fixed)
        axes[1].set_title(
            f"SRGAN ({version}) 5m — fixed /0.35\nRGB [{sr_raw.min():.3f}, {sr_raw.max():.3f}]"
        )
        axes[2].imshow(sr_rgb_stretch)
        axes[2].set_title(
            f"SRGAN ({version}) 5m — 2–98% stretch\n[{p2:.3f}, {p98:.3f}]"
        )
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        preview_png = os.path.join(output_path, f"{base}_{date}_preview.png")
        fig.savefig(preview_png, dpi=120)
        plt.close(fig)
        preview_paths.append(preview_png)

        print(f"  {date}: wrote {sr_tif} (shape={y.shape})")

    if not written_files:
        print(f"WARNING: no output written: all {da.sizes['time']} loaded date(s) were fully masked or empty. "
              "Try a higher max_scenes, a lower max_cloud_cover, another toi, or mask_clouds=False.")

    if mlflow_tracking_uri and mlflow_run_id:
        import mlflow

        mlflow.set_tracking_uri(mlflow_tracking_uri)
        with mlflow.start_run(run_id=mlflow_run_id):
            mlflow.log_metric("predict/num_scenes", len(preview_paths))
            for p in preview_paths:
                mlflow.log_artifact(p, artifact_path="earthsearch_predictions")

    print("Done.")
    return written_files


if __name__ == '__main__':
    fire.Fire({"train": train, "test": test, "predict": predict})
