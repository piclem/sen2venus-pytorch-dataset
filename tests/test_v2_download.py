"""Offline tests of the Sen2VenusV2 local copies, on a tiny synthetic dataset."""

import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tacoreader")

import rasterio  # noqa: E402
import tacoreader  # noqa: E402

from sen2venus import Sen2VenusV2, v2_download  # noqa: E402

IDS = ["AAA_0", "AAA_1", "AAA_2", "BBB_0", "BBB_1"]


def make_tortilla(items, file_format):
    """Serialize ``{id: bytes}`` to the legacy tortilla format."""
    lengths = [len(b) for b in items.values()]
    offsets = [200 + sum(lengths[:i]) for i in range(len(lengths))]
    footer = io.BytesIO()
    pd.DataFrame(
        {
            "tortilla:id": list(items),
            "tortilla:file_format": file_format,
            "tortilla:offset": offsets,
            "tortilla:length": lengths,
        }
    ).to_parquet(footer)
    footer = footer.getvalue()
    header = b"#y" + (200 + sum(lengths)).to_bytes(8, "little") + len(footer).to_bytes(8, "little")
    return header.ljust(200, b"\0") + b"".join(items.values()) + footer


def make_tif(bands, size, value):
    with rasterio.io.MemoryFile() as mem:
        with mem.open(driver="GTiff", count=bands, height=size, width=size, dtype="uint16", crs="EPSG:32631",
                      transform=rasterio.Affine(10, 0, 0, 0, -10, 0)) as dst:
            dst.write(np.full((bands, size, size), value, dtype="uint16"))
        return mem.read()


@pytest.fixture
def source(tmp_path):
    patches = {
        name: make_tortilla({"lr": make_tif(10, 4, 1000 * (i + 1)), "hr": make_tif(8, 8, 1000 * (i + 1))}, "GTiff")
        for i, name in enumerate(IDS)
    }
    path = tmp_path / "source.taco"
    path.write_bytes(make_tortilla(patches, "TORTILLA"))
    return path


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(v2_download.time, "sleep", lambda _: None)


def values(ds):
    return [(round(float(lr.mean()), 4), round(float(hr.mean()), 4)) for lr, hr in ds]


def break_compile(monkeypatch):
    """Make tacoreader.compile lose a patch, as it does when a request fails."""
    compile_ = tacoreader.compile

    def broken(table, output, **kwargs):
        compile_(table, output, **kwargs)
        row = tacoreader.load(str(output)).iloc[1]
        with open(output, "r+b") as f:
            f.seek(row["tortilla:offset"])
            f.write(b"\0" * row["tortilla:length"])

    monkeypatch.setattr(tacoreader, "compile", broken)


def test_download_then_read_offline(source, tmp_path):
    root = tmp_path / "data"
    streamed = values(Sen2VenusV2(str(source), site_names="BBB"))
    downloaded = Sen2VenusV2(str(source), site_names="BBB", root=root, download=True)
    assert [p.name for p in root.iterdir()] == ["BBB.tortilla"]
    source.unlink()
    offline = Sen2VenusV2(str(source), site_names="BBB", root=root)
    assert streamed == values(downloaded) == values(offline) == [(0.4, 0.4), (0.5, 0.5)]


def test_missing_sites_are_streamed_in_the_same_order(source, tmp_path):
    root = tmp_path / "data"
    Sen2VenusV2(str(source), site_names="BBB", root=root, download=True)
    mixed = Sen2VenusV2(str(source), root=root)
    assert not (root / "AAA.tortilla").exists()
    assert list(mixed.taco["tortilla:id"]) == IDS
    assert values(mixed) == values(Sen2VenusV2(str(source)))


def test_existing_site_is_only_replaced_when_forced(source, tmp_path):
    kwargs = dict(site_names="AAA", root=tmp_path / "data")
    Sen2VenusV2(str(source), download=True, **kwargs)
    path = tmp_path / "data" / "AAA.tortilla"
    inode = path.stat().st_ino
    Sen2VenusV2(str(source), download=True, **kwargs)
    assert path.stat().st_ino == inode
    source.unlink()
    with pytest.raises(RuntimeError):
        Sen2VenusV2(str(source), force_download=True, **kwargs)
    assert path.exists()


def test_lost_patch_is_downloaded_again(source, tmp_path, monkeypatch):
    break_compile(monkeypatch)
    ds = Sen2VenusV2(str(source), site_names="AAA", root=tmp_path / "data", download=True)
    assert values(ds) == [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)]


def test_failed_download_leaves_no_file(source, tmp_path, monkeypatch):
    break_compile(monkeypatch)
    monkeypatch.setattr(v2_download, "_refetch", lambda *args: None)
    with pytest.raises(OSError, match="incomplete"):
        Sen2VenusV2(str(source), site_names="AAA", root=tmp_path / "data", download=True)
    assert list((tmp_path / "data").iterdir()) == []


def test_not_enough_disk_space(source, tmp_path, monkeypatch):
    usage = v2_download.shutil.disk_usage(tmp_path)._replace(free=10)
    monkeypatch.setattr(v2_download.shutil, "disk_usage", lambda _: usage)
    with pytest.raises(OSError, match="disk space"):
        Sen2VenusV2(str(source), site_names="AAA", root=tmp_path / "data", download=True)


def test_unknown_site(source, tmp_path):
    with pytest.raises(ValueError, match="AAA"):
        Sen2VenusV2(str(source), site_names=["AAA", "nope"], root=tmp_path / "data", download=True)
    assert not (tmp_path / "data").exists()


def test_download_requires_root():
    with pytest.raises(ValueError, match="root"):
        Sen2VenusV2(download=True)
