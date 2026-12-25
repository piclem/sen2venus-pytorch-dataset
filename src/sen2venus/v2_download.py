"""Per-site local copies of the Sen2Venµs v2.0 tortilla dataset."""

import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Parallel range requests. Each patch is a single ~0.8 MB read, so fsspec's
# read-ahead cache is disabled: it would fetch several times the needed bytes.
NUM_CONNECTIONS = 16
STORAGE_OPTIONS = {"cache_type": "none"}
MAX_REPAIR_ATTEMPTS = 4


def site_path(root, site):
    """Path of the local file holding all the patches of a site."""
    return Path(root).expanduser().resolve() / f"{site}.tortilla"


def _is_complete(blob):
    """Check that a patch (itself a nested tortilla) was fully written.

    Its footer is a parquet table that ends exactly at the end of the blob, so a
    missing or truncated read (left as zeros in the file) cannot pass.
    """
    footer_end = int.from_bytes(blob[2:10], "little") + int.from_bytes(blob[10:18], "little")
    return blob[:2] in (b"#y", b"WX") and footer_end == len(blob) and blob[-4:] == b"PAR1"


def _incomplete_rows(path, table):
    """Positions of the patches of ``table`` that are damaged in ``path``."""
    bad = []
    with open(path, "rb") as f:
        for i, (offset, length) in enumerate(zip(table["tortilla:offset"], table["tortilla:length"])):
            f.seek(int(offset))
            if not _is_complete(f.read(int(length))):
                bad.append(i)
    return bad


def _refetch(path, table, rows, remote):
    """Download again the given patches and write them in place, ignoring failures."""
    import fsspec
    from tacoreader.v1.compile_utils import transform_from_gdal_vfs

    def fetch(i):
        source = remote.loc[table["tortilla:id"].iloc[i]]
        url = transform_from_gdal_vfs(source["internal:subfile"].split(",", 1)[1])
        start, length = int(source["tortilla:offset"]), int(source["tortilla:length"])
        try:
            fs, fs_path = fsspec.core.url_to_fs(url, **STORAGE_OPTIONS)
            blob = fs.cat_file(fs_path, start=start, end=start + length)
        except Exception:
            return  # still incomplete: caught by the next check
        if len(blob) == length:
            with open(path, "r+b") as f:
                f.seek(int(table["tortilla:offset"].iloc[i]))
                f.write(blob)

    with ThreadPoolExecutor(max_workers=NUM_CONNECTIONS) as executor:
        list(executor.map(fetch, rows))


def download_site(table, path):
    """Copy the patches of ``table`` into a single local tortilla file.

    The file is written under a temporary name and only renamed to ``path`` once
    every patch has been checked, so ``path`` never holds a partial download.

    Args:
        table: rows of the (remote) tortilla dataframe to copy.
        path: destination file.

    Raises:
        OSError: not enough disk space, or patches still missing after retries.
    """
    import tacoreader

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = int(table["tortilla:length"].sum())
    free = shutil.disk_usage(path.parent).free
    # tacoreader writes through a memory map, which crashes the process on a full disk.
    if size * 1.02 > free:
        raise OSError(f"Not enough disk space in {path.parent}: {size / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free.")

    print(f"Downloading {path.stem}: {len(table)} patches, {size / 1e9:.2f} GB")
    tmp = path.with_name(path.name + ".part")
    try:
        tacoreader.compile(table, tmp, nworkers=NUM_CONNECTIONS, **STORAGE_OPTIONS)
        # tacoreader.compile ignores failed reads, hence the check and retries.
        local = tacoreader.load(str(tmp))
        remote = table.set_index("tortilla:id")
        bad = _incomplete_rows(tmp, local)
        for attempt in range(MAX_REPAIR_ATTEMPTS):
            if not bad:
                break
            print(f"{len(bad)} incomplete patch(es), downloading them again")
            time.sleep(2**attempt)
            _refetch(tmp, local, bad, remote)
            bad = _incomplete_rows(tmp, local)
        if bad or len(local) != len(table):
            raise OSError(f"Download of {path.stem} failed: {len(bad)} patch(es) still incomplete. Please try again.")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
