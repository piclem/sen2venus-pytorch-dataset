"""Offline unit tests for the sen2venus public API, catalog, and v1 metadata."""

import re

import pytest

import sen2venus
from sen2venus import (
    BAND_REFERENCE,
    Sen2Venus,
    Sen2VenusSite,
    Sen2VenusSubsetSuffixes,
    Sen2VenusURLs,
    Sen2VenusV2,
)
from sen2venus.dataset import sen2venus as legacy_module

MD5_RE = re.compile(r"^[0-9a-f]{32}$")


def test_package_exposes_public_api():
    assert sen2venus.Sen2Venus is Sen2Venus
    assert sen2venus.Sen2VenusSite is Sen2VenusSite
    assert sen2venus.Sen2VenusURLs is Sen2VenusURLs
    assert sen2venus.Sen2VenusV2 is Sen2VenusV2
    assert sen2venus.Sen2VenusSubsetSuffixes is Sen2VenusSubsetSuffixes
    assert sen2venus.BAND_REFERENCE is BAND_REFERENCE


def test_legacy_dataset_module_shim():
    assert legacy_module.Sen2Venus is Sen2Venus
    assert legacy_module.Sen2VenusSite is Sen2VenusSite
    assert legacy_module.Sen2VenusURLs is Sen2VenusURLs
    assert legacy_module.Sen2VenusV2 is Sen2VenusV2
    assert legacy_module.Sen2VenusSubsetSuffixes is Sen2VenusSubsetSuffixes


def test_version_is_pep440_ish():
    assert re.match(r"^\d+\.\d+\.\d+", sen2venus.__version__)


class TestSen2VenusURLs:
    def test_sites_list_is_nonempty_and_unique(self):
        sites = Sen2VenusURLs().get_sites_list()
        assert len(sites) == len(Sen2VenusURLs.urls)
        assert len(set(sites)) == len(sites)  # no duplicate sites
        assert "SUDOUE-4" in sites

    def test_get_url_returns_url_and_valid_md5(self):
        url, md5 = Sen2VenusURLs().get_url("SUDOUE-4")
        assert "SUDOUE-4" in url
        assert url.startswith("https://")
        assert MD5_RE.match(md5)

    def test_every_entry_has_a_valid_md5(self):
        for url, md5 in Sen2VenusURLs.urls:
            assert url.startswith("https://zenodo.org/"), url
            assert MD5_RE.match(md5), (url, md5)

    def test_unknown_site_raises(self):
        with pytest.raises(ValueError):
            Sen2VenusURLs().get_url("NOT-A-REAL-SITE")


class TestSubsetSuffixes:
    def test_suffixes_are_pt_files(self):
        for attr in ("sen_rgbnir", "sen_rededge", "venus_rgbnir", "venus_rededge"):
            value = getattr(Sen2VenusSubsetSuffixes, attr)
            assert value.endswith(".pt"), (attr, value)


def test_augmentations_are_picklable():
    import pickle

    pytest.importorskip("kornia")
    from sen2venus.transforms import build_augmentations

    aug = build_augmentations()
    restored = pickle.loads(pickle.dumps(aug))
    assert restored is not None
