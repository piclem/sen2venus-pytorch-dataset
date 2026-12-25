"""Offline unit tests for Sen2VenusV2 band bookkeeping and validation."""

import pytest

from sen2venus import Sen2VenusV2


class TestSen2VenusV2BandBookkeeping:
    def test_subsets_are_subset_of_band_orders(self):
        for name, bands in Sen2VenusV2.SUBSETS.items():
            assert set(bands) <= set(Sen2VenusV2.LR_BANDS), name
            assert set(bands) <= set(Sen2VenusV2.HR_BANDS), name

    def test_swir_only_on_lr_side(self):
        # SWIR bands exist in the Sentinel-2 (LR) order but not in the Venus (HR) order.
        assert set(Sen2VenusV2.SWIR_BANDS) <= set(Sen2VenusV2.LR_BANDS)
        assert not (set(Sen2VenusV2.SWIR_BANDS) & set(Sen2VenusV2.HR_BANDS))

    @pytest.mark.parametrize(
        "sample_id,expected",
        [
            ("SUDOUE-4_225_foo", "SUDOUE-4"),
            ("FGMANAUS_1", "FGMANAUS"),
            ("ES-IC3XG_0_1", "ES-IC3XG"),
        ],
    )
    def test_site_of_takes_prefix(self, sample_id, expected):
        assert Sen2VenusV2._site_of(sample_id) == expected


class TestSen2VenusV2Validation:
    """Constructor validation happens before any tacoreader/network call."""

    def test_bad_subset_raises_without_network(self):
        with pytest.raises(NotImplementedError):
            Sen2VenusV2(subset="bogus")

    def test_bad_return_type_raises_without_network(self):
        with pytest.raises(NotImplementedError):
            Sen2VenusV2(return_type="bad")
