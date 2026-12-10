"""Backwards-compatibility shim for ``sen2venus.dataset.sen2venus``."""

from sen2venus.catalog import Sen2VenusSubsetSuffixes, Sen2VenusURLs
from sen2venus.v1 import Sen2Venus, Sen2VenusSite
from sen2venus.v2 import Sen2VenusV2


def _build_augmentations():
    from sen2venus.transforms import build_augmentations

    return build_augmentations()


__all__ = [
    "Sen2Venus",
    "Sen2VenusSite",
    "Sen2VenusSubsetSuffixes",
    "Sen2VenusURLs",
    "Sen2VenusV2",
    "_build_augmentations",
]
