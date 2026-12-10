"""Static dataset catalog: Zenodo v1 URLs/MD5s, file suffixes, and band metadata."""

# Band reference: (Sentinel-2 band, common name, central λ nm, S2 native GSD, subset)
BAND_REFERENCE = [
    ("B2", "Blue", 490, "10 m", "rgbnir"),
    ("B3", "Green", 560, "10 m", "rgbnir"),
    ("B4", "Red", 665, "10 m", "rgbnir"),
    ("B8", "NIR (broad)", 842, "10 m", "rgbnir"),
    ("B5", "Red-edge 1", 705, "20 m", "rededge"),
    ("B6", "Red-edge 2", 740, "20 m", "rededge"),
    ("B7", "Red-edge 3", 783, "20 m", "rededge"),
    ("B8A", "Red-edge 4 / NIR narrow", 865, "20 m", "rededge"),
    ("B11", "SWIR 1", 1610, "20 m", "swir (v2 LR only)"),
    ("B12", "SWIR 2", 2190, "20 m", "swir (v2 LR only)"),
]


class Sen2VenusURLs:
    """Helper class for Sen2Venus Dataset URLs."""

    urls = [
        ("https://zenodo.org/record/6514159/files/ALSACE.7z?download=1", "ecbf57fc83a8c8ca47ab421642bbef57"),
        ("https://zenodo.org/record/6514159/files/ANJI.7z?download=1", "2b6521e2fd43fc220557d1a171f94c06"),
        ("https://zenodo.org/record/6514159/files/ARM.7z?download=1", "9c264cd01640707f483f78a88c1a40c8"),
        ("https://zenodo.org/record/6514159/files/ATTO.7z?download=1", "c6d7905816f8c807e5a87f4a2d09a4ae"),
        ("https://zenodo.org/record/6514159/files/BAMBENW2.7z?download=1", "f804161f30c295dab1172e904ecb38be"),
        ("https://zenodo.org/record/6514159/files/BENGA.7z?download=1", "a3bdc8fd5ac049b2d07b308fc1f0706a"),
        ("https://zenodo.org/record/6514159/files/ES-IC3XG.7z?download=1", "e7a19cd51f048a006688f6b2ea795d55"),
        ("https://zenodo.org/record/6514159/files/ES-LTERA.7z?download=1", "226cd7c10689f9aad92c760d9c1899fe"),
        ("https://zenodo.org/record/6514159/files/ESGISB-1.7z?download=1", "ab1c0e9a70c566d6fe8b94ba421a15d6"),
        ("https://zenodo.org/record/6514159/files/ESGISB-2.7z?download=1", "20196e6e963170e641fc805330077434"),
        ("https://zenodo.org/record/6514159/files/ESGISB-3.7z?download=1", "ac42ab2ddb89975b55395ace90ecc0a6"),
        ("https://zenodo.org/record/6514159/files/ESTUAMAR.7z?download=1", "2b540369499c7b9882f7e195699e9438"),
        ("https://zenodo.org/record/6514159/files/FGMANAUS.7z?download=1", "06d422d9f4ba0c2ed1087c2a7f0339c5"),
        ("https://zenodo.org/record/6514159/files/FR-BIL.7z?download=1", "c4305e091b61de5583842f71b4122ed3"),
        ("https://zenodo.org/record/6514159/files/FR-LAM.7z?download=1", "1bceb23259d7f101ee0e1df141b5e550"),
        ("https://zenodo.org/record/6514159/files/FR-LQ1.7z?download=1", "535489d0d3bc23e8e7646a20b99575e6"),
        ("https://zenodo.org/record/6514159/files/JAM2018.7z?download=1", "2e2a6de2b5842ce86d074ebd8c68354b"),
        ("https://zenodo.org/record/6514159/files/K34-AMAZ.7z?download=1", "7abf9ef3f89bd30b905c0029169b88d1"),
        ("https://zenodo.org/record/6514159/files/KUDALIAR.7z?download=1", "1427c8a4bc1e238c5c63e434fd6d31c6"),
        ("https://zenodo.org/record/6514159/files/LERIDA-1.7z?download=1", "d507dcbc1b92676410df9e4f650ea23b"),
        ("https://zenodo.org/record/6514159/files/MAD-AMBO.7z?download=1", "49e43cd47ecdc5360c83e448eaf73fbb"),
        ("https://zenodo.org/record/6514159/files/NARYN.7z?download=1", "56474220d0014e53aa0c96ea93c03bc9"),
        ("https://zenodo.org/record/6514159/files/SO1.7z?download=1", "62b5ce44dc641639079c15227cdbd794"),
        ("https://zenodo.org/record/6514159/files/SO2.7z?download=1", "59afd969b950f90df0f8ce8b1dbccd62"),
        ("https://zenodo.org/record/6514159/files/SUDOUE-2.7z?download=1", "5aed36a3d5e9746e5f5c438d10fae413"),
        ("https://zenodo.org/record/6514159/files/SUDOUE-3.7z?download=1", "0eeb556caaae171b8fbd0696f4757308"),
        ("https://zenodo.org/record/6514159/files/SUDOUE-4.7z?download=1", "aac762b62ac240720d34d5bb3fc4a906"),
        ("https://zenodo.org/record/6514159/files/SUDOUE-5.7z?download=1", "69042546af7bd25a0398b04c2ce60057"),
        ("https://zenodo.org/record/6514159/files/SUDOUE-6.7z?download=1", "ca143d2a2a56db30ab82c33420433e01"),
    ]

    def get_url(self, site):
        for url, md5 in self.urls:
            if site in url:
                return url, md5
        raise ValueError(f"Site {site} not found in urls")

    def get_sites_list(self):
        return [url.split("/")[-1].split(".7z")[0] for url, _md5 in self.urls]


class Sen2VenusSubsetSuffixes:
    """File suffixes for Sen2Venµs v1 stacked ``.pt`` tensors."""

    sen_rgbnir = "_10m_b2b3b4b8.pt"
    sen_rededge = "_20m_b4b5b6b8a.pt"
    venus_rgbnir = "_05m_b2b3b4b8.pt"
    venus_rededge = "_05m_b4b5b6b8a.pt"
