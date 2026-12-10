# Examples
To run the examples, make sure you have installed the package and moved to this examples folder (`cd examples`).

## 🏁 `quickstart_v1.py`
The [quickstart_v1.py](./quickstart_v1.py) script showcases the `Sen2Venus` class (a torch `ConcatDataset` of `Sen2VenusSite` datasets) with a simple example of multi-site dataset loading using 2 sites (`SUDOUE-4`, `FGMANAUS`).

```bash
python quickstart_v1.py
```


## 🏁 `quickstart_site.py`
The [quickstart_site.py](./quickstart_site.py) script showcases the `Sen2VenusSite` class with a simple example of single-site dataset loading (`SUDOUE-4`).

```bash
python quickstart_site.py
```


## 🆕 `quickstart_v2.py`
The [quickstart_v2.py](./quickstart_v2.py) script showcases `Sen2VenusV2` (requires `pip install 'sen2venus-pytorch-dataset[v2]'`).

```bash
python quickstart_v2.py
```


## 🤖 `training/train_spl.py`
The [training/train_spl.py](./training/train_spl.py) script showcases the full training of a SRGAN model on all AOIs.

⚠️ you need 100+ GB of free disk space to download all sites/subdatasets.

```bash
# install training dependencies
pip install -r training/requirements.txt
# clone the forked sr-pytorch-lightning
git submodule init
git submodule update
# use cuda or cpu, modify the root to use a read-efficient disk location such as a local SSD disk 
python training/train_spl.py train --device cuda --datasets_root .
# follow training evolution with tensorboard
tensorboard --logdir ./lightning_logs --host 0.0.0.0
```

If you have access to a STAC catalog (defaults to Earth Search), you can also perform prediction on some AOI / TOI:
```
python training/train_spl.py predict <path to checkpoint> --aoi='(1.563,43.675,1.594,43.697)' --toi='2023-07'
```


## 🔍 `visualize_samples.py`
The [visualize_samples.py](./visualize_samples.py) script showcases some data visualisation using matplotlib.
```bash
# make sure you have matplotlib - pip install matplotlib
python visualize_samples.py
```