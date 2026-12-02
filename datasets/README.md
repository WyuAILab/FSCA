# Data files and task definitions

The code expects the **preprocessed cross-scene task files** listed below. These are the inputs used by the manuscript experiments. The original public scenes may have different spectral dimensions, crops or label numbering; renaming raw downloads does not reproduce this preprocessing. `checksums.json` identifies the exact input files.

Original data resources:

- Houston: [2013 IEEE GRSS Data Fusion Contest](https://www.grss-ieee.org/community/technical-committees/2013-ieee-grss-data-fusion-contest/) and [2018 IEEE GRSS Data Fusion Contest](https://www.grss-ieee.org/community/technical-committees/2018-ieee-grss-data-fusion-contest/).
- Dioni and Loukia: [HyRANK Hyperspectral Satellite Dataset I](https://doi.org/10.5281/zenodo.1222202), described in the [ISPRS project report](https://www.isprs.org/society/si/SI-2017/ISPRS-SI2017-TC3_WG4_Karantzalos_Report.pdf).
- Pavia: [UPV/EHU hyperspectral scene resource](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes).

Image cubes and annotation arrays are not bundled in this code repository. Retain the original providers' data-use and citation requirements when obtaining them.

## Required directory structure

```text
datasets/
  dataset_config.json
  dataset_params.json
  checksums.json
  Houston_7gt/
    Houston13.mat
    Houston13_7gt.mat
  Houston18/
    Houston18_OS.npy
    Houston18_OS_gt.npy
  HyRANK/
    Dioni.mat
    Dioni_gt_out68.mat
    Loukia.mat
    Loukia_gt_out68.mat
  Pavia_7gt/
    paviaU.mat
    paviaU_gt_7.mat
  PaviaC/
    PaviaC_OS.npy
    PaviaC_OS_gt.npy
```

Arrays use `(height, width, bands)` for the image and `(height, width)` for the ground truth. Zero denotes unannotated background in the label maps.

| Scene | Image array key | Label array key | Bands used |
|---|---|---|---:|
| Houston 2013 | `ori_data` | `map` | 48 |
| Houston 2018 | NumPy array | NumPy array | 48 |
| Dioni | `ori_data` | `map` | 176 |
| Loukia | `ori_data` | `map` | 176 |
| Pavia University | `paviaU` | `paviaU_gt_7` | 102 |
| Pavia Center | NumPy array | NumPy array | 102 |

## Label splits

These IDs refer to the preprocessed files above. The loader maps the shared classes to consecutive model labels and pools target-private classes into one unknown class.

| Task | Shared class IDs | Target-private class IDs |
|---|---|---|
| HU13–HU18 | 1–7 | 8–19 |
| Dioni–Loukia | 1, 2, 3, 4, 5, 6, 8, 10, 12 | 7, 9, 11 |
| PU–PC | 1–7 | 9 |

`dataset_params.json` records the exact label lists and learning rates. The target label map builds the evaluation split; it does not supervise full-scene training or determine which target pixels enter the training loader. In the optional foreground-only comparison, the foreground mask additionally defines the target training pool.

## Verify inputs

```bash
python scripts/check_data.py
python scripts/check_data.py --tasks HU
```

The default check computes SHA-256 for the required files. `--skip-checksum` checks presence only and is useful for inspecting another prepared data directory; it does not establish equivalence to the manuscript inputs.
