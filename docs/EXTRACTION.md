# Extracting crystal embeddings with OC20 checkpoints

Use this guide when you have crystal structures and need feature arrays for a new regression. For LIC and AoI benchmark reproduction, the base installation can load the authors' aligned, precomputed arrays from `scripts/fetch_data.sh`.

中文读者可以用本页从 CIF 或 pymatgen 结构字典生成特征。复现论文的 LIC、AoI 基准时，请用作者归档的嵌入。下文记录了本地提取与归档的实测偏差、下载校验和样本比较步骤。

## Environment and checkpoints

```bash
python -m pip install -e ".[gnn]"
python -m dgtl.extract.run --help
```

Install a [PyTorch build for your platform][pytorch] first if you need to select a specific distribution, for example a CPU wheel. The extraction CLI uses CPU inference. The checkpoint audit below ran with Python 3.12.14, PyTorch 2.8.0+cpu, PyTorch Geometric 2.8.1, and pymatgen 2026.10.24 (pymatgen-core 2026.12.3). [PyTorch installation][pytorch]

The filenames below identify the legacy **OC20 S2EF All** checkpoints. OC20 lists other tasks with overlapping filenames, so use the exact URLs and compare the SHA-256 hashes. The SHA-256 values were computed from downloads checked on **2026-12-10**. Store the files outside Git, for example in `checkpoints/`. [FAIR-Chem legacy model zoo][model-zoo]

| Model | Defining representation | Dimension | Checkpoint |
| --- | --- | ---: | --- |
| CGCNN | Mean of node features after three convolutions | 512 | [`cgcnn_all.pt`][cgcnn] |
| SchNet large | Mean of node features after five interaction blocks | 1024 | [`schnet_all_large.pt`][schnet] |
| DimeNet++ | Edge embedding and three interaction outputs, each averaged over incoming edges per atom and then across atoms | 768 | [`dimenetpp_all.pt`][dimenet] |

```bash
mkdir -p checkpoints
curl -fL https://dl.fbaipublicfiles.com/opencatalystproject/models/2020_11/s2ef/cgcnn_all.pt -o checkpoints/cgcnn_all.pt
curl -fL https://dl.fbaipublicfiles.com/opencatalystproject/models/2020_11/s2ef/schnet_all_large.pt -o checkpoints/schnet_all_large.pt
curl -fL https://dl.fbaipublicfiles.com/opencatalystproject/models/2021_02/s2ef/dimenetpp_all.pt -o checkpoints/dimenetpp_all.pt

# On macOS, substitute shasum -a 256 for sha256sum.
sha256sum checkpoints/cgcnn_all.pt checkpoints/schnet_all_large.pt checkpoints/dimenetpp_all.pt
```

| File | SHA-256 |
| --- | --- |
| `cgcnn_all.pt` | `d6d06925f7a1e807c7cff9cc1d8d7e03c90d9b9d1552b0b8631e1befa71199a9` |
| `schnet_all_large.pt` | `1ee57fdfffed49c5ce9503f07385bcbbd06fd5684a6d6fe271cfb31495b2b019` |
| `dimenetpp_all.pt` | `6c5ae05f8e8293e7e0d9aa6fb775fd9d110bb5d84519edd47afa3354285df066` |

All three files loaded in PyTorch's weights-only mode. The loader validates parameters and inference buffers used to compute features, including CGCNN batch-normalization statistics. The legacy DimeNet++ file contains four `output_blocks.*.lin_up.bias` tensors which belong to the energy head. The embedding bypasses the energy head.

## Extract and fit a custom dataset

The first command expects `structures.csv` to contain a `cif` column with one complete CIF per CSV record. Quote multiline CIF fields using CSV quoting. A column of serialized pymatgen `Structure.as_dict()` values also works in JSON or Python literal syntax. Structures must be nonempty and ordered. `formation_energy` is a numeric target, and `family` holds the grouping keys for the example. For the default grouped split, provide at least five distinct nonempty families.

```bash
python -m dgtl.extract.run --csv structures.csv --structure-col cif \
  --checkpoint-dir checkpoints --gnns schnet,dimenetpp --out work/custom-emb

dgtl inspect --dataset custom --csv structures.csv --target formation_energy \
  --embeddings work/custom-emb/schnet.npy work/custom-emb/dimenetpp.npy \
  --group family --split group

dgtl run --dataset custom --csv structures.csv --target formation_energy \
  --embeddings work/custom-emb/schnet.npy work/custom-emb/dimenetpp.npy \
  --group family --split group --unit eV/atom --regressor ridge --output work/custom-ridge
```

Each `<model>.npy` is a two-dimensional `float32` array with one row per input record in CSV order. Supply the same CSV, with the same row order, when fitting the model. If you use `--max-rows` while testing the extractor, fit against the same prefix of the CSV. For later evaluation using a custom archive, extract the training and evaluation representations with the same code, checkpoints, and graph settings.

Graphs use a 6 Å radius and retain up to 50 nearest incoming edges per atom under three-dimensional periodic boundary conditions. CGCNN accepts atomic numbers through 100, SchNet through 99, and DimeNet++ through 94. Rigid transformations and equivalent supercells are checked on representative crystals. At tied distances on a cutoff or neighbor-cap boundary, graph membership can depend on numerical precision or neighbor order. The graph builder also excludes zero-length edges. [Graph code](../dgtl/extract/graph.py) · [Extraction tests](../tests/test_extract.py)

## Reference check against LIC and AoI

A CPU spot check on **2026-12-10** used publisher keys **1, 4, 7, 10, and 16** for each dataset, with the PyTorch triplet path. It matched each generated row to the corresponding archived row via the model-specific `*_sort.npy` keys. The table gives the maximum row-wise relative L2 error per model, rounded to two significant digits. It describes ten crystals and the downloads listed above. [Authors' data and extraction instructions][authors]

| Models used | LIC | AoI |
| --- | ---: | ---: |
| CGCNN | `3.4e-1` | `5.1e-1` |
| SchNet large | `7.5e-6` | `1.8e-6` |
| DimeNet++ | `5.2e-7` | `2.9e-5` |

SchNet and DimeNet++ were close on those rows. CGCNN matched the released checkpoint's tensor layout, but its vectors differed substantially from the archived ones. Use the published arrays for reported benchmark numbers, and use freshly extracted CGCNN only in a consistently regenerated custom feature set. The cause of its archive discrepancy and full-dataset numerical parity remain open.

To repeat the comparison, fetch the reference data and extract the first 16 records of each CSV.

```bash
bash scripts/fetch_data.sh data
DGTL_DISABLE_RUST=1 python -m dgtl.extract.run --dataset lic --data-dir data --checkpoint-dir checkpoints \
  --max-rows 16 --out work/lic-fresh
DGTL_DISABLE_RUST=1 python -m dgtl.extract.run --dataset aoi --data-dir data --checkpoint-dir checkpoints \
  --max-rows 16 --out work/aoi-fresh
```

```python
from pathlib import Path

import numpy as np
import pandas as pd

from dgtl.data import GNN_STEMS

positions = [0, 3, 6, 9, 15]
for dataset, suffix in [("lic", "lc_data_10000"), ("aoi", "mp_aoi")]:
    root = Path("data") / dataset
    if dataset == "lic":
        rows = pd.read_csv(root / "LC_database_rev_with_cif.csv", usecols=["sort"], nrows=16)
        keys = rows["sort"].to_numpy()[positions]
    else:
        keys = np.array(positions) + 1  # AoI keys are one-based CSV record positions.

    for model, stem in GNN_STEMS.items():
        archive = root / "embeddings" / f"{stem}_{suffix}"
        order = np.load(f"{archive}_sort.npy").ravel()
        by_key = {key: index for index, key in enumerate(order)}
        reference = np.load(f"{archive}_emb_x.npy", mmap_mode="r")[[by_key[key] for key in keys]]
        fresh = np.load(Path("work") / f"{dataset}-fresh" / f"{model}.npy")[positions]
        relative_l2 = np.linalg.norm(fresh - reference, axis=1) / np.linalg.norm(reference, axis=1)
        print(dataset, model, keys.tolist(), f"{relative_l2.max():.3e}")
```

[pytorch]: https://pytorch.org/get-started/locally/
[model-zoo]: https://github.com/FAIR-Chem/fairchem/blob/ff25d66a3d24dbf8159611c70188bdbcf12a76e4/MODELS.md#s2ef-models-optimized-for-efwt
[cgcnn]: https://dl.fbaipublicfiles.com/opencatalystproject/models/2020_11/s2ef/cgcnn_all.pt
[schnet]: https://dl.fbaipublicfiles.com/opencatalystproject/models/2020_11/s2ef/schnet_all_large.pt
[dimenet]: https://dl.fbaipublicfiles.com/opencatalystproject/models/2021_02/s2ef/dimenetpp_all.pt
[authors]: https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning/tree/b5a0ce65774c1a41918ea764f5f01bd8fbde0834
