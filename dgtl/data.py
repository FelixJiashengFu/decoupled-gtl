"""Dataset loading: targets and metadata from CSV, features from embedding .npy files."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# short name -> file stem used by the published embeddings
GNN_STEMS = {
    "cgcnn": "CGCNN",
    "schnet": "schnet_mean",
    "dimenetpp": "DimeNetPlusPlus_multi_mean",
}
ALL_GNNS = tuple(GNN_STEMS)

# AoI columns that are not matminer descriptors
_AOI_META = [
    "material_id", "formula_pretty", "formula_anonymous", "formation_energy_per_atom",
    "energy_above_hull", "is_metal", "is_stable", "ordering", "uncorrected_energy_per_atom",
    "energy_per_atom", "nelements", "nsites", "elements", "task_ids", "space_group_number",
    "k_voigt", "g_voigt", "structure_as_dict", "dataset",
]
_AOI_COLUMNS = ["material_id", "formula_pretty", "formation_energy_per_atom", "nelements",
                "nsites", "dataset"]
_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]*)([1-9]\d*)?")


@dataclass
class Dataset:
    name: str
    X: np.ndarray            # (n, d) raw features, float64
    y: np.ndarray            # (n,) target
    meta: pd.DataFrame       # one row per sample, aligned with X / y
    target: str
    unit: str
    feature_blocks: dict[str, tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.X.ndim != 2 or self.X.shape[1] == 0 or self.y.ndim != 1:
            raise ValueError("expected a feature matrix with at least one column and a 1D target")
        if len(self.X) != len(self.y) or len(self.meta) != len(self.y):
            raise ValueError("features, targets, and metadata must have the same number of rows")

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "Dataset":
        rows = np.asarray(mask)
        return Dataset(self.name, self.X[rows], self.y[rows], self.meta.iloc[rows].reset_index(drop=True),
                       self.target, self.unit, self.feature_blocks.copy())


def count_atoms(formula: str) -> int:
    """Number of atoms in a plain formula such as 'Ag2Sn2' (no brackets)."""
    tokens = list(_FORMULA_TOKEN.finditer(formula)) if isinstance(formula, str) else []
    if not tokens or "".join(match[0] for match in tokens) != formula:
        raise ValueError(f"expected a plain formula with positive integer counts, got {formula!r}")
    return sum(int(match[2] or 1) for match in tokens)


def _require_columns(meta: pd.DataFrame, columns, source: Path) -> None:
    missing = [column for column in columns if column not in meta]
    if missing:
        raise ValueError(f"{source}: missing required column(s): {', '.join(missing)}")


def _target_values(meta: pd.DataFrame, column: str, source: Path) -> np.ndarray:
    try:
        values = meta[column].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{source}: target {column!r} must contain numeric values") from e
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{source}: target {column!r} must contain finite values and at least one row")
    return values


def _load_array(path: Path) -> np.ndarray:
    with path.open("rb") as file:
        values = np.load(file, allow_pickle=False)
        if not isinstance(values, np.ndarray):
            raise ValueError(f"{path}: expected a single NumPy .npy array")
    return values


def _embedding_matrix(path: Path) -> np.ndarray:
    x = _load_array(path)
    if x.ndim != 2 or x.shape[1] == 0 or x.dtype.kind not in "buif":
        raise ValueError(f"{path}: expected a real numeric matrix with at least one column")
    return x


def _float_features(x: np.ndarray, source: Path) -> np.ndarray:
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"{source}: feature values must be finite")
    return x


def _integer_keys(values: np.ndarray, source: str) -> np.ndarray:
    if values.ndim == 2 and 1 in values.shape:
        values = values.ravel()
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError(f"{source}: expected a vector of integer row keys")
    if len(np.unique(values)) != len(values):
        raise ValueError(f"{source}: duplicate row keys")
    return values


def _load_embeddings(emb_dir: Path, stems: dict[str, str], gnns, sort_key: np.ndarray):
    gnns = tuple(gnns)
    if not gnns or len(set(gnns)) != len(gnns):
        raise ValueError("select at least one GNN without duplicates")
    for g in gnns:
        if g not in stems:
            raise ValueError(f"unknown GNN {g!r}; choose from {ALL_GNNS}")
    sort_key = _integer_keys(sort_key, "CSV 'sort' column")
    blocks, parts, start = {}, [], 0
    for g in gnns:
        stem = stems[g]
        emb_path = emb_dir / f"{stem}_emb_x.npy"
        key_path = emb_dir / f"{stem}_sort.npy"
        x = _embedding_matrix(emb_path)
        order = _integer_keys(_load_array(key_path), str(key_path))
        if len(x) != len(order):
            raise ValueError(f"{emb_path}: {len(x)} rows but {key_path.name} has {len(order)} keys")
        # align embedding rows to the CSV by the shared integer key
        pos = {int(k): i for i, k in enumerate(order)}
        try:
            idx = np.fromiter((pos[int(k)] for k in sort_key), dtype=np.int64, count=len(sort_key))
        except KeyError as e:
            raise ValueError(f"{stem}: CSV row key {e} has no embedding") from None
        parts.append(_float_features(x[idx], emb_path))
        blocks[g] = (start, start + x.shape[1])
        start += x.shape[1]
    return (parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)), blocks


def load_lic(data_dir: Path | str, gnns=ALL_GNNS, target: str = "eform") -> Dataset:
    """Layered intercalation compounds (9024 host + intercalant structures).

    target: 'eform' (formation energy per atom) or 'efermi' (Fermi energy, eV).
    """
    if target not in ("eform", "efermi"):
        raise ValueError("LIC target must be 'eform' or 'efermi'")
    d = Path(data_dir) / "lic"
    source = d / "LC_database_rev_with_cif.csv"
    meta = pd.read_csv(source, usecols=lambda c: c != "cif")
    columns = ["Host_composition", "Ef (eV/f.u.)", "sort"]
    if target == "efermi":
        columns.append("efermi (eV)")
    _require_columns(meta, columns, source)
    meta["n_atoms"] = meta["Host_composition"].map(count_atoms) + 1  # host + one intercalant atom
    meta["eform"] = pd.to_numeric(meta["Ef (eV/f.u.)"]) / meta["n_atoms"]
    meta = meta.rename(columns={"efermi (eV)": "efermi"})
    meta = meta.loc[meta[target].notna()].sort_values("sort").reset_index(drop=True)
    y = _target_values(meta, target, source)
    stems = {g: f"{GNN_STEMS[g]}_lc_data_10000" for g in GNN_STEMS}
    X, blocks = _load_embeddings(d / "embeddings", stems, gnns, meta["sort"].to_numpy())
    meta["group"] = meta["Host_composition"]
    unit = "eV/atom" if target == "eform" else "eV"
    return Dataset("lic", X, y, meta, target, unit, blocks)


def load_aoi(data_dir: Path | str, gnns=ALL_GNNS, features: str = "gnn") -> Dataset:
    """Alloys of Interest from the Materials Project (MP18 train, MP21 additions as test).

    features: 'gnn' (pretrained embeddings) or 'matminer' (the 273 hand-built descriptors
    shipped in the CSV, used as the classical-descriptor baseline).
    """
    if features not in ("gnn", "matminer"):
        raise ValueError("features must be 'gnn' or 'matminer'")
    d = Path(data_dir) / "aoi"
    source = d / "AoI_with_timestamp.csv"
    cols = None if features == "matminer" else _AOI_COLUMNS
    meta = pd.read_csv(source, usecols=cols)
    _require_columns(meta, _AOI_COLUMNS, source)
    meta["sort"] = np.arange(1, len(meta) + 1)
    meta["group"] = meta["formula_pretty"]
    if features == "gnn":
        stems = {g: f"{GNN_STEMS[g]}_mp_aoi" for g in GNN_STEMS}
        X, blocks = _load_embeddings(d / "embeddings", stems, gnns, meta["sort"].to_numpy())
    else:
        desc = [c for c in meta.columns if c not in _AOI_META + ["sort", "group"]]
        if not desc:
            raise ValueError(f"{source}: no matminer descriptor columns found")
        Xd = meta[desc].apply(pd.to_numeric)
        keep = Xd.notna().all(axis=1).to_numpy()  # 26 rows in the published table have missing descriptors
        meta, Xd = meta.loc[keep].reset_index(drop=True), Xd.loc[keep]
        X = _float_features(Xd.to_numpy(), source)
        blocks = {"matminer": (0, Xd.shape[1])}
        meta = meta[_AOI_COLUMNS + ["sort", "group"]]
    y = _target_values(meta, "formation_energy_per_atom", source)
    return Dataset("aoi", X, y, meta, "eform", "eV/atom", blocks)


def load_dataset(name: str, data_dir: Path | str, **kw) -> Dataset:
    if name == "lic":
        return load_lic(data_dir, **kw)
    if name == "aoi":
        return load_aoi(data_dir, **kw)
    raise ValueError(f"unknown dataset {name!r}")


def load_custom(csv: Path | str, embeddings: list[Path | str], target: str, group: str | None = None,
                unit: str = "") -> Dataset:
    """Your own data: a CSV (row order = embedding row order) plus one .npy per feature block."""
    if not embeddings:
        raise ValueError("at least one embedding .npy file is required")
    source = Path(csv)
    meta = pd.read_csv(source)
    _require_columns(meta, [target, group] if group else [target], source)
    y = _target_values(meta, target, source)
    parts, blocks, start = [], {}, 0
    for p in embeddings:
        p = Path(p)
        if p.stem in blocks:
            raise ValueError(f"duplicate feature block name {p.stem!r}; use distinct file stems")
        x = _embedding_matrix(p)
        if len(x) != len(meta):
            raise ValueError(f"{p}: {len(x)} rows but CSV has {len(meta)}")
        parts.append(_float_features(x, p))
        blocks[p.stem] = (start, start + x.shape[1])
        start += x.shape[1]
    if group:
        meta["group"] = meta[group]
    X = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    return Dataset(source.stem, X, y, meta, target, unit, blocks)
