import numpy as np
import pandas as pd
import pytest

from dgtl.data import Dataset, count_atoms, load_custom, load_lic
from dgtl.splits import make_split


def _lic_fixture(tmp_path, keys):
    directory = tmp_path / "lic"
    embeddings = directory / "embeddings"
    embeddings.mkdir(parents=True)
    table = pd.DataFrame({
        "sort": [3, 1, 2],
        "Host_composition": ["C8", "NbSe2", "Ag2Sn2"],
        "Ef (eV/f.u.)": [-18.0, -4.0, -15.0],
        "efermi (eV)": [2.0, np.nan, 1.0],
    })
    table.to_csv(directory / "LC_database_rev_with_cif.csv", index=False)
    np.save(embeddings / "CGCNN_lc_data_10000_emb_x.npy", [[20.0], [30.0], [10.0]])
    np.save(embeddings / "CGCNN_lc_data_10000_sort.npy", keys)


def test_lic_aligns_sorted_csv_with_shuffled_embeddings(tmp_path):
    _lic_fixture(tmp_path, [2, 3, 1])
    eform = load_lic(tmp_path, gnns=["cgcnn"])
    np.testing.assert_array_equal(eform.X[:, 0], [10, 20, 30])
    np.testing.assert_array_equal(eform.y, [-1, -3, -2])
    efermi = load_lic(tmp_path, gnns=["cgcnn"], target="efermi")
    np.testing.assert_array_equal(efermi.X[:, 0], [20, 30])
    np.testing.assert_array_equal(efermi.y, [1, 2])


@pytest.mark.parametrize(("keys", "message"), [
    ([2, 2, 1], "duplicate row keys"),
    ([2.0, 3.5, 1.0], "integer row keys"),
    ([2, 3], "3 rows"),
    ([2, 4, 1], "has no embedding"),
])
def test_lic_rejects_ambiguous_or_misaligned_keys(tmp_path, keys, message):
    _lic_fixture(tmp_path, keys)
    with pytest.raises(ValueError, match=message):
        load_lic(tmp_path, gnns=["cgcnn"])


def test_plain_formula_rejects_partial_match():
    with pytest.raises(ValueError, match="plain formula"):
        count_atoms("Ca(OH)2")


def test_custom_rejects_invalid_feature_arrays(tmp_path):
    csv = tmp_path / "samples.csv"
    csv.write_text("label,host\n1,A\n2,B\n")
    emb = tmp_path / "representation.npy"
    np.save(emb, [3.0, 4.0])
    with pytest.raises(ValueError, match="numeric matrix"):
        load_custom(csv, [emb], "label", group="host")
    np.save(emb, [[3.0], [np.inf]])
    with pytest.raises(ValueError, match="feature values must be finite"):
        load_custom(csv, [emb], "label", group="host")
    np.save(emb, [[3.0], [4.0]])
    with pytest.raises(ValueError, match="duplicate feature block name"):
        load_custom(csv, [emb, emb], "label")
    csv.write_text("label,host\n1,A\n,B\n")
    with pytest.raises(ValueError, match="target 'label' must contain finite"):
        load_custom(csv, [emb], "label")


@pytest.fixture
def small_dataset():
    return Dataset("sample", np.arange(6).reshape(-1, 1), np.arange(6),
                   pd.DataFrame({"group": ["A", "A", "B", "B", "C", "C"]}, index=range(10, 16)),
                   "label", "", {"feature": (0, 1)})


def test_subset_uses_positional_rows_for_all_arrays(small_dataset):
    subset = small_dataset.subset(np.array([4, 0, 3]))
    np.testing.assert_array_equal(subset.X[:, 0], [4, 0, 3])
    np.testing.assert_array_equal(subset.y, [4, 0, 3])
    assert list(subset.meta["group"]) == ["C", "A", "B"]


def test_grouped_split_requires_enough_distinct_validation_groups(small_dataset):
    split = make_split(small_dataset, "target_group", upper=4, n_folds=2)
    assert split.test.tolist() == [False, False, False, False, True, True]
    with pytest.raises(ValueError, match="validation pool needs at least 3 distinct groups"):
        make_split(small_dataset, "target_group", upper=4, n_folds=3)
    small_dataset.meta = small_dataset.meta.drop(columns="group")
    with pytest.raises(ValueError, match="requires a 'group' metadata column"):
        make_split(small_dataset, "target_group", upper=4, n_folds=2)


def test_split_rejects_invalid_scenario_metadata(small_dataset):
    small_dataset.meta["dataset"] = ["MP18", "MP18", "MP18", "MP21", "MP21", "MP99"]
    small_dataset.meta["nelements"] = [1, 1, 2, 2.5, 2, 3]
    with pytest.raises(ValueError, match="only MP18 and MP21"):
        make_split(small_dataset, "temporal", n_folds=2)
    with pytest.raises(ValueError, match="positive integer values"):
        make_split(small_dataset, "nelements", n_folds=2)
    with pytest.raises(ValueError, match="non-NaN bounds"):
        make_split(small_dataset, "target", lower=3, upper=2, n_folds=2)
