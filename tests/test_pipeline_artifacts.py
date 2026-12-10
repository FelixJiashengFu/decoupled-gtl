import json

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from dgtl.cli import main
from dgtl.data import Dataset
from dgtl.experiments import run_config, select_configs
from dgtl.pipeline import metrics, run
from dgtl.splits import Split



def test_constant_target_has_undefined_r2():
    result = metrics([0.1, 0.1, 0.1], [0.2, 0.2, 0.2])
    assert result["r2"] is None
    assert result["rmse"] == pytest.approx(0.1)


@pytest.mark.parametrize("preprocessing", ["fold", "pool"])
def test_preprocessing_and_ensemble_use_the_expected_rows(preprocessing):
    X = np.array([[0.0], [2.0], [4.0], [8.0], [200.0]])
    y = np.array([1.0, 3.0, 6.0, 12.0, 900.0])
    ds = Dataset("toy", X, y, pd.DataFrame(index=range(len(y))), "y", "", {"x": (0, 1)})
    split = Split("custom", np.array([False] * 4 + [True]), np.array([0, 0, 1, 1, -1]), 2, "")
    seen = []

    class Head:
        name = "test_head"
        grid = [{}]

        def session(self, x_train, z_train, queries):
            seen.append((x_train, z_train, queries))

            class Model:
                def predict(self, params):
                    return {key: np.ones(len(query)) for key, query in queries.items()}

            return Model()

    result = run(ds, split, Head(), preprocessing=preprocessing)
    expected_oof = np.empty(4)
    for k, (x_train, z_train, queries) in enumerate(seen):
        train = split.pool & (split.fold != k)
        va = split.fold == k
        fit = train if preprocessing == "fold" else split.pool
        scaler = MinMaxScaler().fit(X[fit])
        np.testing.assert_allclose(x_train, scaler.transform(X[train]))
        np.testing.assert_allclose(queries["val"], scaler.transform(X[va]))
        np.testing.assert_allclose(queries["test"], scaler.transform(X[split.test]))
        mu, sd = y[fit].mean(), y[fit].std()
        np.testing.assert_allclose(z_train, (y[train] - mu) / sd)
        expected_oof[va[:4]] = mu + sd
    np.testing.assert_allclose(result.pred_oof, expected_oof)
    np.testing.assert_allclose(result.pred_test, [expected_oof.mean()])


def test_custom_cli_export_and_split_inspection(tmp_path, capsys):
    x = np.arange(16.0)
    pd.DataFrame({"label": 2 * x + 1, "host": np.repeat(list("abcd"), 4)}).to_csv(tmp_path / "y.csv", index=False)
    np.save(tmp_path / "X.npy", x[:, None])
    args = ["--dataset", "custom", "--target", "label", "--csv", str(tmp_path / "y.csv"),
            "--embeddings", str(tmp_path / "X.npy"), "--group", "host", "--unit", "eV",
            "--split", "target_group", "--upper", "24", "--n-folds", "3"]
    main(["inspect", *args])
    details = json.loads(capsys.readouterr().out)
    assert details["n_test"] == details["n_test_outside"] == 4
    assert details["group_overlap"] == 0

    output = tmp_path / "nested" / "run"
    main(["run", *args, "--regressor", "ridge", "--output", str(output), "--verbose"])
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert "CV RMSE" in captured.err
    assert summary["provenance"]["config"]["preprocessing"] == "fold"
    assert summary["test"]["rmse"] < 1e-10
    assert json.loads(output.with_suffix(".json").read_text(encoding="utf-8")) == summary
    with np.load(output.with_suffix(".npz")) as z:
        np.testing.assert_array_equal(z["y_test"], 2 * z["test_index"] + 1)
        np.testing.assert_array_equal(z["y_oof"], 2 * z["oof_index"] + 1)
        np.testing.assert_array_equal(z["fold"][z["test_index"]], -1)


def test_run_cache_rejects_different_protocol_and_corrupt_predictions(tmp_path, monkeypatch):
    x = np.linspace(-1, 1, 25)
    ds = Dataset("lic", x[:, None], x, pd.DataFrame({"sort": np.arange(1, 26)}),
                 "eform", "eV/atom", {"one": (0, 1)})
    monkeypatch.setattr("dgtl.experiments.load_dataset", lambda *a, **kw: ds)
    (config,) = select_configs("main", "lic/eform/random/ridge")
    first = run_config(config, ".", tmp_path)
    replay = run_config(config, ".", tmp_path)
    assert first["seconds"] == replay["seconds"]
    with pytest.raises(ValueError, match="provenance differs"):
        run_config(config, ".", tmp_path, preprocessing="pool")

    (npz,) = tmp_path.glob("*.npz")
    with npz.open("ab") as f:
        f.write(b"incomplete")
    with pytest.raises(ValueError, match="digest mismatch"):
        run_config(config, ".", tmp_path)
    replaced = run_config(config, ".", tmp_path, force=True, preprocessing="pool")
    assert replaced["preprocessing"] == "pool"
