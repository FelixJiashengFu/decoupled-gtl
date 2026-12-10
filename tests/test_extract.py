"""Stage-1 checks that need no checkpoint: shapes and the physical invariances."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pmg = pytest.importorskip("pymatgen.core")

from dgtl.extract.graph import structure_to_graph, triplets
from dgtl.extract.models import CHECKPOINTS, DIMS, Extractor
from dgtl.extract.run import main


def _structure():
    lat = pmg.Lattice.from_parameters(3.9, 4.1, 6.3, 90, 95, 110)
    return pmg.Structure(lat, ["Li", "Co", "O", "O"], [[0, 0, 0.5], [0, 0, 0], [0.3, 0.6, 0.25], [0.7, 0.4, 0.75]])


def test_graph_respects_cutoff_and_neighbour_cap():
    g = structure_to_graph(_structure(), cutoff=6.0, max_neighbors=50)
    assert float(g["dist"].max()) <= 6.0
    assert int(torch.bincount(g["edge_index"][1]).max()) <= 50
    assert torch.allclose(g["vec"].norm(dim=1), g["dist"], atol=1e-4)


def test_triplets_exclude_backtracking():
    g = structure_to_graph(_structure(), cutoff=4.0)
    kj, ji, angle = triplets(g)
    src, dst = g["edge_index"]
    assert (dst[kj] == src[ji]).all()                    # k -> j feeds j -> i
    assert float(angle.min()) >= 0 and float(angle.max()) <= np.pi + 1e-6
    back = (src[kj] == dst[ji]) & (g["image"][kj] == -g["image"][ji]).all(1)
    assert not back.any()


def test_graph_rejects_bad_settings_and_disorder():
    structure = _structure()
    with pytest.raises(ValueError, match="cutoff"):
        structure_to_graph(structure, cutoff=float("nan"))
    with pytest.raises(ValueError, match="max_neighbors"):
        structure_to_graph(structure, max_neighbors=0)
    structure[0] = {"Li": 0.5, "Na": 0.5}
    with pytest.raises(ValueError, match="ordered crystal"):
        structure_to_graph(structure)


def test_periodic_images_beyond_adjacent_cell():
    structure = pmg.Structure(pmg.Lattice.cubic(2.5), ["Li"], [[0, 0, 0]])
    g = structure_to_graph(structure, cutoff=5.1)
    assert (g["image"].abs() == 2).any()
    assert torch.allclose(g["vec"].norm(dim=1), g["dist"])
    kj, ji, _ = triplets(g)
    assert kj.numel() == ji.numel() == len(g["dist"]) * (len(g["dist"]) - 1)


def test_checkpoint_requires_batchnorm_statistics_and_leaves_model_unchanged(tmp_path):
    extractor = Extractor("cgcnn")
    state = extractor.net.state_dict()
    initial = state["embedding_fc.weight"].clone()
    state["embedding_fc.weight"] = torch.zeros_like(initial)
    del state["convs.0.bn1.running_mean"]
    path = tmp_path / CHECKPOINTS["cgcnn"]
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="running_mean"):
        extractor.load_checkpoint(path)
    assert torch.equal(extractor.net.embedding_fc.weight, initial)


def test_extraction_cli_uses_weights_and_preserves_input_order(tmp_path):
    structures = [_structure(), _structure()]
    structures[1].scale_lattice(structures[1].volume * 2)
    model = Extractor("cgcnn")
    state = {
        f"module.module.{key}": value
        for key, value in model.net.state_dict().items()
        if not key.startswith("fc_out.")
    }
    torch.save({"state_dict": state}, tmp_path / CHECKPOINTS["cgcnn"])
    data = tmp_path / "structures.csv"
    pd.DataFrame({"structure": [repr(structure.as_dict()) for structure in structures]}).to_csv(data, index=False)
    out = tmp_path / "embeddings"
    args = ["--csv", str(data), "--structure-col", "structure", "--checkpoint-dir", str(tmp_path),
            "--out", str(out), "--gnns", "cgcnn", "--quiet"]
    main(args)
    embeddings = np.load(out / "cgcnn.npy")
    expected = np.stack([model(structure_to_graph(structure)).numpy() for structure in structures])
    assert embeddings.dtype == np.float32
    np.testing.assert_allclose(embeddings, expected)

    pd.DataFrame({"structure": [repr(structures[0].as_dict()), ""]}).to_csv(data, index=False)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    np.testing.assert_array_equal(np.load(out / "cgcnn.npy"), embeddings)


@pytest.mark.parametrize("name", ["cgcnn", "schnet", "dimenetpp"])
def test_embedding_shape_and_invariance(name):
    torch.manual_seed(0)
    m = Extractor(name)
    s = _structure()
    e = m(structure_to_graph(s))
    assert e.shape == (DIMS[name],) and torch.isfinite(e).all()
    sup = s.copy(); sup.make_supercell([2, 1, 1])        # same crystal, bigger cell
    e2 = m(structure_to_graph(sup))
    rot = s.copy()
    rot.apply_operation(pmg.SymmOp.from_axis_angle_and_translation([1, 2, 3], 37.0))   # rigid rotation
    e3 = m(structure_to_graph(rot))
    scale = float(e.abs().max()) + 1e-9
    assert float((e - e2).abs().max()) / scale < 1e-3
    assert float((e - e3).abs().max()) / scale < 1e-3
    far = s.copy(); far.scale_lattice(s.volume * 1.3)    # a different crystal must give a different vector
    assert float((e - m(structure_to_graph(far))).abs().max()) / scale > 1e-3
