//! `dgtl_core` — PyO3 + NumPy bindings exposing `dgtl-core` to Python.

use ::dgtl_core::{
    build_triplets as core_build_triplets, fused_rbf_from_gram as core_fused_rbf,
    local_ridge_predict as core_local_ridge_predict, ridge_max_contrib as core_ridge_max_contrib,
    ridge_path_cv_rmse as core_ridge_path_cv_rmse, sqdist_from_gram as core_sqdist_from_gram,
    topk_neighbors_from_gram as core_topk_neighbors, FoldRidgeData,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn to_py_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

fn require_contiguous_1d<'a, T: numpy::Element>(
    arr: &'a PyReadonlyArray1<'a, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))
}

fn require_contiguous_2d<'a, T: numpy::Element>(
    arr: &'a PyReadonlyArray2<'a, T>,
    name: &str,
) -> PyResult<(&'a [T], usize, usize)> {
    let shape = arr.shape();
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    let slice = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))?;
    Ok((slice, shape[0], shape[1]))
}

#[pyfunction]
fn local_ridge_predict<'py>(
    py: Python<'py>,
    gtt: PyReadonlyArray2<'py, f64>,
    gq: PyReadonlyArray2<'py, f64>,
    ytr: PyReadonlyArray1<'py, f64>,
    order: PyReadonlyArray2<'py, i64>,
    n_neighbors: usize,
    alpha: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (gtt_s, n_tr, n_tr2) = require_contiguous_2d(&gtt, "gtt")?;
    if n_tr != n_tr2 {
        return Err(PyValueError::new_err("gtt must be square"));
    }
    let (gq_s, n_q, n_tr_q) = require_contiguous_2d(&gq, "gq")?;
    if n_tr_q != n_tr {
        return Err(PyValueError::new_err("gq second dimension must match gtt"));
    }
    let ytr_s = require_contiguous_1d(&ytr, "ytr")?;
    let (ord_s, n_q_ord, stride) = require_contiguous_2d(&order, "order")?;
    if n_q_ord != n_q {
        return Err(PyValueError::new_err("order row count must match gq"));
    }

    let preds = py
        .detach(|| {
            core_local_ridge_predict(
                gtt_s,
                n_tr,
                gq_s,
                n_q,
                ytr_s,
                ord_s,
                stride,
                n_neighbors,
                alpha,
            )
        })
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, preds))
}

#[pyfunction]
fn topk_neighbors_from_gram<'py>(
    py: Python<'py>,
    gq: PyReadonlyArray2<'py, f64>,
    sq_q: PyReadonlyArray1<'py, f64>,
    sq_t: PyReadonlyArray1<'py, f64>,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let (gq_s, n_q, n_tr) = require_contiguous_2d(&gq, "gq")?;
    let sq_q_s = require_contiguous_1d(&sq_q, "sq_q")?;
    let sq_t_s = require_contiguous_1d(&sq_t, "sq_t")?;

    let idx = py
        .detach(|| core_topk_neighbors(gq_s, sq_q_s, sq_t_s, n_q, n_tr, k))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, idx)
        .reshape([n_q, k])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn fused_rbf_from_gram<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    sq_a: PyReadonlyArray1<'py, f64>,
    sq_b: PyReadonlyArray1<'py, f64>,
    gamma: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (gram_s, n_a, n_b) = require_contiguous_2d(&gram, "gram")?;
    let sq_a_s = require_contiguous_1d(&sq_a, "sq_a")?;
    let sq_b_s = require_contiguous_1d(&sq_b, "sq_b")?;

    let (k_mat, row_max) = py
        .detach(|| core_fused_rbf(gram_s, sq_a_s, sq_b_s, n_a, n_b, gamma))
        .map_err(to_py_err)?;
    let k_arr = PyArray1::from_vec(py, k_mat)
        .reshape([n_a, n_b])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let max_arr = PyArray1::from_vec(py, row_max);
    Ok((k_arr, max_arr))
}

#[pyfunction]
fn sqdist_from_gram<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    sq_a: PyReadonlyArray1<'py, f64>,
    sq_b: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (gram_s, n_a, n_b) = require_contiguous_2d(&gram, "gram")?;
    let sq_a_s = require_contiguous_1d(&sq_a, "sq_a")?;
    let sq_b_s = require_contiguous_1d(&sq_b, "sq_b")?;
    let out = py
        .detach(|| core_sqdist_from_gram(gram_s, sq_a_s, sq_b_s, n_a, n_b))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out)
        .reshape([n_a, n_b])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (q_folds, s_folds, c_folds, z_folds, ybars, tols, alphas, fold_weighted = false))]
#[allow(clippy::too_many_arguments)]
fn ridge_path_cv_rmse<'py>(
    py: Python<'py>,
    q_folds: Vec<PyReadonlyArray2<'py, f64>>,
    s_folds: Vec<PyReadonlyArray1<'py, f64>>,
    c_folds: Vec<PyReadonlyArray1<'py, f64>>,
    z_folds: Vec<PyReadonlyArray1<'py, f64>>,
    ybars: Vec<f64>,
    tols: Vec<f64>,
    alphas: PyReadonlyArray1<'py, f64>,
    fold_weighted: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_folds = q_folds.len();
    if s_folds.len() != n_folds
        || c_folds.len() != n_folds
        || z_folds.len() != n_folds
        || ybars.len() != n_folds
        || tols.len() != n_folds
    {
        return Err(PyValueError::new_err("fold list lengths must match"));
    }
    let alphas_s = require_contiguous_1d(&alphas, "alphas")?;

    let mut fold_data = Vec::with_capacity(n_folds);
    for k in 0..n_folds {
        let (q_s, n_val, r) = require_contiguous_2d(&q_folds[k], "q_folds[k]")?;
        let s_s = require_contiguous_1d(&s_folds[k], "s_folds[k]")?;
        let c_s = require_contiguous_1d(&c_folds[k], "c_folds[k]")?;
        let z_s = require_contiguous_1d(&z_folds[k], "z_folds[k]")?;
        fold_data.push(FoldRidgeData {
            q: q_s,
            n_val,
            r,
            s: s_s,
            c: c_s,
            z_val: z_s,
            ybar: ybars[k],
            tol: tols[k],
        });
    }

    let scores = py
        .detach(|| core_ridge_path_cv_rmse(&fold_data, alphas_s, fold_weighted))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, scores))
}

#[pyfunction]
fn ridge_max_contrib<'py>(
    py: Python<'py>,
    x_query: PyReadonlyArray2<'py, f64>,
    coef: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (x_s, n_q, d) = require_contiguous_2d(&x_query, "x_query")?;
    let c_s = require_contiguous_1d(&coef, "coef")?;
    let out = py
        .detach(|| core_ridge_max_contrib(x_s, n_q, d, c_s))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn build_triplets<'py>(
    py: Python<'py>,
    src: PyReadonlyArray1<'py, i64>,
    dst: PyReadonlyArray1<'py, i64>,
    image: PyReadonlyArray2<'py, i64>,
    vec: PyReadonlyArray2<'py, f64>,
    n_atoms: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let src_s = require_contiguous_1d(&src, "src")?;
    let dst_s = require_contiguous_1d(&dst, "dst")?;
    let (img_s, n_img, img_c) = require_contiguous_2d(&image, "image")?;
    if img_c != 3 || n_img != src_s.len() {
        return Err(PyValueError::new_err("image must have shape (n_edges, 3)"));
    }
    let (vec_s, n_vec, vec_c) = require_contiguous_2d(&vec, "vec")?;
    if vec_c != 3 || n_vec != src_s.len() {
        return Err(PyValueError::new_err("vec must have shape (n_edges, 3)"));
    }

    let (kj, ji, ang) = py
        .detach(|| core_build_triplets(src_s, dst_s, img_s, vec_s, n_atoms))
        .map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, kj),
        PyArray1::from_vec(py, ji),
        PyArray1::from_vec(py, ang),
    ))
}

#[pymodule]
#[pyo3(name = "dgtl_core")]
fn dgtl_core_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(local_ridge_predict, m)?)?;
    m.add_function(wrap_pyfunction!(topk_neighbors_from_gram, m)?)?;
    m.add_function(wrap_pyfunction!(fused_rbf_from_gram, m)?)?;
    m.add_function(wrap_pyfunction!(sqdist_from_gram, m)?)?;
    m.add_function(wrap_pyfunction!(ridge_path_cv_rmse, m)?)?;
    m.add_function(wrap_pyfunction!(ridge_max_contrib, m)?)?;
    m.add_function(wrap_pyfunction!(build_triplets, m)?)?;
    Ok(())
}
