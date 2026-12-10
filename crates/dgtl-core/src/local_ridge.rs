use rayon::prelude::*;

/// Solve symmetric positive-definite `A x = b` (`n x n` row-major) in-place via Cholesky `L L^T`.
/// Returns `false` if a non-positive pivot is encountered (caller falls back to pivoted solve).
fn cholesky_solve_inplace(n: usize, a: &mut [f64], b: &mut [f64]) -> bool {
    for i in 0..n {
        let row_i = i * n;
        for j in 0..i {
            let row_j = j * n;
            let mut sum = a[row_i + j];
            for k in 0..j {
                sum -= a[row_i + k] * a[row_j + k];
            }
            a[row_i + j] = sum / a[row_j + j];
        }
        let mut diag = a[row_i + i];
        for k in 0..i {
            let v = a[row_i + k];
            diag -= v * v;
        }
        if !(diag > 0.0 && diag.is_finite()) {
            return false;
        }
        a[row_i + i] = diag.sqrt();
    }

    // Forward substitution: L y = b
    for i in 0..n {
        let row_i = i * n;
        let mut sum = b[i];
        for k in 0..i {
            sum -= a[row_i + k] * b[k];
        }
        b[i] = sum / a[row_i + i];
    }

    // Back substitution: L^T x = y
    for i in (0..n).rev() {
        let mut sum = b[i];
        for k in (i + 1)..n {
            sum -= a[k * n + i] * b[k];
        }
        b[i] = sum / a[i * n + i];
    }
    true
}

/// Partial-pivoted Gaussian elimination fallback for near-singular matrices.
fn gaussian_solve_inplace(n: usize, a: &mut [f64], b: &mut [f64]) -> Result<(), String> {
    for col in 0..n {
        let mut piv = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_val {
                max_val = v;
                piv = row;
            }
        }
        if max_val <= 1e-30 || !max_val.is_finite() {
            return Err("singular local ridge system".to_string());
        }
        if piv != col {
            for k in col..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    for i in (0..n).rev() {
        let mut sum = b[i];
        for k in (i + 1)..n {
            sum -= a[i * n + k] * b[k];
        }
        b[i] = sum / a[i * n + i];
    }
    Ok(())
}

struct Scratch {
    nb: Vec<usize>,
    kq: Vec<f64>,
    yb: Vec<f64>,
    rm: Vec<f64>,
    kc: Vec<f64>,
    rhs: Vec<f64>,
    k_mat: Vec<f64>,
    k_backup: Vec<f64>,
}

impl Scratch {
    fn new(n: usize) -> Self {
        Self {
            nb: vec![0; n],
            kq: vec![0.0; n],
            yb: vec![0.0; n],
            rm: vec![0.0; n],
            kc: vec![0.0; n],
            rhs: vec![0.0; n],
            k_mat: vec![0.0; n * n],
            k_backup: Vec::new(),
        }
    }
}

/// Predict targets for `n_q` queries using doubly centered dual Local Ridge on each query's
/// `n_neighbors` nearest training points.
#[allow(clippy::too_many_arguments)]
pub fn local_ridge_predict(
    gtt: &[f64],
    n_tr: usize,
    gq: &[f64],
    n_q: usize,
    ytr: &[f64],
    order: &[i64],
    order_stride: usize,
    n_neighbors: usize,
    alpha: f64,
) -> Result<Vec<f64>, String> {
    if gtt.len() != n_tr * n_tr {
        return Err(format!("gtt length {} != {}*{}", gtt.len(), n_tr, n_tr));
    }
    if gq.len() != n_q * n_tr {
        return Err(format!("gq length {} != {}*{}", gq.len(), n_q, n_tr));
    }
    if ytr.len() != n_tr {
        return Err(format!("ytr length {} != {}", ytr.len(), n_tr));
    }
    if order.len() != n_q * order_stride {
        return Err(format!(
            "order length {} != {}*{}",
            order.len(),
            n_q,
            order_stride
        ));
    }
    if n_neighbors == 0 || n_neighbors > order_stride || n_neighbors > n_tr {
        return Err(format!(
            "invalid n_neighbors={} (order_stride={}, n_tr={})",
            n_neighbors, order_stride, n_tr
        ));
    }
    if !alpha.is_finite() || alpha < 0.0 {
        return Err("alpha must be finite and non-negative".to_string());
    }

    let n = n_neighbors;
    let reg = alpha.max(1e-10);
    let n_f = n as f64;
    let nn_f = (n * n) as f64;

    let mut preds = vec![0.0; n_q];
    preds
        .par_iter_mut()
        .enumerate()
        .try_for_each_init(
            || Scratch::new(n),
            |sc, (i, out)| -> Result<(), String> {
                let ord_row = &order[i * order_stride..i * order_stride + n];
                let gq_row = &gq[i * n_tr..(i + 1) * n_tr];

                let mut yb_sum = 0.0;
                let mut kq_sum = 0.0;
                for r in 0..n {
                    let idx_i64 = ord_row[r];
                    if idx_i64 < 0 || (idx_i64 as usize) >= n_tr {
                        return Err(format!("neighbor index {} out of bounds [0, {})", idx_i64, n_tr));
                    }
                    let idx = idx_i64 as usize;
                    sc.nb[r] = idx;
                    let yv = ytr[idx];
                    let kv = gq_row[idx];
                    sc.yb[r] = yv;
                    sc.kq[r] = kv;
                    yb_sum += yv;
                    kq_sum += kv;
                }
                let yb_mean = yb_sum / n_f;
                let kq_mean = kq_sum / n_f;

                sc.rm.fill(0.0);
                let mut k_sum = 0.0;
                for r in 0..n {
                    let gtt_row = &gtt[sc.nb[r] * n_tr..(sc.nb[r] + 1) * n_tr];
                    let k_dst = &mut sc.k_mat[r * n..(r + 1) * n];
                    for c in 0..n {
                        let v = gtt_row[sc.nb[c]];
                        k_dst[c] = v;
                        sc.rm[c] += v;
                        k_sum += v;
                    }
                }
                for c in 0..n {
                    sc.rm[c] /= n_f;
                }
                let k_mean = k_sum / nn_f;

                for r in 0..n {
                    let rm_r = sc.rm[r];
                    let k_dst = &mut sc.k_mat[r * n..(r + 1) * n];
                    for c in 0..n {
                        let centered = k_dst[c] - rm_r - sc.rm[c] + k_mean;
                        k_dst[c] = if r == c { centered + reg } else { centered };
                    }
                    sc.kc[r] = sc.kq[r] - rm_r - kq_mean + k_mean;
                    sc.rhs[r] = sc.yb[r] - yb_mean;
                }

                // Keep a copy only if Cholesky fails (almost never for SPD Gram + reg > 0).
                if !cholesky_solve_inplace(n, &mut sc.k_mat, &mut sc.rhs) {
                    sc.k_backup.resize(n * n, 0.0);
                    for r in 0..n {
                        let rm_r = sc.rm[r];
                        let gtt_row = &gtt[sc.nb[r] * n_tr..(sc.nb[r] + 1) * n_tr];
                        for c in 0..n {
                            let v = gtt_row[sc.nb[c]] - rm_r - sc.rm[c] + k_mean;
                            sc.k_backup[r * n + c] = if r == c { v + reg } else { v };
                        }
                        sc.rhs[r] = sc.yb[r] - yb_mean;
                    }
                    gaussian_solve_inplace(n, &mut sc.k_backup, &mut sc.rhs)?;
                }

                let mut dot = 0.0;
                for r in 0..n {
                    dot += sc.kc[r] * sc.rhs[r];
                }
                *out = dot + yb_mean;
                Ok(())
            },
        )?;

    Ok(preds)
}

/// Find the `k` nearest training indices per query from the Gram matrix `gq = X_q X_tr^T`
/// and squared row norms `sq_q`, `sq_t`, without materializing a full distance matrix.
pub fn topk_neighbors_from_gram(
    gq: &[f64],
    sq_q: &[f64],
    sq_t: &[f64],
    n_q: usize,
    n_tr: usize,
    k: usize,
) -> Result<Vec<i64>, String> {
    if gq.len() != n_q * n_tr {
        return Err(format!("gq length {} != {}*{}", gq.len(), n_q, n_tr));
    }
    if sq_q.len() != n_q {
        return Err(format!("sq_q length {} != {}", sq_q.len(), n_q));
    }
    if sq_t.len() != n_tr {
        return Err(format!("sq_t length {} != {}", sq_t.len(), n_tr));
    }
    if k == 0 || k > n_tr {
        return Err(format!("invalid k={} for n_tr={}", k, n_tr));
    }

    let mut out = vec![0_i64; n_q * k];
    out.par_chunks_mut(k)
        .enumerate()
        .for_each_init(
            || Vec::<(f64, usize)>::with_capacity(n_tr),
            |dists, (i, dst)| {
                dists.clear();
                let sq_i = sq_q[i];
                let g_row = &gq[i * n_tr..(i + 1) * n_tr];
                for j in 0..n_tr {
                    let d = (sq_i + sq_t[j] - 2.0 * g_row[j]).max(0.0);
                    dists.push((d, j));
                }
                let cmp = |a: &(f64, usize), b: &(f64, usize)| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                };
                if k < n_tr {
                    dists.select_nth_unstable_by(k - 1, cmp);
                    dists[..k].sort_unstable_by(cmp);
                } else {
                    dists.sort_unstable_by(cmp);
                }
                for r in 0..k {
                    dst[r] = dists[r].1 as i64;
                }
            },
        );
    Ok(out)
}
