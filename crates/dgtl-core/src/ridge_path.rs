use rayon::prelude::*;

/// Per-fold spectral state from `RidgeSession` used to evaluate all `alpha` values in one sweep.
pub struct FoldRidgeData<'a> {
    pub q: &'a [f64],
    pub n_val: usize,
    pub r: usize,
    pub s: &'a [f64],
    pub c: &'a [f64],
    pub z_val: &'a [f64],
    pub ybar: f64,
    pub tol: f64,
}

/// Compute CV RMSE across an entire `alphas` grid in parallel.
///
/// - When `fold_weighted == false` (default in `dgtl`), returns the pooled OOF RMSE
///   `sqrt(sum_k SSE_k / sum_k n_k)`.
/// - When `fold_weighted == true` (matching upstream `src/dtl/training.py`), returns the
///   sample-weighted fold RMSE `(sum_k n_k * sqrt(SSE_k / n_k)) / sum_k n_k`.
pub fn ridge_path_cv_rmse(
    folds: &[FoldRidgeData<'_>],
    alphas: &[f64],
    fold_weighted: bool,
) -> Result<Vec<f64>, String> {
    if folds.is_empty() {
        return Err("folds must be non-empty".to_string());
    }
    if alphas.iter().any(|alpha| !alpha.is_finite() || *alpha < 0.0) {
        return Err("alphas must be finite and non-negative".to_string());
    }
    let mut n_total = 0usize;
    for (k, f) in folds.iter().enumerate() {
        if f.q.len() != f.n_val * f.r {
            return Err(format!("fold {k}: q length {} != {}*{}", f.q.len(), f.n_val, f.r));
        }
        if f.s.len() != f.r || f.c.len() != f.r {
            return Err(format!("fold {k}: s/c length != r={}", f.r));
        }
        if f.z_val.len() != f.n_val {
            return Err(format!("fold {k}: z_val length != {}", f.n_val));
        }
        n_total += f.n_val;
    }
    if n_total == 0 {
        return Err("total validation rows must be > 0".to_string());
    }

    let max_r = folds.iter().map(|f| f.r).max().unwrap_or(0);
    let n_total_f = n_total as f64;

    let scores: Vec<f64> = alphas
        .par_iter()
        .map_init(
            || vec![0.0_f64; max_r],
            |w_buf, &alpha| {
                let mut total_sse = 0.0_f64;
                let mut weighted_fold_rmse = 0.0_f64;
                for f in folds {
                    let r = f.r;
                    let w = &mut w_buf[..r];
                    for m in 0..r {
                        let sm = f.s[m];
                        w[m] = if sm > f.tol {
                            f.c[m] / (sm.max(1e-300) + alpha)
                        } else {
                            0.0
                        };
                    }
                    let mut sse = 0.0_f64;
                    for row in 0..f.n_val {
                        let q_row = &f.q[row * r..(row + 1) * r];
                        let mut pred = f.ybar;
                        for m in 0..r {
                            pred += q_row[m] * w[m];
                        }
                        let diff = pred - f.z_val[row];
                        sse += diff * diff;
                    }
                    if fold_weighted {
                        let nf = f.n_val as f64;
                        if f.n_val > 0 {
                            weighted_fold_rmse += nf * (sse / nf).sqrt();
                        }
                    } else {
                        total_sse += sse;
                    }
                }
                if fold_weighted {
                    weighted_fold_rmse / n_total_f
                } else {
                    (total_sse / n_total_f).sqrt()
                }
            },
        )
        .collect();

    Ok(scores)
}

/// Ridge coefficient-contribution diagnostic (Paper Sec. IV E): `max_j |x_{ij} * w_j|`.
pub fn ridge_max_contrib(
    x_query: &[f64],
    n_q: usize,
    d: usize,
    coef: &[f64],
) -> Result<Vec<f64>, String> {
    if x_query.len() != n_q * d {
        return Err(format!("x_query length {} != {}*{}", x_query.len(), n_q, d));
    }
    if coef.len() != d {
        return Err(format!("coef length {} != {}", coef.len(), d));
    }
    let out: Vec<f64> = (0..n_q)
        .into_par_iter()
        .map(|i| {
            let row = &x_query[i * d..(i + 1) * d];
            let mut m = 0.0_f64;
            for j in 0..d {
                let v = (row[j] * coef[j]).abs();
                if v > m {
                    m = v;
                }
            }
            m
        })
        .collect();
    Ok(out)
}
