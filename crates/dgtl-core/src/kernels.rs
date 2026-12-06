use rayon::prelude::*;

/// Compute RBF kernel matrix `K_ij = exp(-gamma * max(0, sq_a[i] + sq_b[j] - 2 * G_ij))`
/// and row-wise maximum similarity `max_j K_ij` in a single Rayon-parallel pass without
/// allocating an intermediate `(n_a, n_b)` distance array.
pub fn fused_rbf_from_gram(
    gram: &[f64],
    sq_a: &[f64],
    sq_b: &[f64],
    n_a: usize,
    n_b: usize,
    gamma: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if gram.len() != n_a * n_b {
        return Err(format!("gram length {} != {}*{}", gram.len(), n_a, n_b));
    }
    if sq_a.len() != n_a {
        return Err(format!("sq_a length {} != {}", sq_a.len(), n_a));
    }
    if sq_b.len() != n_b {
        return Err(format!("sq_b length {} != {}", sq_b.len(), n_b));
    }
    if gamma < 0.0 || !gamma.is_finite() {
        return Err(format!("invalid gamma={}", gamma));
    }

    let mut k_mat = vec![0.0_f64; n_a * n_b];
    let mut row_max = vec![0.0_f64; n_a];

    if n_a == 0 || n_b == 0 {
        return Ok((k_mat, row_max));
    }

    k_mat
        .par_chunks_mut(n_b)
        .zip(row_max.par_iter_mut())
        .enumerate()
        .for_each(|(i, (dst_row, max_out))| {
            let g_row = &gram[i * n_b..(i + 1) * n_b];
            let sa = sq_a[i];
            let mut m = f64::NEG_INFINITY;
            for j in 0..n_b {
                let d2 = (sa + sq_b[j] - 2.0 * g_row[j]).max(0.0);
                let kval = (-gamma * d2).exp();
                dst_row[j] = kval;
                if kval > m {
                    m = kval;
                }
            }
            *max_out = m;
        });

    Ok((k_mat, row_max))
}

/// Compute clamped squared Euclidean distances `max(0, sq_a[i] + sq_b[j] - 2 * G_ij)`
/// in parallel.
pub fn sqdist_from_gram(
    gram: &[f64],
    sq_a: &[f64],
    sq_b: &[f64],
    n_a: usize,
    n_b: usize,
) -> Result<Vec<f64>, String> {
    if gram.len() != n_a * n_b {
        return Err(format!("gram length {} != {}*{}", gram.len(), n_a, n_b));
    }
    if sq_a.len() != n_a || sq_b.len() != n_b {
        return Err("sq_a/sq_b length mismatch".to_string());
    }
    let mut out = vec![0.0_f64; n_a * n_b];
    if n_a == 0 || n_b == 0 {
        return Ok(out);
    }
    out.par_chunks_mut(n_b).enumerate().for_each(|(i, dst)| {
        let g_row = &gram[i * n_b..(i + 1) * n_b];
        let sa = sq_a[i];
        for j in 0..n_b {
            dst[j] = (sa + sq_b[j] - 2.0 * g_row[j]).max(0.0);
        }
    });
    Ok(out)
}
