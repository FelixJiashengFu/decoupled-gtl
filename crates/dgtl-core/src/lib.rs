pub mod kernels;
pub mod local_ridge;
pub mod ridge_path;
pub mod triplets;

pub use kernels::{fused_rbf_from_gram, sqdist_from_gram};
pub use local_ridge::{local_ridge_predict, topk_neighbors_from_gram};
pub use ridge_path::{ridge_max_contrib, ridge_path_cv_rmse, FoldRidgeData};
pub use triplets::build_triplets;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_local_ridge_matches_2pt_exact() {
        // Points: x0=[0,0], x1=[1,0], x2=[0,2], q=[0.5, 0]
        // Gram of X = [[0,0],[1,0],[0,2]]
        let x = [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]];
        let mut gtt = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                gtt[i * 3 + j] = x[i][0] * x[j][0] + x[i][1] * x[j][1];
            }
        }
        let q = [0.5, 0.0];
        let gq = vec![
            q[0] * x[0][0] + q[1] * x[0][1],
            q[0] * x[1][0] + q[1] * x[1][1],
            q[0] * x[2][0] + q[1] * x[2][1],
        ];
        let ytr = vec![1.0, 3.0, 5.0];
        let order = vec![0_i64, 1, 2];
        let pred = local_ridge_predict(&gtt, 3, &gq, 1, &ytr, &order, 3, 2, 1e-10).unwrap();
        assert!((pred[0] - 2.0).abs() < 1e-8);
    }

    #[test]
    fn test_topk_and_rbf_fused() {
        let gq = vec![1.0, 0.0, 2.0];
        let sq_q = vec![1.0];
        let sq_t = vec![1.0, 4.0, 4.0];
        // distances: 1+1-2=0, 1+4-0=5, 1+4-4=1 -> order: [0, 2, 1]
        let top = topk_neighbors_from_gram(&gq, &sq_q, &sq_t, 1, 3, 2).unwrap();
        assert_eq!(top, vec![0, 2]);
        let (k_mat, k_max) = fused_rbf_from_gram(&gq, &sq_q, &sq_t, 1, 3, 0.5).unwrap();
        assert!((k_mat[0] - 1.0).abs() < 1e-14);
        assert!((k_mat[1] - (-2.5_f64).exp()).abs() < 1e-14);
        assert!((k_mat[2] - (-0.5_f64).exp()).abs() < 1e-14);
        assert!((k_max[0] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_ridge_path_jensen_inequality() {
        // Fold 0 has SSE=0, Fold 1 has SSE>0 -> fold_weighted RMSE < pooled RMSE.
        let q0 = vec![0.0, 0.0];
        let q1 = vec![1.0, 1.0];
        let s = vec![1.0];
        let c = vec![1.0];
        let z0 = vec![0.0, 0.0];
        let z1 = vec![0.0, 0.0];
        let folds = [
            FoldRidgeData {
                q: &q0,
                n_val: 2,
                r: 1,
                s: &s,
                c: &c,
                z_val: &z0,
                ybar: 0.0,
                tol: 1e-12,
            },
            FoldRidgeData {
                q: &q1,
                n_val: 2,
                r: 1,
                s: &s,
                c: &c,
                z_val: &z1,
                ybar: 0.0,
                tol: 1e-12,
            },
        ];
        let pooled = ridge_path_cv_rmse(&folds, &[0.0], false).unwrap()[0];
        let weighted = ridge_path_cv_rmse(&folds, &[0.0], true).unwrap()[0];
        assert!((weighted - 0.5).abs() < 1e-12);
        assert!((pooled - (0.5_f64).sqrt()).abs() < 1e-12);
        assert!(weighted < pooled);
    }

    #[test]
    fn test_triplets_excludes_backtracking() {
        // Edge 0: 0 -> 1 (+x), Edge 1: 1 -> 0 (-x), Edge 2: 1 -> 2 (+y)
        let src = vec![0, 1, 1];
        let dst = vec![1, 0, 2];
        let image = vec![0; 9];
        let vec_arr = vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (kj, ji, ang) = build_triplets(&src, &dst, &image, &vec_arr, 3).unwrap();
        // Only valid non-backtracking pair: 0 (0->1) feeding 2 (1->2), angle = pi/2
        assert_eq!(kj, vec![0]);
        assert_eq!(ji, vec![2]);
        assert!((ang[0] - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    }
}
