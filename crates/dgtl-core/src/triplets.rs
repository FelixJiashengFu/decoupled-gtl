use rayon::prelude::*;

/// Enumerate all non-backtracking `(k -> j -> i)` edge triplets and compute the angle
/// `atan2(||v_ji x v_kj||, v_ji . v_kj)` in `[0, pi]`, preserving exact edge order.
pub fn build_triplets(
    src: &[i64],
    dst: &[i64],
    image: &[i64],
    vec: &[f64],
    n_atoms: usize,
) -> Result<(Vec<i64>, Vec<i64>, Vec<f64>), String> {
    let n_edges = src.len();
    if dst.len() != n_edges {
        return Err(format!("dst length {} != src length {}", dst.len(), n_edges));
    }
    if image.len() != n_edges * 3 {
        return Err(format!("image length {} != {}*3", image.len(), n_edges));
    }
    if vec.len() != n_edges * 3 {
        return Err(format!("vec length {} != {}*3", vec.len(), n_edges));
    }
    if n_edges == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let mut counts = vec![0usize; n_atoms];
    for e in 0..n_edges {
        let d = dst[e];
        let s = src[e];
        if d < 0 || (d as usize) >= n_atoms || s < 0 || (s as usize) >= n_atoms {
            return Err(format!("edge {e} has out-of-range atom index ({s}, {d})"));
        }
        counts[d as usize] += 1;
    }

    let mut starts = vec![0usize; n_atoms + 1];
    for a in 0..n_atoms {
        starts[a + 1] = starts[a] + counts[a];
    }
    let mut write_pos = starts[..n_atoms].to_vec();
    let mut incoming_by_dst = vec![0usize; n_edges];
    for e in 0..n_edges {
        let d = dst[e] as usize;
        incoming_by_dst[write_pos[d]] = e;
        write_pos[d] += 1;
    }

    // Pass 1 (parallel): exact non-backtracking triplet count per edge ji.
    let per_edge_counts: Vec<usize> = (0..n_edges)
        .into_par_iter()
        .map(|ji| {
            let j = src[ji] as usize;
            let i = dst[ji];
            let ji3 = ji * 3;
            let im0 = image[ji3];
            let im1 = image[ji3 + 1];
            let im2 = image[ji3 + 2];
            let mut cnt = 0usize;
            for &kj in &incoming_by_dst[starts[j]..starts[j + 1]] {
                let kj3 = kj * 3;
                let back = src[kj] == i
                    && image[kj3].checked_neg() == Some(im0)
                    && image[kj3 + 1].checked_neg() == Some(im1)
                    && image[kj3 + 2].checked_neg() == Some(im2);
                if !back {
                    cnt += 1;
                }
            }
            cnt
        })
        .collect();

    let mut edge_offsets = Vec::with_capacity(n_edges + 1);
    edge_offsets.push(0usize);
    let mut total = 0usize;
    for &c in &per_edge_counts {
        total += c;
        edge_offsets.push(total);
    }

    let mut idx_kj = vec![0_i64; total];
    let mut idx_ji = vec![0_i64; total];
    let mut angles = vec![0.0_f64; total];

    // Pass 2: fill triplets and compute atan2(||v_ji x v_kj||, v_ji . v_kj).
    // For moderate graph sizes sequential fill avoids synchronization; for large graphs we chunk safely.
    if total < 20_000 {
        for ji in 0..n_edges {
            let j = src[ji] as usize;
            let i = dst[ji];
            let ji3 = ji * 3;
            let im0 = image[ji3];
            let im1 = image[ji3 + 1];
            let im2 = image[ji3 + 2];
            let vj0 = vec[ji3];
            let vj1 = vec[ji3 + 1];
            let vj2 = vec[ji3 + 2];
            let mut pos = edge_offsets[ji];
            for &kj in &incoming_by_dst[starts[j]..starts[j + 1]] {
                let kj3 = kj * 3;
                let back = src[kj] == i
                    && image[kj3].checked_neg() == Some(im0)
                    && image[kj3 + 1].checked_neg() == Some(im1)
                    && image[kj3 + 2].checked_neg() == Some(im2);
                if back {
                    continue;
                }
                let vk0 = vec[kj3];
                let vk1 = vec[kj3 + 1];
                let vk2 = vec[kj3 + 2];
                let dot = vj0 * vk0 + vj1 * vk1 + vj2 * vk2;
                let cx = vj1 * vk2 - vj2 * vk1;
                let cy = vj2 * vk0 - vj0 * vk2;
                let cz = vj0 * vk1 - vj1 * vk0;
                let cross_norm = (cx * cx + cy * cy + cz * cz).sqrt();
                idx_kj[pos] = kj as i64;
                idx_ji[pos] = ji as i64;
                angles[pos] = cross_norm.atan2(dot);
                pos += 1;
            }
        }
    } else {
        // Compute per-edge chunks in parallel and flatten deterministically.
        let chunks: Vec<(Vec<i64>, Vec<i64>, Vec<f64>)> = (0..n_edges)
            .into_par_iter()
            .map(|ji| {
                let cap = per_edge_counts[ji];
                let mut lkj = Vec::with_capacity(cap);
                let mut lji = Vec::with_capacity(cap);
                let mut lang = Vec::with_capacity(cap);
                let j = src[ji] as usize;
                let i = dst[ji];
                let ji3 = ji * 3;
                let im0 = image[ji3];
                let im1 = image[ji3 + 1];
                let im2 = image[ji3 + 2];
                let vj0 = vec[ji3];
                let vj1 = vec[ji3 + 1];
                let vj2 = vec[ji3 + 2];
                for &kj in &incoming_by_dst[starts[j]..starts[j + 1]] {
                    let kj3 = kj * 3;
                    let back = src[kj] == i
                        && image[kj3].checked_neg() == Some(im0)
                        && image[kj3 + 1].checked_neg() == Some(im1)
                        && image[kj3 + 2].checked_neg() == Some(im2);
                    if back {
                        continue;
                    }
                    let vk0 = vec[kj3];
                    let vk1 = vec[kj3 + 1];
                    let vk2 = vec[kj3 + 2];
                    let dot = vj0 * vk0 + vj1 * vk1 + vj2 * vk2;
                    let cx = vj1 * vk2 - vj2 * vk1;
                    let cy = vj2 * vk0 - vj0 * vk2;
                    let cz = vj0 * vk1 - vj1 * vk0;
                    let cross_norm = (cx * cx + cy * cy + cz * cz).sqrt();
                    lkj.push(kj as i64);
                    lji.push(ji as i64);
                    lang.push(cross_norm.atan2(dot));
                }
                (lkj, lji, lang)
            })
            .collect();
        let mut pos = 0usize;
        for (lkj, lji, lang) in chunks {
            let m = lkj.len();
            idx_kj[pos..pos + m].copy_from_slice(&lkj);
            idx_ji[pos..pos + m].copy_from_slice(&lji);
            angles[pos..pos + m].copy_from_slice(&lang);
            pos += m;
        }
    }

    Ok((idx_kj, idx_ji, angles))
}
