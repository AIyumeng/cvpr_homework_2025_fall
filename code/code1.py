import math
import numpy as np
import matplotlib.pyplot as plt

def apply_transform(points, s, R, t):
    """
    Apply similarity transform to Nx2 points: x' = s * R * x + t
    points: (N,2)
    R: (2,2) rotation matrix
    t: (2,) translation
    """
    return (s * (points.dot(R.T))) + t.reshape(1, 2)

def estimate_similarity_from_2_points(p1, p2, q1, q2, eps=1e-8):
    """
    Estimate s, R, t mapping p -> q given two corresponding points each.
    p1,p2,q1,q2 are (2,) arrays.
    Returns s, R, t
    """
    v_p = p2 - p1
    v_q = q2 - q1
    norm_p = np.linalg.norm(v_p)
    norm_q = np.linalg.norm(v_q)
    if norm_p < eps or norm_q < eps:
        return None
    s = norm_q / norm_p
    # angle between vectors
    ang_p = math.atan2(v_p[1], v_p[0])
    ang_q = math.atan2(v_q[1], v_q[0])
    theta = ang_q - ang_p
    c = math.cos(theta)
    s_sin = math.sin(theta)
    R = np.array([[c, -s_sin], [s_sin, c]])
    t = q1 - s * R.dot(p1)
    return s, R, t

def umeyama(src, dst, with_scaling=True):
    """
    Estimate similarity transform (s,R,t) that maps src -> dst in least-squares sense.
    src, dst: (N,2) corresponding points (N>=1). If N==1 returns trivial transform.
    Implementation follows Umeyama (1991).
    Returns s, R, t
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    assert src.shape == dst.shape and src.shape[1] == 2
    n = src.shape[0]
    if n == 0:
        raise ValueError("Need at least one point")
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    cov = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    if with_scaling:
        var_src = (src_c ** 2).sum() / n
        scale = np.trace(np.diag(D) @ S) / var_src
    else:
        scale = 1.0
    t = mu_dst - scale * R.dot(mu_src)
    return scale, R, t

def nearest_neighbors(src_pts, dst_pts, use_kdtree=True):
    """
    For each point in src_pts find nearest neighbor in dst_pts.
    Returns distances (N,) and indices (N,)
    Tries to use scipy.spatial.cKDTree, falls back to brute force.
    """
    src = np.asarray(src_pts)
    dst = np.asarray(dst_pts)
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(dst)
        dists, idxs = tree.query(src)
        return dists, idxs
    except Exception:
        # brute force
        dists = np.linalg.norm(src[:, None, :] - dst[None, :, :], axis=2)
        idxs = dists.argmin(axis=1)
        mind = dists[np.arange(dists.shape[0]), idxs]
        return mind, idxs

def unique_correspondences_from_nn(idxs, dists):
    """
    Given nearest-neighbor indices `idxs` and distances `dists` for each source point,
    produce a boolean mask selecting a subset of source points such that each target
    index is used at most once. Greedy: sort by distance ascending and assign.
    Returns mask (len(idxs),) and matched_target_indices (len(idxs),) with -1 for unused.
    """
    idxs = np.asarray(idxs, dtype=int)
    dists = np.asarray(dists, dtype=float)
    N = idxs.shape[0]
    order = np.argsort(dists)
    used = set()
    mask = np.zeros(N, dtype=bool)
    matched = -np.ones(N, dtype=int)
    for i in order:
        j = int(idxs[i])
        if j in used:
            continue
        used.add(j)
        mask[i] = True
        matched[i] = j
    return mask, matched

def ransac_registration(src_pts, dst_pts, threshold=0.05, iterations=500, random_state=None):
    """
    Robustly estimate similarity transform mapping src_pts -> dst_pts using RANSAC.
    Strategy:
      - Randomly sample 2 source indices and 2 target indices to form a putative correspondence
      - Estimate transform from the two pairs
      - Apply and count inliers (nearest neighbor distance < threshold)
      - Refit using Umeyama on inlier pairs

    Returns: best_transform (s,R,t), inlier_mask (len(src_pts),), best_rmse
    """
    rng = np.random.default_rng(random_state)
    src = np.asarray(src_pts)
    dst = np.asarray(dst_pts)
    N = src.shape[0]
    M = dst.shape[0]
    best_inliers = None
    best_count = 0
    best_model = None
    best_rmse = np.inf
    if N < 2 or M < 1:
        raise ValueError("Not enough points for registration")
    # try a coarse initial alignment using centroid + mean-radius scale estimate
    eps = 1e-8
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    mean_r_src = np.mean(np.linalg.norm(src - mu_src, axis=1))
    mean_r_dst = np.mean(np.linalg.norm(dst - mu_dst, axis=1))
    if mean_r_src > eps:
        scale0 = mean_r_dst / (mean_r_src + eps)
        t0 = mu_dst - scale0 * mu_src
        src0 = apply_transform(src, scale0, np.eye(2), t0)
        d0, idx0 = nearest_neighbors(src0, dst)
        # enforce one-to-one matching to reduce many-to-one collapse
        mask_assign, matched = unique_correspondences_from_nn(idx0, d0)
        mask0 = mask_assign & (d0 <= (threshold * 2.5))
        count0 = int(mask0.sum())
        if count0 > best_count:
            # refine using Umeyama on these tentative matches
            paired_src = src[mask0]
            paired_dst = dst[matched[mask0]]
            try:
                s_ref, R_ref, t_ref = umeyama(paired_src, paired_dst)
                best_model = (s_ref, R_ref, t_ref)
                best_inliers = mask0
                best_count = count0
                best_rmse = d0[mask0].mean() if count0 > 0 else np.inf
            except Exception:
                pass

    for it in range(iterations):
        # pick 2 distinct indices in src and use their nearest neighbors in dst as putative matches
        i1, i2 = rng.choice(N, size=2, replace=False)
        # find nearest neighbors for these two source points in the destination set
        dists_pair, idxs_pair = nearest_neighbors(src[[i1, i2]], dst)
        j1, j2 = int(idxs_pair[0]), int(idxs_pair[1])
        est = estimate_similarity_from_2_points(src[i1], src[i2], dst[j1], dst[j2])
        if est is None:
            continue
        s_est, R_est, t_est = est
        src_trans = apply_transform(src, s_est, R_est, t_est)
        dists, idxs = nearest_neighbors(src_trans, dst)
        inlier_mask = dists <= threshold
        count = int(inlier_mask.sum())
        if count > best_count or (count == best_count and dists.mean() < best_rmse):
            best_count = count
            best_inliers = inlier_mask
            best_model = (s_est, R_est, t_est)
            best_rmse = dists.mean()
    if best_inliers is None or best_count == 0:
        # fallback: compute Umeyama on centroids pairs (if sizes equal)
        # try matching by nearest neighbor of centroids
        dists0, idx0 = nearest_neighbors(src, dst)
        matched_dst = dst[idx0]
        s, R, t = umeyama(src, matched_dst)
        transformed = apply_transform(src, s, R, t)
        dists, idxs = nearest_neighbors(transformed, dst)
        mask = dists <= threshold
        rmse = np.sqrt((dists[mask]**2).mean()) if mask.any() else np.inf
        return (s, R, t), mask, rmse
    # refine using Umeyama on inlier correspondences
    transformed = apply_transform(src, best_model[0], best_model[1], best_model[2])
    dists, idxs = nearest_neighbors(transformed, dst)
    inlier_idxs = np.where(best_inliers)[0]
    if inlier_idxs.size == 0:
        return best_model, best_inliers, np.inf
    paired_src = src[inlier_idxs]
    paired_dst = dst[idxs[inlier_idxs]]
    s_ref, R_ref, t_ref = umeyama(paired_src, paired_dst)

    # perform an ICP-style refinement to stabilize scale and pose
    def icp_refine(src_pts, dst_pts, init_model, threshold, max_iter=20, tol=1e-6):
        s_cur, R_cur, t_cur = init_model
        prev_err = np.inf
        for _ in range(max_iter):
            trans = apply_transform(src_pts, s_cur, R_cur, t_cur)
            dists, idxs = nearest_neighbors(trans, dst_pts)
            # enforce unique correspondences before refinement
            mask_assign, matched = unique_correspondences_from_nn(idxs, dists)
            mask = mask_assign & (dists <= threshold)
            if mask.sum() < 2:
                break
            paired_src = src_pts[mask]
            paired_dst = dst_pts[matched[mask]]
            try:
                s_new, R_new, t_new = umeyama(paired_src, paired_dst)
            except Exception:
                break
            # compute change
            trans_new = apply_transform(src_pts, s_new, R_new, t_new)
            d_new, _ = nearest_neighbors(trans_new, dst_pts)
            err = np.sqrt((d_new[mask]**2).mean()) if mask.any() else np.inf
            if abs(prev_err - err) < tol:
                s_cur, R_cur, t_cur = s_new, R_new, t_new
                prev_err = err
                break
            s_cur, R_cur, t_cur = s_new, R_new, t_new
            prev_err = err
        # final mask and rmse
        final_trans = apply_transform(src_pts, s_cur, R_cur, t_cur)
        final_dists, final_idxs = nearest_neighbors(final_trans, dst_pts)
        final_mask = final_dists <= threshold
        rmse = np.sqrt((final_dists[final_mask]**2).mean()) if final_mask.any() else np.inf
        return (s_cur, R_cur, t_cur), final_mask, rmse
    def icp_trimmed(src_pts, dst_pts, init_model, trim_fraction=0.6, max_iter=30, tol=1e-6):
        """ICP-style refinement using trimmed correspondences (keep best fraction).
        This is more robust when absolute distance threshold is hard to tune.
        """
        s_cur, R_cur, t_cur = init_model
        prev_err = np.inf
        N = src_pts.shape[0]
        k = max(2, int(np.round(trim_fraction * N)))
        for _ in range(max_iter):
            trans = apply_transform(src_pts, s_cur, R_cur, t_cur)
            dists, idxs = nearest_neighbors(trans, dst_pts)
            # select k best matches
            order = np.argsort(dists)
            sel = order[:k]
            # enforce unique correspondences among the selected
            idxs_sel = idxs[sel]
            dists_sel = dists[sel]
            mask_assign, matched = unique_correspondences_from_nn(idxs_sel, dists_sel)
            sel_indices = sel[mask_assign]
            if sel_indices.size < 2:
                break
            paired_src = src_pts[sel_indices]
            paired_dst = dst_pts[matched[mask_assign]]
            try:
                s_new, R_new, t_new = umeyama(paired_src, paired_dst)
            except Exception:
                break
            trans_new = apply_transform(src_pts, s_new, R_new, t_new)
            d_new, _ = nearest_neighbors(trans_new, dst_pts)
            err = np.sqrt((d_new[sel_indices]**2).mean()) if sel_indices.size > 0 else np.inf
            if abs(prev_err - err) < tol:
                s_cur, R_cur, t_cur = s_new, R_new, t_new
                prev_err = err
                break
            s_cur, R_cur, t_cur = s_new, R_new, t_new
            prev_err = err
        final_trans = apply_transform(src_pts, s_cur, R_cur, t_cur)
        final_dists, final_idxs = nearest_neighbors(final_trans, dst_pts)
        final_mask = final_dists <= np.percentile(final_dists, trim_fraction * 100)
        rmse = np.sqrt((final_dists[final_mask]**2).mean()) if final_mask.any() else np.inf
        return (s_cur, R_cur, t_cur), final_mask, rmse

    (s_fin, R_fin, t_fin), final_mask, rmse = icp_trimmed(src, dst, (s_ref, R_ref, t_ref), trim_fraction=0.6)
    return (s_fin, R_fin, t_fin), final_mask, rmse

def compute_rmse(src_transformed, dst_matched):
    d = src_transformed - dst_matched
    return np.sqrt((d**2).sum(axis=1).mean())

def robust_registration_icp_restarts(src_pts, dst_pts, trim_fraction=0.6, restarts=30, max_iter=40, random_state=None):
    """
    Robust registration using multiple restarts of trimmed-ICP with random initial rotations.
    Returns best (s,R,t), mask, rmse.
    """
    rng = np.random.default_rng(random_state)
    src = np.asarray(src_pts, dtype=float)
    dst = np.asarray(dst_pts, dtype=float)
    N = src.shape[0]
    if N < 2:
        raise ValueError("Need at least two source points for robust registration")

    # coarse scale and centroids
    eps = 1e-8
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    mean_r_src = np.mean(np.linalg.norm(src - mu_src, axis=1))
    mean_r_dst = np.mean(np.linalg.norm(dst - mu_dst, axis=1))
    s0 = mean_r_dst / (mean_r_src + eps)

    best_rmse = np.inf
    best_model = None
    best_mask = None

    k = max(2, int(round(trim_fraction * N)))

    for r in range(restarts):
        theta0 = rng.uniform(-math.pi, math.pi)
        c = math.cos(theta0)
        s_sin = math.sin(theta0)
        R0 = np.array([[c, -s_sin], [s_sin, c]])
        t0 = mu_dst - s0 * R0.dot(mu_src)
        s_cur, R_cur, t_cur = s0, R0, t0

        prev_err = np.inf
        for it in range(max_iter):
            trans = apply_transform(src, s_cur, R_cur, t_cur)
            dists, idxs = nearest_neighbors(trans, dst)
            order = np.argsort(dists)
            sel = order[:k]
            idxs_sel = idxs[sel]
            dists_sel = dists[sel]
            mask_assign, matched = unique_correspondences_from_nn(idxs_sel, dists_sel)
            sel_indices = sel[mask_assign]
            if sel_indices.size < 2:
                break
            paired_src = src[sel_indices]
            paired_dst = dst[matched[mask_assign]]
            try:
                s_new, R_new, t_new = umeyama(paired_src, paired_dst)
            except Exception:
                break
            trans_new = apply_transform(src, s_new, R_new, t_new)
            d_new, _ = nearest_neighbors(trans_new, dst)
            err = np.sqrt((d_new[sel_indices]**2).mean()) if sel_indices.size > 0 else np.inf
            if abs(prev_err - err) < 1e-8:
                s_cur, R_cur, t_cur = s_new, R_new, t_new
                prev_err = err
                break
            s_cur, R_cur, t_cur = s_new, R_new, t_new
            prev_err = err

        # evaluate final
        final_trans = apply_transform(src, s_cur, R_cur, t_cur)
        final_dists, final_idxs = nearest_neighbors(final_trans, dst)
        # choose trimmed mask
        thr = np.percentile(final_dists, trim_fraction * 100)
        final_mask = final_dists <= thr
        rmse = np.sqrt((final_dists[final_mask]**2).mean()) if final_mask.any() else np.inf
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = (s_cur, R_cur, t_cur)
            best_mask = final_mask

    if best_model is None:
        # fallback to Umeyama on nearest neighbors
        d0, idx0 = nearest_neighbors(src, dst)
        paired_dst = dst[idx0]
        s, R, t = umeyama(src, paired_dst)
        transformed = apply_transform(src, s, R, t)
        dists, idxs = nearest_neighbors(transformed, dst)
        mask = dists <= np.percentile(dists, trim_fraction * 100)
        rmse = np.sqrt((dists[mask]**2).mean()) if mask.any() else np.inf
        return (s, R, t), mask, rmse

    return best_model, best_mask, best_rmse

def generate_ellipse(n=60, a=1.0, b=0.5, angle=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = a * np.cos(t)
    y = b * np.sin(t)
    pts = np.stack([x, y], axis=1)
    if angle != 0.0:
        c = np.cos(angle)
        s = np.sin(angle)
        R = np.array([[c, -s], [s, c]])
        pts = pts.dot(R.T)
    return pts

def make_transform(s, theta, tx, ty):
    c = np.cos(theta)
    s_sin = np.sin(theta)
    R = np.array([[c, -s_sin], [s_sin, c]])
    t = np.array([tx, ty])
    return s, R, t

def add_noise_and_outliers(pts, noise_sigma=0.01, n_outliers=8, spread=3.0):
    pts_noisy = pts + np.random.normal(scale=noise_sigma, size=pts.shape)
    # add some outliers far away
    outliers = np.random.uniform(low=-spread, high=spread, size=(n_outliers, 2))
    pts_aug = np.vstack([pts_noisy, outliers])
    return pts_aug

def generate_parabola(n=60, a=0.2, x0=0.0, x_range=(-2, 2)):
    xs = np.linspace(x_range[0], x_range[1], n)
    ys = a * (xs - x0) ** 2
    pts = np.stack([xs, ys], axis=1)
    return pts

def generate_spiral(n=120, turns=2.5, a=0.1):
    t = np.linspace(0, 2 * math.pi * turns, n)
    r = a * t
    x = r * np.cos(t)
    y = r * np.sin(t)
    pts = np.stack([x, y], axis=1)
    return pts

def run_trimmed_icp_trace(src, dst, trim_fraction=0.6, max_iter=60):
    """
    Run a single trimmed-ICP (no restarts) and record trimmed RMSE per iteration.
    Returns (s,R,t), inlier_mask, rmse, losses(list)
    """
    src = np.asarray(src)
    dst = np.asarray(dst)
    N = src.shape[0]
    eps = 1e-8
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    mean_r_src = np.mean(np.linalg.norm(src - mu_src, axis=1))
    mean_r_dst = np.mean(np.linalg.norm(dst - mu_dst, axis=1))
    s_cur = mean_r_dst / (mean_r_src + eps)
    theta0 = 0.0
    R_cur = np.array([[1.0, 0.0], [0.0, 1.0]])
    t_cur = mu_dst - s_cur * R_cur.dot(mu_src)

    k = max(2, int(round(trim_fraction * N)))
    losses = []
    for it in range(max_iter):
        trans = apply_transform(src, s_cur, R_cur, t_cur)
        dists, idxs = nearest_neighbors(trans, dst)
        order = np.argsort(dists)
        sel = order[:k]
        idxs_sel = idxs[sel]
        dists_sel = dists[sel]
        mask_assign, matched = unique_correspondences_from_nn(idxs_sel, dists_sel)
        sel_indices = sel[mask_assign]
        if sel_indices.size < 2:
            break
        paired_src = src[sel_indices]
        paired_dst = dst[matched[mask_assign]]
        s_new, R_new, t_new = umeyama(paired_src, paired_dst)
        trans_new = apply_transform(src, s_new, R_new, t_new)
        d_new, _ = nearest_neighbors(trans_new, dst)
        # trimmed RMSE over selected indices
        loss = np.sqrt((d_new[sel_indices] ** 2).mean()) if sel_indices.size > 0 else np.inf
        losses.append(loss)
        # update
        s_cur, R_cur, t_cur = s_new, R_new, t_new
    # final mask via percentile
    final_trans = apply_transform(src, s_cur, R_cur, t_cur)
    final_dists, _ = nearest_neighbors(final_trans, dst)
    thr = np.percentile(final_dists, trim_fraction * 100)
    final_mask = final_dists <= thr
    rmse = np.sqrt((final_dists[final_mask] ** 2).mean()) if final_mask.any() else np.inf
    return (s_cur, R_cur, t_cur), final_mask, rmse, losses

def main():
    np.random.seed(1)
    src = generate_ellipse(n=50, a=1.0, b=0.6, angle=0.2)
    # ground truth transform
    s_true, R_true, t_true = make_transform(1.4, 1.0, 0.8, -0.3)
    dst = apply_transform(src, s_true, R_true, t_true)
    # debug: check Umeyama on perfect correspondences
    s_check, R_check, t_check = umeyama(src, dst)
    print(f"Umeyama on perfect data -> scale: {s_check:.4f}, angle: {np.arctan2(R_check[1,0],R_check[0,0]):.4f}, t: {t_check}")
    # Case A: perfect data
    (s_clean, R_clean, t_clean), mask_clean, rmse_clean = ransac_registration(src, dst, threshold=0.06, iterations=200, random_state=0)
    print(f"RANSAC on perfect data -> scale: {s_clean:.4f}, angle: {np.arctan2(R_clean[1,0],R_clean[0,0]):.4f}, t: {t_clean}, inliers: {mask_clean.sum()}/{len(src)} rmse:{rmse_clean:.4f}")

    # add noise and outliers to both sets (simulate measurement)
    src_noisy = add_noise_and_outliers(src, noise_sigma=0.02, n_outliers=6, spread=2.5)
    dst_noisy = add_noise_and_outliers(dst, noise_sigma=0.02, n_outliers=6, spread=2.5)

    # Case B: noisy + outliers - try robust multi-restart ICP-trimmed
    (s_est, R_est, t_est), inlier_mask, rmse = robust_registration_icp_restarts(
        src_noisy, dst_noisy, trim_fraction=0.6, restarts=30, max_iter=60, random_state=2
    )

    print(f"True scale: {s_true:.4f}, est scale: {s_est:.4f}")
    # extract angle from R
    def angle_from_R(R):
        return np.arctan2(R[1, 0], R[0, 0])

    print(f"True angle: {1.0:.4f} rad, est angle: {angle_from_R(R_est):.4f} rad")
    print(f"True t: {t_true}, est t: {t_est}")
    print(f"Inliers: {inlier_mask.sum()}/{len(src_noisy)}, RMSE (inliers): {rmse:.4f}")

    # visualize
    # visualize single case (kept for backward compatibility)
    src_trans = apply_transform(src_noisy, s_est, R_est, t_est)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title('Before registration (src blue, dst red)')
    plt.scatter(src_noisy[:, 0], src_noisy[:, 1], c='b', label='src')
    plt.scatter(dst_noisy[:, 0], dst_noisy[:, 1], c='r', label='dst', alpha=0.6)
    plt.axis('equal')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.title('After registration (transformed src blue, dst red)')
    plt.scatter(src_trans[:, 0], src_trans[:, 1], c='b', label='src_trans')
    plt.scatter(dst_noisy[:, 0], dst_noisy[:, 1], c='r', label='dst', alpha=0.6)
    # highlight inliers
    inlier_pts = src_trans[inlier_mask]
    plt.scatter(inlier_pts[:, 0], inlier_pts[:, 1], facecolors='none', edgecolors='cyan', s=80, label='inliers')
    plt.axis('equal')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # --- New: generate three shape examples and save three images (ellipse, parabola, spiral)
    examples = [
        ('ellipse', lambda: generate_ellipse(n=80, a=1.0, b=0.6, angle=0.2)),
        ('parabola', lambda: generate_parabola(n=120, a=0.5, x0=0.0, x_range=(-2, 2))),
        ('spiral', lambda: generate_spiral(n=200, turns=3.0, a=0.08)),
    ]

    out_dir = 'assignment1'
    for name, gen in examples:
        src_shape = gen()
        # apply same ground-truth transform to each
        dst_shape = apply_transform(src_shape, s_true, R_true, t_true)
        # add noise/outliers
        src_aug = add_noise_and_outliers(src_shape, noise_sigma=0.02, n_outliers=6, spread=2.5)
        dst_aug = add_noise_and_outliers(dst_shape, noise_sigma=0.02, n_outliers=6, spread=2.5)

        # get robust final transform
        (s_final, R_final, t_final), mask_final, rmse_final = robust_registration_icp_restarts(
            src_aug, dst_aug, trim_fraction=0.6, restarts=30, max_iter=60, random_state=2
        )

        # also collect loss trace from single trimmed-ICP run initialized at coarse scale
        (s_t, R_t, t_t), mask_t, rmse_t, losses = run_trimmed_icp_trace(src_aug, dst_aug, trim_fraction=0.6, max_iter=60)

        src_trans_final = apply_transform(src_aug, s_final, R_final, t_final)

        # plot three subplots: before, after, loss
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        axs[0].set_title(f'{name} - before')
        axs[0].scatter(src_aug[:, 0], src_aug[:, 1], c='b', label='src')
        axs[0].scatter(dst_aug[:, 0], dst_aug[:, 1], c='r', label='dst', alpha=0.6)
        axs[0].axis('equal')
        axs[0].legend()

        axs[1].set_title(f'{name} - after')
        axs[1].scatter(src_trans_final[:, 0], src_trans_final[:, 1], c='b', label='src_trans')
        axs[1].scatter(dst_aug[:, 0], dst_aug[:, 1], c='r', label='dst', alpha=0.6)
        # highlight inliers
        inlier_pts = src_trans_final[mask_final]
        axs[1].scatter(inlier_pts[:, 0], inlier_pts[:, 1], facecolors='none', edgecolors='cyan', s=60, label='inliers')
        axs[1].axis('equal')
        axs[1].legend()

        axs[2].set_title(f'{name} - loss')
        axs[2].plot(np.arange(len(losses)), losses, '-o')
        axs[2].set_xlabel('iteration')
        axs[2].set_ylabel('trimmed RMSE')

        plt.tight_layout()
        save_path = f'{out_dir}/{name}.png'
        fig.savefig(save_path)
        print(f'Saved {save_path} (rmse_final={rmse_final:.4f})')
        plt.show()

if __name__ == '__main__':
    main()

