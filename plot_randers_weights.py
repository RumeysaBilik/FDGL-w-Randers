#!/usr/bin/env python3
"""
plot_randers_weights.py -- the report's edge-weight figure (psi and the smooth
approximation Phi against the distance), with the Euclidean norm replaced by
the Randers distance

    rho_ij = ||y_i - y_j|| + b_i . (y_j - y_i)

and min-dist handled on rho (not on the norm):

    d_Y^R   = max(0, rho_ij - min_dist)
    psi_ij  = exp(-d_Y^R / spread)               (spread = 1 in the report)
    Phi_ij  = 1 / (1 + a * rho_ij^(2 b*))        (a, b* fitted once per min_dist)

Panels
    (a) psi: Euclidean curve (b = 0), the Randers curves for a drift of the size
        found in the data and three directions (along b, perpendicular, against
        b), and the real k-NN pairs of the data set as points (x = ||y_i - y_j||,
        y = psi of the pair), coloured by cos(angle between b_i and y_j - y_i).
    (b) the same for Phi.
    (c) histogram of rho_ij / ||y_i - y_j|| = 1 + b_i . u_ij over the real pairs:
        how much the Randers distance differs from the Euclidean one.

Drift and embedding come from the first state of lowdimB (same as
fdgl_pipeline_lowdim_B at epoch 0): omega from D_asym, global Randers matrix,
Y_init = classical_mds(sym(D_real_asym)), B = compute_drift(N, mask, k, Y_init).
Pairs are the directed k-NN pairs i -> j of that matrix. With --npz, Y and B are
taken from a saved run instead (pairs are then the k nearest neighbours in Y).

Usage
-----
    python plot_randers_weights.py --dataset mammoth --n 2000 --k 20
    python plot_randers_weights.py --dataset mnist --n 2000 --k 100 --min-dist 0.1
    python plot_randers_weights.py --npz MNIST/mnist_pca_lowdimB.npz --k 50
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "MNIST"))

from randers_fdgl import (find_ab_params, classical_mds, _compute_N, compute_drift,
                          knn_mask_from_distance_matrix)
from randers_bridge import compute_dist_matrix, compute_highdim_drift


def psi_R(rho, min_dist, spread=1.0):
    """exp(-max(0, rho - min_dist)/spread)."""
    return np.where(rho <= min_dist, 1.0, np.exp(-(rho - min_dist) / spread))


def phi_R(rho, a, b):
    return 1.0 / (1.0 + a * np.power(np.maximum(rho, 0.0), 2.0 * b))


def load_data(dataset, n, seed):
    if dataset == "mammoth":
        from run_mammoth_generated import make_mammoth_randers
        X, _, _ = make_mammoth_randers(n, seed=42, alpha=0.5)
        return X
    from sklearn.decomposition import PCA
    from mnist_loader import load_MNIST
    X, _ = load_MNIST(n, datasetPath=os.path.join(HERE, "Dataset_files") + os.sep)
    return PCA(n_components=50, random_state=seed).fit_transform(X)


def epoch0_state(X, k, clip_delta, seed, isumap_perturb=True):
    """Y_init, B at epoch 0 and the directed kNN mask, as in fdgl_pipeline_lowdim_B."""
    D_asym, _ = compute_dist_matrix(X, n_neighbors=k, randers_field=None,
                                    isumap_perturb=isumap_perturb,
                                    directed=True, adjacency="knn")
    omega = compute_highdim_drift(X, D_asym, k, clip_delta=clip_delta)
    D_real, _ = compute_dist_matrix(X, n_neighbors=k, randers_field=omega,
                                    adjacency="knn")
    Y = classical_mds(0.5 * (D_real + D_real.T), d=2, seed=seed)
    mask = knn_mask_from_distance_matrix(D_real, k)
    N = _compute_N(D_real, knn_mask=mask)
    B = compute_drift(N, mask, k, Y, clip_delta)
    return Y, B, mask


def pairs_from_npz(path, k):
    z = np.load(path)
    Y, B = z["Y"], z["B"]
    d2 = ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    idx = np.argsort(d2, axis=1)[:, :k]
    mask = np.zeros(d2.shape, dtype=bool)
    mask[np.repeat(np.arange(len(Y)), k), idx.ravel()] = True
    return Y, B, mask


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["mammoth", "mnist"], default="mammoth")
    p.add_argument("--npz", default=None,
                   help="use Y and B from a saved run instead of computing epoch 0")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--min-dist", type=float, default=0.1)
    p.add_argument("--spread", type=float, default=1.0)
    p.add_argument("--clip-delta", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-points", type=int, default=20000,
                   help="number of kNN pairs drawn in panels (a) and (b)")
    p.add_argument("--no-isumap-perturb", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.npz:
        Y, B, mask = pairs_from_npz(args.npz, args.k)
        name = os.path.basename(args.npz)
    else:
        X = load_data(args.dataset, args.n, args.seed)
        Y, B, mask = epoch0_state(X, args.k, args.clip_delta, args.seed,
                                  isumap_perturb=not args.no_isumap_perturb)
        name = f"{args.dataset}, n={len(Y)}, k={args.k}"

    rows, cols = np.nonzero(mask)
    diff = Y[cols] - Y[rows]
    r = np.maximum(np.linalg.norm(diff, axis=1), 1e-12)
    u = diff / r[:, None]
    bn = np.linalg.norm(B, axis=1)
    bdot = (B[rows] * diff).sum(axis=1)
    rho = r + bdot
    cos = (B[rows] * u).sum(axis=1) / np.maximum(bn[rows], 1e-12)

    a, b = find_ab_params(spread=args.spread, min_dist=args.min_dist)
    b_med = float(np.median(bn))
    b_p90 = float(np.quantile(bn, 0.9))
    r_hi = float(np.quantile(r, 0.99)) * 1.3

    rng = np.random.default_rng(args.seed)
    sel = np.arange(len(r))
    if len(sel) > args.max_points:
        sel = rng.choice(sel, args.max_points, replace=False)

    rg = np.linspace(0, r_hi, 400)
    dirs = [(1.0, "#2a78d6", "along b"), (0.0, "#898781", "perpendicular (= Euclidean)"),
            (-1.0, "#eb6834", "against b")]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
    for ax, which in zip(axes[:2], ("psi", "phi")):
        fn = (lambda x: psi_R(x, args.min_dist, args.spread)) if which == "psi" \
            else (lambda x: phi_R(x, a, b))
        sc = ax.scatter(r[sel], fn(rho[sel]), c=cos[sel], cmap="coolwarm_r",
                        vmin=-1, vmax=1, s=3, alpha=0.35, linewidths=0, rasterized=True)
        for c, col, lab in dirs:
            ax.plot(rg, fn(rg * (1 + b_med * c)), color=col, lw=2,
                    label=f"{lab}, ||b|| = {b_med:.2f}")
        ax.set_xlim(0, r_hi); ax.set_ylim(0, 1.05)
        ax.set_xlabel("||y_i - y_j||")
        ax.set_ylabel("edge weight")
        ax.set_title(("psi (min-dist on rho)" if which == "psi"
                      else f"Phi = 1/(1 + a rho^(2b*)), a={a:.3f}, b*={b:.3f}"), fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper right")
    cb = fig.colorbar(sc, ax=axes[:2], fraction=0.03, pad=0.02, location="right")
    cb.set_label("cos(angle between b_i and y_j - y_i)")

    factor = rho / r
    axes[2].hist(factor, bins=80, color="#2a78d6", alpha=0.85)
    axes[2].axvline(1.0, color="k", lw=1)
    axes[2].set_xlabel("rho_ij / ||y_i - y_j|| = 1 + b_i . u_ij")
    axes[2].set_ylabel("number of kNN pairs")
    axes[2].set_title("how far Randers is from Euclidean on the real pairs", fontsize=10)

    fig.suptitle(f"Randers edge weights -- {name} | min-dist={args.min_dist} | "
                 f"||b_i||: median {b_med:.2f}, p90 {b_p90:.2f}, max {bn.max():.2f}",
                 fontsize=11)
    out = args.out or (f"randers_weights_{os.path.splitext(os.path.basename(args.npz))[0]}.png"
                       if args.npz else f"randers_weights_{args.dataset}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")

    print(f"pairs: {len(r)}   ||b||: median {b_med:.3f}  p90 {b_p90:.3f}  max {bn.max():.3f}")
    print(f"rho/r over pairs: mean {factor.mean():.3f}  min {factor.min():.3f}  "
          f"max {factor.max():.3f}   pairs with rho<r: {(factor < 1).mean():.1%}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
