"""Price similarity of the 42 metro regions and its spectral decomposition.

    uv run python similarity-spectral/analyze.py      # from plots-erik/

Nodes: the 42 metros. A region's weekly price change is the log price change of
its conventional and organic series, averaged with fixed weights (each type's
mean sales over the training weeks, as in report figure D9); in practice it is
mostly the conventional price. Similarity = Pearson correlation of these
weekly changes over train + validation weeks (no test weeks).

Spectral decomposition:
- eigenvalues of the correlation matrix (= PCA), compared with the
  Marchenko-Pastur edge, the largest eigenvalue pure noise reaches for N and T;
- spectral clustering: normalised graph Laplacian of the positive
  similarities; the number of clusters k is the largest eigengap among
  k = 2..8; k-means on the row-normalised first k eigenvectors.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import load, out_dir, split_dates, wide  # noqa: E402

BLUE, ORANGE, GREEN, VERM, SKY, PINK, GREY = ("#0072B2", "#E69F00", "#009E73", "#D55E00",
                                              "#56B4E9", "#CC79A7", "#7f7f7f")
PALETTE = [BLUE, VERM, GREEN, ORANGE, PINK, SKY, "#8c564b", GREY]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})

HERE = Path(__file__).resolve().parent
OUT = out_dir(__file__)
df = load()
TRAIN_END, VAL_END = split_dates(df)
K_RANGE = range(2, 9)


def region_changes() -> pd.DataFrame:
    """Weekly log price change per region, types combined with fixed sales weights."""
    num, den = 0, 0
    for t in ["conventional", "organic"]:
        p = wide(df, t)
        v = wide(df, t, value="TotalVolume")
        w = v[v.index < TRAIN_END].mean()                     # fixed weight per (region, type)
        x = 100 * np.log(p).diff()
        num = num + x * w
        den = den + w
    x = (num / den)
    return x[(x.index < VAL_END)].iloc[1:]


def spectral(S: pd.DataFrame):
    A = S.clip(lower=0).to_numpy().copy()
    np.fill_diagonal(A, 0)
    d = A.sum(1)
    Dm = np.diag(1 / np.sqrt(d))
    L = np.eye(len(A)) - Dm @ A @ Dm
    lev, lvec = np.linalg.eigh(L)
    gaps = {k: lev[k] - lev[k - 1] for k in K_RANGE}
    k = max(gaps, key=gaps.get)
    emb = lvec[:, :k] / np.linalg.norm(lvec[:, :k], axis=1, keepdims=True)
    lab = KMeans(k, n_init=100, random_state=0).fit_predict(emb)
    return k, lab, lev


def main():
    X = region_changes()
    S = X.corr()
    N, T = S.shape[0], len(X)
    ev, vec = np.linalg.eigh(S.to_numpy())
    ev, vec = ev[::-1], vec[:, ::-1]
    vec = vec * np.sign(vec.sum(0))
    mp_edge = (1 + np.sqrt(N / T)) ** 2
    k, lab, lev = spectral(S)

    # order clusters by size, regions within a cluster by mean similarity to their own cluster
    names = np.array(S.index)
    lab_s = pd.Series(lab, index=names)
    sizes = lab_s.value_counts()
    rank = {g: i for i, g in enumerate(sizes.index)}
    lab_s = lab_s.map(rank)
    within = {n: S.loc[n, lab_s.index[lab_s == lab_s[n]]].drop(n).mean() if (lab_s == lab_s[n]).sum() > 1 else 0
              for n in names}
    order = sorted(names, key=lambda n: (lab_s[n], -within[n]))
    So = S.loc[order, order]

    rows = []
    print(f"N={N} regions, T={T} weeks; eigenvalue shares 1-5: " + " ".join(f"{e / N:.1%}" for e in ev[:5])
          + f"; above noise edge {mp_edge:.2f}: {(ev > mp_edge).sum()}; k by eigengap = {k}")
    for g in range(k):
        mem = [n for n in order if lab_s[n] == g]
        inside = S.loc[mem, mem].to_numpy()[np.triu_indices(len(mem), 1)].mean() if len(mem) > 1 else np.nan
        outside = S.loc[mem, [n for n in names if n not in mem]].to_numpy().mean()
        rows.append({"cluster": g + 1, "size": len(mem), "mean_within": inside, "mean_to_others": outside,
                     "members": ", ".join(mem)})
        print(f"  cluster {g + 1} ({len(mem)}): within {inside:+.2f}, to others {outside:+.2f}: {', '.join(mem)}")
    pd.DataFrame(rows).to_csv(HERE / "clusters.csv", index=False)
    pd.DataFrame({"region": names, "cluster": lab_s.to_numpy() + 1, "eigvec1": vec[:, 0], "eigvec2": vec[:, 1],
                  "eigvec3": vec[:, 2]}).to_csv(HERE / "embedding.csv", index=False)
    S.to_csv(HERE / "similarity_matrix.csv")
    pd.DataFrame({"rank": np.arange(1, N + 1), "eigenvalue": ev, "share": ev / N, "laplacian_eigenvalue": lev}
                 ).to_csv(HERE / "results.csv", index=False)

    # fig1: similarity matrix with cluster blocks
    fig, ax = plt.subplots(figsize=(12.5, 11))
    im = ax.imshow(So.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    start = 0
    for g in range(k):
        n_g = sum(lab_s[n] == g for n in order)
        ax.add_patch(Rectangle((start - 0.5, start - 0.5), n_g, n_g, fill=False, ec=PALETTE[g], lw=2.6))
        ax.text(start + n_g / 2 - 0.5, -1.2, f"{g + 1}", ha="center", va="bottom", color=PALETTE[g],
                fontweight="bold", fontsize=11)
        start += n_g
    ax.set_xticks(range(N), order, rotation=90, fontsize=7.5)
    ax.set_yticks(range(N), order, fontsize=7.5)
    for tl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tl.set_color(PALETTE[lab_s[tl.get_text()]])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="correlation of weekly log price changes")
    ax.set_title(f"Price similarity of the 42 metro regions, Jan 2015 - Nov 2017, with {k} spectral clusters\n"
                 "(boxes and label colours = cluster; regions ordered by cluster)", loc="left", fontweight="bold",
                 pad=22)
    fig.savefig(OUT / "fig1_region_price_similarity.png")
    plt.close(fig)

    # fig2: spectra
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4))
    ks = np.arange(1, 13)
    a.plot(ks, ev[:12], "o-", color=BLUE)
    a.axhline(mp_edge, color=GREY, ls="--", label="largest eigenvalue of pure noise")
    a.set_xticks(ks)
    a.set_xlabel("rank")
    a.set_ylabel("eigenvalue of the similarity matrix")
    a.set_title(f"First component = {ev[0] / N:.0%} of price variation; {(ev > mp_edge).sum()} above noise",
                loc="left", fontweight="bold", fontsize=10)
    a.legend(frameon=False)
    b.plot(np.arange(1, 13), lev[:12], "o-", color=VERM)
    b.axvspan(k + 0.5 - 1, k + 0.5, color=ORANGE, alpha=0.2, label=f"largest gap: k = {k} clusters")
    b.set_xticks(np.arange(1, 13))
    b.set_xlabel("rank")
    b.set_ylabel("eigenvalue of the graph Laplacian")
    b.set_title("Number of clusters from the largest eigengap (k = 2-8)", loc="left", fontweight="bold", fontsize=10)
    b.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_spectrum.png")
    plt.close(fig)

    # fig3: regions on eigenvectors 1-2, coloured by cluster
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for g in range(k):
        m = (lab_s.to_numpy() == g)
        ax.scatter(vec[m, 0], vec[m, 1], s=50, color=PALETTE[g], edgecolor="white", linewidth=0.5,
                   label=f"cluster {g + 1} ({m.sum()})", zorder=3)
    for i, n in enumerate(names):
        ax.annotate(n, (vec[i, 0], vec[i, 1]), fontsize=7.5, xytext=(3, 3), textcoords="offset points",
                    color=PALETTE[lab_s[n]])
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel(f"eigenvector 1 ({ev[0] / N:.0%} of variation): how strongly a region follows the common movement")
    ax.set_ylabel(f"eigenvector 2 ({ev[1] / N:.0%})")
    ax.set_title("Regions placed by the first two eigenvectors of the price similarity matrix (= PCA)",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    fig.savefig(OUT / "fig3_eigenvector_map.png")
    plt.close(fig)
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
