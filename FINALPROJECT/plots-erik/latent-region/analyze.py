"""Latent representation of the region for 4-week-ahead price forecasting.

Compares region encodings (none, one-hot, PCA/SVD of changes / levels /
seasonal profile, hand-made stats, hierarchical clusters, target encoding)
in a global per-series sliding-window model (Ridge, RandomForest) that mirrors
forecasting_algorithms_features.ipynb. Every encoding is fit on training
weeks only (inside CV folds: on that fold's training weeks only).

    uv run python latent-region/analyze.py
    uv run python latent-region/analyze.py --set type=organic --set model=ridge
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C

HERE = Path(__file__).resolve().parent
FIG = C.out_dir(__file__)

ENCODINGS = (["none", "onehot"]
             + [f"{f}_{k}" for f in ("pca_changes", "pca_levels", "seasonal") for k in (1, 2, 3, 5)]
             + ["stats", "cluster_3", "cluster_6", "target_enc"])
GRID = {
    "type": ["conventional", "organic"],
    "model": ["ridge", "rf"],
    "lookback": [8, 24],
    "market_set": ["metros", "all"],
    "encoding": ENCODINGS,
}
HORIZON = 4
CV_CUTS = [75, 90, 105, 120]   # week indices (0 = 2015-01-04); train_end is index 135
CV_WIDTH = 15                  # weeks of target dates validated per fold
RIDGE_ALPHA = 10.0
RF = dict(n_estimators=100, max_depth=10, min_samples_leaf=5, random_state=0, n_jobs=-1)

# Okabe-Ito
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]

DF = C.load()
CAL = C.calendar(DF)
TR_END_D, VA_END_D = C.split_dates(DF)
TR_END, VA_END = CAL.get_loc(TR_END_D), CAL.get_loc(VA_END_D)

_cache: dict = {}


def pw(typ, ms, value="AveragePrice"):
    key = ("w", typ, ms, value)
    if key not in _cache:
        _cache[key] = C.wide(DF, typ, value, ms)
    return _cache[key]


# ---------------------------------------------------------------- encodings
def pca_coords(Z: np.ndarray, kmax=5):
    """Z: observations x markets. Returns markets x kmax correlation-style
    loadings (loading * sqrt(eigenvalue)) and explained-variance ratios."""
    n = Z.shape[0]
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    kmax = min(kmax, len(S))
    load = Vt[:kmax].T * S[:kmax] / np.sqrt(max(n - 1, 1))
    for j in range(kmax):                     # deterministic sign
        if load[:, j].sum() < 0:
            load[:, j] *= -1
    evr = S ** 2 / (S ** 2).sum()
    return load, evr[:kmax]


def zscore0(M: pd.DataFrame) -> np.ndarray:
    sd = M.std().replace(0, 1).fillna(1)
    return ((M - M.mean()) / sd).fillna(0).to_numpy()


def latent_tables(typ, ms, c):
    """All market-level descriptors fit on weeks [0, c) only."""
    key = ("lt", typ, ms, c)
    if key in _cache:
        return _cache[key]
    P = pw(typ, ms).iloc[:c]
    mk = list(P.columns)
    chg = C.changes(P, "log")
    out, evr = {}, {}
    for name, Z in [("pca_changes", zscore0(chg)), ("pca_levels", zscore0(P))]:
        load, e = pca_coords(Z)
        out[name] = pd.DataFrame(load, index=mk, columns=[f"pc{i+1}" for i in range(load.shape[1])])
        evr[name] = e
    logP = np.log(P)
    prof = logP.groupby(P.index.month).mean()
    prof = (prof - prof.mean()).fillna(0)
    load, e = pca_coords(prof.to_numpy())
    out["seasonal"] = pd.DataFrame(load, index=mk, columns=[f"pc{i+1}" for i in range(load.shape[1])])
    evr["seasonal"] = e
    # stats
    vol_t = np.log(pw(typ, ms, "TotalVolume").iloc[:c].clip(lower=1))
    vo = pw("organic", ms, "TotalVolume").iloc[:c].sum()
    vc = pw("conventional", ms, "TotalVolume").iloc[:c].sum()
    ref = C.reference(chg)
    al = C.alignment(chg, ref).reindex(mk)
    stats = pd.DataFrame({"mean_price": P.mean(), "volatility": chg.std(),
                          "log_volume": vol_t.mean(), "organic_share": vo / (vo + vc),
                          "alignment": al})
    out["stats"] = stats.fillna(stats.mean())
    # clusters (average linkage, 1 - corr of weekly log changes)
    dist = (1 - chg.corr().fillna(0).to_numpy())
    dist = np.clip((dist + dist.T) / 2, 0, None)
    np.fill_diagonal(dist, 0)
    Lk = linkage(squareform(dist, checks=False), "average")
    for ncl in (3, 6):
        lab = fcluster(Lk, ncl, "maxclust")
        out[f"cluster_{ncl}"] = pd.get_dummies(pd.Series(lab, index=mk), dtype=float).rename(columns=lambda x: f"cl{x}")
        out[f"clusterlab_{ncl}"] = pd.Series(lab, index=mk)
    # target encoding: mean 4-week change in training period (USD)
    d4 = (P.shift(-HORIZON) - P).mean()
    out["target_enc"] = d4.fillna(d4.mean()).to_frame("mean_4w_change")
    out["onehot"] = pd.DataFrame(np.eye(len(mk)), index=mk, columns=mk)
    out["_evr"] = evr
    _cache[key] = out
    return out


def enc_features(enc, typ, ms, c) -> pd.DataFrame | None:
    if enc == "none":
        return None
    T = latent_tables(typ, ms, c)
    if enc in ("onehot", "stats", "target_enc") or enc.startswith("cluster"):
        return T[enc]
    fam, k = enc.rsplit("_", 1)
    return T[fam].iloc[:, :int(k)]


# ---------------------------------------------------------------- windows
def windows(typ, ms, L):
    key = ("win", typ, ms, L)
    if key in _cache:
        return _cache[key]
    P = pw(typ, ms)
    Xs, ys, mi, js = [], [], [], []
    for m, col in enumerate(P.columns):
        W = sliding_window_view(P[col].to_numpy(float), L + HORIZON)
        ok = np.isfinite(W).all(axis=1)
        idx = np.flatnonzero(ok)
        Xs.append(W[idx, :L]); ys.append(W[idx, L:])
        mi.append(np.full(len(idx), m)); js.append(idx + L)
    out = dict(X=np.vstack(Xs), y=np.vstack(ys), m=np.concatenate(mi),
               j=np.concatenate(js), markets=list(P.columns))
    _cache[key] = out
    return out


def fit_eval(model, enc, typ, ms, L, c, tr_mask, ev_mask):
    """Fit on tr_mask, evaluate on ev_mask; encodings fit on weeks < c."""
    W = windows(typ, ms, L)
    F = enc_features(enc, typ, ms, c)
    X = W["X"]
    if F is not None:
        F = F.reindex(W["markets"]).fillna(0).to_numpy()
        X = np.hstack([X, F[W["m"]]])
    last = W["X"][:, -1:]
    ych = W["y"] - last
    if model == "ridge":
        est = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    else:
        est = RandomForestRegressor(**RF)
    est.fit(X[tr_mask], ych[tr_mask])
    pred = last[ev_mask] + est.predict(X[ev_mask])
    err = np.abs(W["y"][ev_mask] - pred).mean(axis=1)
    nerr = np.abs(W["y"][ev_mask] - last[ev_mask]).mean(axis=1)
    return err, nerr, X.shape[1], W["m"][ev_mask]


def run_variant(v):
    typ, model, L, ms, enc = (v[k] for k in ("type", "model", "lookback", "market_set", "encoding"))
    W = windows(typ, ms, L)
    j, last_t = W["j"], W["j"] + HORIZON - 1
    # validation (team split)
    tr = last_t < TR_END
    va = (j >= TR_END) & (last_t < VA_END)
    err, nerr, nf, mm = fit_eval(model, enc, typ, ms, L, TR_END, tr, va)
    row = dict(v, n_features=nf, n_train=int(tr.sum()), n_val=int(va.sum()),
               val_mae=err.mean(), val_naive=nerr.mean(), val_rel=err.mean() / nerr.mean())
    pm = pd.Series(err).groupby(mm).mean()
    pm.index = [W["markets"][i] for i in pm.index]
    # expanding-window CV inside train
    rels = []
    for f, c in enumerate(CV_CUTS, 1):
        tr = last_t < c
        ev = (j >= c) & (last_t < c + CV_WIDTH)
        e, n, _, _ = fit_eval(model, enc, typ, ms, L, c, tr, ev)
        rels.append(e.mean() / n.mean())
        row[f"cv_rel_f{f}"] = rels[-1]
    row["cv_rel_mean"], row["cv_rel_std"] = float(np.mean(rels)), float(np.std(rels, ddof=1))
    return row, pm


# ---------------------------------------------------------------- figures
def family(enc):
    if enc in ("none", "onehot", "stats", "target_enc"):
        return enc
    return enc.rsplit("_", 1)[0]


def fig_maps(types):
    """Figure 1: 2-D latent maps (metros, weeks < train_end)."""
    fams = [("pca_changes", "PCA of weekly log changes"), ("pca_levels", "PCA of price levels"),
            ("seasonal", "PCA of monthly price profile")]
    for colour_by in ("alignment", "cluster"):
        fig, axes = plt.subplots(len(types), 3, figsize=(21, 7.2 * len(types)), squeeze=False)
        for r, typ in enumerate(types):
            T = latent_tables(typ, "metros", TR_END)
            if colour_by == "alignment":
                a = T["stats"]["alignment"]
                grp = pd.qcut(a, 3, labels=[0, 1, 2]).astype(int)
                names = ["low alignment", "mid alignment", "high alignment"]
            else:
                grp = T["clusterlab_6"] - 1
                names = [f"cluster {i+1}" for i in range(6)]
            for cidx, (fam, title) in enumerate(fams):
                ax = axes[r, cidx]
                co = T[fam]
                for g in sorted(grp.unique()):
                    mk = grp.index[grp == g]
                    ax.scatter(co.loc[mk, "pc1"], co.loc[mk, "pc2"], s=45, color=OI[g % 8],
                               label=names[g], edgecolor="k", linewidth=0.4)
                for m in co.index:
                    ax.annotate(m, (co.loc[m, "pc1"], co.loc[m, "pc2"]), fontsize=7,
                                xytext=(3, 3), textcoords="offset points")
                e = T["_evr"][fam]
                ax.set_xlabel(f"PC1 loading ({e[0]*100:.0f}% of variance)")
                ax.set_ylabel(f"PC2 loading ({e[1]*100:.0f}% of variance)")
                ax.set_title(f"{typ}: {title}", fontsize=12)
                ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
                if cidx == 0:
                    ax.legend(fontsize=8, loc="best")
        fig.suptitle(f"Latent market maps (42 metros, fit on weeks before {TR_END_D.date()}), colour = {colour_by}",
                     fontsize=14)
        fig.tight_layout()
        fig.savefig(FIG / f"fig1_latent_map_by-{colour_by}.png", dpi=150)
        plt.close(fig)


def fig_interpret(types):
    """Figure 2: correlation of components 1-3 with market descriptors."""
    fams = [("pca_changes", "changes"), ("pca_levels", "levels"), ("seasonal", "seasonal")]
    cols = ["mean_price", "log_volume", "volatility", "organic_share", "alignment"]
    labels = ["mean price", "log volume", "volatility", "organic share", "alignment"]
    fig, axes = plt.subplots(len(types), 3, figsize=(14, 4.8 * len(types)), squeeze=False,
                             gridspec_kw=dict(hspace=0.75))
    rows = []
    for r, typ in enumerate(types):
        T = latent_tables(typ, "metros", TR_END)
        for cidx, (fam, nm) in enumerate(fams):
            ax = axes[r, cidx]
            M = np.array([[T[fam][f"pc{i}"].corr(T["stats"][c]) for c in cols] for i in (1, 2, 3)])
            for i in range(3):
                rows.append(dict(type=typ, family=fam, pc=i + 1, **dict(zip(cols, M[i]))))
            im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(5)); ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_yticks(range(3)); ax.set_yticklabels([f"PC{i}" for i in (1, 2, 3)])
            for (i, jx), val in np.ndenumerate(M):
                ax.text(jx, i, f"{val:.2f}", ha="center", va="center",
                        color="white" if abs(val) > 0.6 else "black", fontsize=10)
            ax.set_title(f"{typ}: PCA of {nm}", fontsize=11)
    fig.colorbar(im, ax=axes, label="Pearson correlation across 42 metros", shrink=0.8)
    fig.suptitle("What do the latent dimensions mean? (market loadings vs market descriptors, train period)")
    fig.savefig(FIG / "fig2_interpretation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(HERE / "interpretation.csv", index=False)


def fig_bars(res, models, types, ms="metros", L=24):
    """Figure 3a: relative MAE by encoding, CV mean +- std bars, validation dots."""
    sub = res[(res.market_set == ms) & (res.lookback == L)]
    if sub.empty:
        return
    fig, axes = plt.subplots(len(types), len(models), figsize=(8 * len(models), 4.6 * len(types)),
                             squeeze=False, sharex=True)
    colmap = {"none": OI[7], "onehot": OI[3], "pca_changes": OI[0], "pca_levels": OI[5],
              "seasonal": OI[2], "stats": OI[1], "cluster": OI[4], "target_enc": OI[6]}
    for r, typ in enumerate(types):
        for c, mod in enumerate(models):
            ax = axes[r, c]
            s = sub[(sub.type == typ) & (sub.model == mod)].set_index("encoding")
            encs = [e for e in ENCODINGS if e in s.index]
            x = np.arange(len(encs))
            ax.bar(x, s.loc[encs, "cv_rel_mean"], yerr=s.loc[encs, "cv_rel_std"], capsize=3,
                   color=[colmap[family(e)] for e in encs], alpha=0.8, label="CV mean +- std (4 folds)")
            ax.scatter(x, s.loc[encs, "val_rel"], color="k", marker="D", s=28, zorder=3, label="validation")
            ax.axhline(s.loc["none", "cv_rel_mean"] if "none" in s.index else 1, color="grey", ls="--", lw=1)
            ax.axhline(1, color="k", lw=0.6)
            lo = min(s.loc[encs, "cv_rel_mean"].min(), s.loc[encs, "val_rel"].min())
            hi = max((s.loc[encs, "cv_rel_mean"] + s.loc[encs, "cv_rel_std"]).max(), s.loc[encs, "val_rel"].max())
            ax.set_ylim(lo - 0.08, hi + 0.04)
            ax.set_xticks(x); ax.set_xticklabels(encs, rotation=60, ha="right", fontsize=8)
            ax.set_ylabel("MAE relative to naive (1 = last price)")
            ax.set_title(f"{typ}, {mod}, lookback {L}, {ms}")
            if r == 0 and c == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Relative MAE by region encoding (dashed = no encoding, solid = naive)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / f"fig3a_rel_mae_by_encoding__{C.variant_slug(dict(market_set=ms, lookback=L))}.png", dpi=150)
    plt.close(fig)


def fig_k(res, models, types):
    """Figure 3b: relative MAE vs number of latent dimensions k (avg over lookback x market_set)."""
    fig, axes = plt.subplots(len(types), len(models), figsize=(6.5 * len(models), 4.3 * len(types)),
                             squeeze=False)
    ks = [1, 2, 3, 5]
    for r, typ in enumerate(types):
        for c, mod in enumerate(models):
            ax = axes[r, c]
            s = res[(res.type == typ) & (res.model == mod)]
            g = s.groupby("encoding")[["val_rel", "cv_rel_mean"]].mean()
            for fam, col in [("pca_changes", OI[0]), ("pca_levels", OI[5]), ("seasonal", OI[2])]:
                names = [f"{fam}_{k}" for k in ks]
                if not all(n in g.index for n in names):
                    continue
                ax.plot(ks, g.loc[names, "cv_rel_mean"], "o-", color=col, label=f"{fam} CV")
                ax.plot(ks, g.loc[names, "val_rel"], "s--", color=col, alpha=0.6, label=f"{fam} val")
            for ref_, col in [("none", OI[7]), ("onehot", OI[3])]:
                if ref_ in g.index:
                    ax.axhline(g.loc[ref_, "cv_rel_mean"], color=col, lw=1.2, label=f"{ref_} CV")
                    ax.axhline(g.loc[ref_, "val_rel"], color=col, lw=1.2, ls=":", label=f"{ref_} val")
            ax.set_xticks(ks); ax.set_xlabel("latent dimensions k")
            ax.set_ylabel("rel. MAE (mean over lookback, market set)")
            ax.set_title(f"{typ}, {mod}")
            if r == 0 and c == 0:
                ax.legend(fontsize=7, ncol=2)
    fig.suptitle("How many latent dimensions help? (solid = CV, dashed/dotted = validation)")
    fig.tight_layout()
    fig.savefig(FIG / "fig3b_rel_mae_vs_k.png", dpi=150)
    plt.close(fig)


def fig_permarket(res, pm, models, types, ms="metros", L=24):
    """Figure 4: per-market validation MAE change of the best latent encoding vs none / one-hot."""
    s = res[(res.market_set == ms) & (res.lookback == L)]
    cand = s[~s.encoding.isin(["none", "onehot"])]
    if cand.empty:
        return
    for typ in types:
        t = cand[cand.type == typ]
        if t.empty:
            continue
        best = t.groupby("encoding").cv_rel_mean.mean().idxmin()   # chosen on CV, not validation/test
        fig, axes = plt.subplots(2, len(models), figsize=(7 * len(models), 11.5), squeeze=False)
        for c, mod in enumerate(models):
            def get(e):
                return pm.get((typ, mod, L, ms, e))
            for r, ref_ in enumerate(["none", "onehot"]):
                ax = axes[r, c]
                a, b = get(best), get(ref_)
                if a is None or b is None:
                    continue
                d = (a - b).sort_values()
                ax.barh(d.index, d.values, color=np.where(d.values < 0, OI[2], OI[3]))
                ax.axvline(0, color="k", lw=0.8)
                ax.tick_params(axis="y", labelsize=7)
                ax.set_xlabel(f"validation MAE change vs {ref_} (USD; negative = {best} better)")
                ax.set_title(f"{typ}, {mod}: {best} vs {ref_}\n"
                             f"better in {(d<0).sum()}/{len(d)} markets, mean {d.mean():+.4f} USD", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / f"fig4_per_market__{C.variant_slug(dict(type=typ, market_set=ms, lookback=L))}.png", dpi=150)
        plt.close(fig)


def fig_heat(res):
    """Figure 5: robustness heatmaps, encoding x (model, type, lookback, market_set), delta rel MAE vs none."""
    keys = ["model", "type", "lookback", "market_set"]
    res = res.copy()
    base = res[res.encoding == "none"].set_index(keys)
    if base.empty:
        return
    for m in ("val_rel", "cv_rel_mean"):
        res[f"d_{m}"] = res[m].to_numpy() - base.loc[pd.MultiIndex.from_frame(res[keys]), m].to_numpy()
    res["cfg"] = (res.model + "\n" + res.type.str[:4] + "\nL" + res.lookback.astype(str) + "\n" + res.market_set)
    encs = [e for e in ENCODINGS if e in set(res.encoding)]
    for m, nm in [("d_val_rel", "validation"), ("d_cv_rel_mean", "CV mean")]:
        H = res.pivot(index="encoding", columns="cfg", values=m).reindex(encs)
        H = H[sorted(H.columns, key=lambda s: (s.split("\n")[0], s.split("\n")[1], s.split("\n")[2], s.split("\n")[3]))]
        fig, ax = plt.subplots(figsize=(max(9, 0.85 * H.shape[1] + 3), 0.42 * len(encs) + 2))
        vmax = np.nanpercentile(np.abs(H.values), 97)
        im = ax.imshow(H.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")  # red = worse
        ax.set_xticks(range(H.shape[1])); ax.set_xticklabels(H.columns, fontsize=7)
        ax.set_yticks(range(H.shape[0])); ax.set_yticklabels(H.index, fontsize=9)
        for (i, j), val in np.ndenumerate(H.values):
            if np.isfinite(val):
                ax.text(j, i, f"{val*100:+.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(val) > 0.6 * vmax else "black")
        fig.colorbar(im, ax=ax, label="change in relative MAE vs none (red = worse, blue = better)")
        ax.set_title(f"Robustness ({nm}): relative-MAE change vs no encoding, in percentage points of naive MAE")
        fig.tight_layout()
        fig.savefig(FIG / f"fig5_robustness_heatmap_{m[2:]}.png", dpi=150)
        plt.close(fig)
    return res


def summarize(res):
    keys = ["model", "type", "lookback", "market_set"]
    out = []
    ref = {e: res[res.encoding == e].set_index(keys) for e in ("none", "onehot")}
    for enc in sorted(set(res.encoding)):
        for model in sorted(set(res.model)) + ["all"]:
            s = res[(res.encoding == enc) & ((res.model == model) | (model == "all"))].set_index(keys)
            row = dict(encoding=enc, model=model, n_configs=len(s))
            for rn, R in ref.items():
                R_ = R.reindex(s.index)
                dv, dc = s.val_rel - R_.val_rel, s.cv_rel_mean - R_.cv_rel_mean
                row[f"d_val_vs_{rn}"] = dv.mean() if len(s) else np.nan
                row[f"d_cv_vs_{rn}"] = dc.mean() if len(s) else np.nan
                row[f"share_better_both_vs_{rn}"] = ((dv < 0) & (dc < 0)).mean() if len(s) else np.nan
                fw = np.mean([(s[f"cv_rel_f{f}"] < R_[f"cv_rel_f{f}"]).mean() for f in range(1, 5)])
                row[f"fold_win_vs_{rn}"] = fw
            row["mean_val_rel"], row["mean_cv_rel"] = s.val_rel.mean(), s.cv_rel_mean.mean()
            out.append(row)
    S = pd.DataFrame(out)
    S.to_csv(HERE / "encoding_summary.csv", index=False)
    return S


def main():
    t0 = time.time()
    rows, pm = [], {}
    variants = list(C.sweep(GRID))
    for n, v in enumerate(variants):
        row, pmk = run_variant(v)
        rows.append(row)
        pm[(v["type"], v["model"], v["lookback"], v["market_set"], v["encoding"])] = pmk
        if n % 20 == 0:
            print(f"[{n+1}/{len(variants)}] {C.variant_slug(v)}  val_rel={row['val_rel']:.3f} "
                  f"cv_rel={row['cv_rel_mean']:.3f}  t={time.time()-t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results.csv", index=False)
    types = [t for t in GRID["type"] if t in set(res.type)]
    models = [m for m in GRID["model"] if m in set(res.model)]
    # clusters for README (metros, train period)
    cl = []
    for typ in types:
        T = latent_tables(typ, "metros", TR_END)
        cl.append(pd.DataFrame({"type": typ, "market": T["clusterlab_6"].index,
                                "cluster6": T["clusterlab_6"].values, "cluster3": T["clusterlab_3"].values}))
    pd.concat(cl).sort_values(["type", "cluster6", "market"]).to_csv(HERE / "clusters.csv", index=False)
    fig_maps(types)
    fig_interpret(types)
    fig_bars(res, models, types, "metros", 24)
    if 8 in set(res.lookback) and "all" in set(res.market_set):
        fig_bars(res, models, types, "all", 8)
    fig_k(res, models, types)
    fig_permarket(res, pm, models, types)
    fig_heat(res)
    summarize(res)
    pd.concat({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}|{k[4]}": v for k, v in pm.items()}).rename("val_mae") \
        .rename_axis(["variant", "market"]).reset_index().to_csv(HERE / "per_market_val_mae.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s, {len(res)} variants")


if __name__ == "__main__":
    main()
