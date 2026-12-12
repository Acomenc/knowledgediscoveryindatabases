"""Predict city r at week t+h when the other 41 metros are already known up to t+h.

Run from plots-erik/:  uv run python given-others/analyze.py [--set k=v1,v2]
Information: r's own prices up to week t; the other 41 metros up to and including t+h.
Target: change of r's price from t to t+h (USD). Weeks >= val_end (test) are never used.
Every learned object (PCA loadings, seasonal profile, DFT/PAA representation, neighbours,
regression coefficients) is fitted only on weeks/targets before the end of the training part
of each evaluation (train_end for validation, the CV edge for CV folds).
spec strings (no commas, so --set works):  family[:p=v[:p=v]]
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV

from common import calendar, load, out_dir, split_dates, sweep, variant_slug, wide

GRID = {
    "type": ["conventional", "organic"],
    "h": [1, 2, 3, 4],
    "spec": (["naive", "ridge_all_change", "ridge_all_level"]
             + [f"pca_latent:k={k}" for k in (1, 2, 3, 5)]
             + [f"decomp_latent:W={w}" for w in (8, 13, 26)]
             + [f"decomp_latent_ownseason:W={w}" for w in (8, 13, 26)]
             + [f"fourier_knn:n={n}:m={m}" for n in (4, 8) for m in (3, 5, 10)]
             + [f"paa_knn:s={s}:m={m}" for s in (8, 16) for m in (3, 5, 10)]),
}
N_FOLDS, CV_START_FRAC = 4, 0.6
MIN_I = 25            # first usable origin week (so a 26-week trend window exists for every model)
ALPHAS = np.logspace(-2, 4, 14)

BLUE, ORANGE, GREEN, VERM, SKY, PINK, GREY = ("#0072B2", "#E69F00", "#009E73", "#D55E00",
                                              "#56B4E9", "#CC79A7", "#7f7f7f")
FAMILIES = ["ridge_all_change", "ridge_all_level", "pca_latent", "decomp_latent",
            "decomp_latent_ownseason", "fourier_knn", "paa_knn"]
FCOL = dict(zip(FAMILIES, [BLUE, SKY, GREY, VERM, ORANGE, GREEN, PINK]))
FLAB = {"ridge_all_change": "ridge: others' change", "ridge_all_level": "ridge: others' level",
        "pca_latent": "PCA latent", "decomp_latent": "decomposition latent",
        "decomp_latent_ownseason": "decomposition + own season",
        "fourier_knn": "Fourier neighbours", "paa_knn": "PAA neighbours"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

DF = load()
CAL = calendar(DF)
TRAIN_END, VAL_END = split_dates(DF)
TI, VI = CAL.get_loc(TRAIN_END), CAL.get_loc(VAL_END)
MONTHS = CAL.month.to_numpy()
FIG = out_dir(__file__)
PW = {t: wide(DF, t) for t in ("conventional", "organic")}
CITIES = list(PW["conventional"].columns)
N = len(CITIES)
PRICE = {t: PW[t].to_numpy(float) for t in PW}
LOG = {t: np.log(PRICE[t]) for t in PW}
assert not np.isnan(PRICE["conventional"]).any() and not np.isnan(PRICE["organic"]).any()
OTHERS = [np.array([c for c in range(N) if c != r]) for r in range(N)]


def parse(spec: str):
    parts = spec.split(":")
    return parts[0], {k: int(v) for k, v in (p.split("=") for p in parts[1:])}


# ---------------------------------------------------------------- folds ----
def folds():
    """(name, train_end_index e, test target indices). Targets j; train uses targets j < e."""
    yield "val", TI, np.arange(TI, VI)
    edges = np.linspace(CV_START_FRAC * TI, TI, N_FOLDS + 1).round().astype(int)
    for k in range(N_FOLDS):
        yield f"cv{k + 1}", int(edges[k]), np.arange(edges[k], edges[k + 1])


def train_js(h, e):
    return np.arange(MIN_I + h, e)


# ------------------------------------------------------ decomposition ----
@lru_cache(None)
def components(typ: str, W: int, e: int):
    """Causal multiplicative decomposition of log price: L = Trend + Seasonal + Random.
    Trend_t = mean of L over weeks t-W+1..t. Seasonal = calendar-month profile of (L - Trend),
    estimated on weeks < e, centred over the 12 months. Random = remainder."""
    L = LOG[typ]
    Tr = pd.DataFrame(L).rolling(W).mean().to_numpy()
    D = L - Tr
    prof = np.zeros((12, N))
    for m in range(1, 13):
        sel = (MONTHS[:e] == m) & np.isfinite(D[:e, 0])
        if sel.any():
            prof[m - 1] = D[:e][sel].mean(0)
    prof -= prof.mean(0)
    S = prof[MONTHS - 1]
    return Tr, S, L - Tr - S, prof


def decomp_features(typ, W, e, js, h):
    Tr, S, R, _ = components(typ, W, e)
    i = js - h
    dT, dS, dR = Tr[js] - Tr[i], S[js] - S[i], R[js] - R[i]
    return dT, dS, dR


def decomp_fit(typ, h, e, W, own):
    """Per city: OLS of r's h-week log change on [others' mean dTrend, dSeasonal (or own), dRandom]."""
    js = train_js(h, e)
    dT, dS, dR = decomp_features(typ, W, e, js, h)
    L = LOG[typ]
    models = []
    for r in range(N):
        o = OTHERS[r]
        xs = dS[:, r] if own else dS[:, o].mean(1)
        X = np.column_stack([dT[:, o].mean(1), xs, dR[:, o].mean(1)])
        y = L[js, r] - L[js - h, r]
        models.append(LinearRegression().fit(X, y))
    return models


# ---------------------------------------------------- representations ----
def zseries(typ, e):
    L = LOG[typ][:e]
    return (L - L.mean(0)) / L.std(0)


def representation(kind, typ, e, size):
    z = zseries(typ, e)
    if kind == "fourier_knn":
        f = np.fft.rfft(z, axis=0, norm="ortho")[1:size + 1]  # drop DC (zero after z-norm)
        return np.hstack([f.real.T, f.imag.T])               # 42 x 2n
    return np.array([seg.mean(0) for seg in np.array_split(z, size)]).T  # 42 x segments


def neighbours(rep, m):
    d = np.linalg.norm(rep[:, None] - rep[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1)[:, :m]


# ------------------------------------------------------------- models ----
def fit_predict(typ, h, spec, e, test):
    """Return predicted USD change of price (len(test) x 42)."""
    fam, p = parse(spec)
    Pm, L = PRICE[typ], LOG[typ]
    ji, jt = train_js(h, e), test
    pi = Pm[test - h]
    if fam == "naive":
        return np.zeros((len(test), N))
    if fam in ("ridge_all_change", "ridge_all_level"):
        out = np.zeros((len(test), N))
        for r in range(N):
            o = OTHERS[r]

            def feat(js):
                if fam == "ridge_all_change":
                    return Pm[js][:, o] - Pm[js - h][:, o]
                return Pm[js][:, o] - Pm[js - h, r][:, None]
            m = RidgeCV(alphas=ALPHAS).fit(feat(ji), Pm[ji, r] - Pm[ji - h, r])
            out[:, r] = m.predict(feat(jt))
        return out
    if fam == "pca_latent":
        dl = np.diff(L[:e], axis=0)
        s = dl.std(0, ddof=1)
        V = np.linalg.svd(dl / s, full_matrices=False)[2][:p["k"]].T      # 42 x k
        dz = (L[test] - L[test - h]) / s                                  # h-week sum of standardised changes
        dlog = np.zeros((len(test), N))
        for r in range(N):
            o = OTHERS[r]
            w = V[r] @ np.linalg.pinv(V[o])                               # least-squares scores from 41 others
            dlog[:, r] = s[r] * (dz[:, o] @ w)
        return pi * np.expm1(dlog)
    if fam in ("decomp_latent", "decomp_latent_ownseason"):
        own = fam.endswith("ownseason")
        models = decomp_fit(typ, h, e, p["W"], own)
        dT, dS, dR = decomp_features(typ, p["W"], e, test, h)
        dlog = np.zeros((len(test), N))
        for r in range(N):
            o = OTHERS[r]
            xs = dS[:, r] if own else dS[:, o].mean(1)
            dlog[:, r] = models[r].predict(np.column_stack([dT[:, o].mean(1), xs, dR[:, o].mean(1)]))
        return pi * np.expm1(dlog)
    if fam in ("fourier_knn", "paa_knn"):
        nb = neighbours(representation(fam, typ, e, p["n"] if fam == "fourier_knn" else p["s"]), p["m"])
        dtr, dte = L[ji] - L[ji - h], L[jt] - L[jt - h]
        dlog = np.zeros((len(test), N))
        for r in range(N):
            m = LinearRegression().fit(dtr[:, nb[r]].mean(1, keepdims=True), dtr[:, r])
            dlog[:, r] = m.predict(dte[:, nb[r]].mean(1, keepdims=True))
        return pi * np.expm1(dlog)
    raise ValueError(spec)


def run_variant(v):
    typ, h, spec = v["type"], v["h"], v["spec"]
    fam, p = parse(spec)
    Pm = PRICE[typ]
    row = {**v, "family": fam, "params": ",".join(f"{k}={x}" for k, x in p.items())}
    rels, maes, store = [], [], {}
    for name, e, test in folds():
        pred = fit_predict(typ, h, spec, e, test)
        actual = Pm[test] - Pm[test - h]
        err, nerr = np.abs(actual - pred), np.abs(actual)
        if name == "val":
            row.update(val_mae_usd=err.mean(), val_naive_mae_usd=nerr.mean(), val_rel_mae=err.mean() / nerr.mean(),
                       n_val=len(test))
            store = {"city_rel": err.mean(0) / nerr.mean(0), "pred_price": Pm[test - h] + pred, "test": test}
        else:
            rels.append(err.mean() / nerr.mean())
            maes.append(err.mean())
    row.update(cv_mae_usd=np.mean(maes), cv_rel_mean=np.mean(rels), cv_rel_sd=np.std(rels, ddof=1),
               **{f"cv{k + 1}_rel": r for k, r in enumerate(rels)})
    for k in ("k", "W", "n", "s", "m"):
        row[k] = p.get(k, np.nan)
    return row, store


# ------------------------------------------------------------ analysis ----
def best_specs(res):
    """Best variant per (type, h, family) by CV mean relative MAE (never by validation)."""
    idx = res.groupby(["type", "h", "family"])["cv_rel_mean"].idxmin()
    return res.loc[idx].set_index(["type", "h", "family"])


OFFS = {"Jacksonville": (-8, 9), "Tampa": (-34, -8), "Syracuse": (-42, -10), "BuffaloRochester": (6, -12),
        "MiamiFtLauderdale": (8, -4), "Orlando": (-14, 8)}


def label_cities(ax, xs, ys, names, offsets=OFFS):
    for x, y, n in zip(xs, ys, names):
        dx, dy = (offsets or {}).get(n, (4, 4))
        ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7)


def main():
    rows, store = [], {}
    for v in sweep(GRID):
        row, st = run_variant(v)
        rows.append(row)
        store[(v["type"], v["h"], v["spec"])] = st
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results.csv", index=False)
    best = best_specs(res)
    pcs = []
    for (typ, h, fam), r in best.iterrows():
        cr = store[(typ, h, r["spec"])]["city_rel"]
        pcs += [{"type": typ, "h": h, "model": r["spec"], "city": c, "val_rel_mae": x} for c, x in zip(CITIES, cr)]
    pd.DataFrame(pcs).to_csv(HERE / "per_city.csv", index=False)
    best.reset_index().to_csv(HERE / "best_by_cv.csv", index=False)
    print(best.loc[(slice(None), 4, slice(None)), ["spec", "val_rel_mae", "cv_rel_mean", "cv_rel_sd"]].round(3).to_string())
    figures(res, best, store)


def figures(res, best, store):
    types = ["conventional", "organic"]
    # fig1 ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, typ in zip(axes, types):
        for i, fam in enumerate(FAMILIES):
            r = best.loc[(typ, 4, fam)]
            ax.bar(i, r["val_rel_mae"], color=FCOL[fam], width=.7)
            ax.errorbar(i, r["cv_rel_mean"], yerr=r["cv_rel_sd"], fmt="D", color="k", ms=5, capsize=3, lw=1.2)
            ax.text(i, 0.02, r["spec"].split(":", 1)[1] if ":" in r["spec"] else "", rotation=90, ha="center",
                    va="bottom", fontsize=7, color="white")
        ax.axhline(1, color="k", ls="--", lw=1)
        ax.set_xticks(range(len(FAMILIES)))
        ax.set_xticklabels([FLAB[f] for f in FAMILIES], rotation=40, ha="right", fontsize=8)
        ax.set_title(typ)
    axes[0].set_ylabel("MAE relative to naive (1.0 = naive)")
    axes[1].plot([], [], "kD", label="CV mean ± sd (4 folds)"); axes[1].plot([], [], "k--", label="naive")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8, ncol=2); axes[1].set_ylim(0, 1.45)
    cv = {t: best.loc[(t, 4)].sort_values("cv_rel_mean").iloc[0] for t in types}
    fig.suptitle(f"Knowing the other 41 cities cuts the 4-week error to about "
                 f"{cv['conventional']['cv_rel_mean']:.2f}x (conventional) and {cv['organic']['cv_rel_mean']:.2f}x (organic) of naive\n"
                 "bars = validation, diamonds = CV; best variant per family chosen by CV (h = 4)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig1_hero__h-4.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # fig2 ------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for j, typ in enumerate(types):
        for i, (col, ttl) in enumerate([("val_rel_mae", "validation"), ("cv_rel_mean", "CV mean")]):
            ax = axes[i, j]
            for fam in FAMILIES:
                ys = [best.loc[(typ, h, fam), col] for h in (1, 2, 3, 4)]
                ax.plot([1, 2, 3, 4], ys, "o-", color=FCOL[fam], label=FLAB[fam], lw=1.5, ms=4)
            ax.axhline(1, color="k", ls="--", lw=1)
            ax.set_title(f"{typ}, {ttl}"); ax.set_xticks([1, 2, 3, 4])
            if j == 0:
                ax.set_ylabel("MAE relative to naive")
            if i == 1:
                ax.set_xlabel("horizon h (weeks)")
    h_, l_ = axes[0, 0].get_legend_handles_labels() if axes[0, 0].get_legend_handles_labels()[0] else axes[0, 1].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Relative error mostly falls with horizon: the other cities help more at 3-4 weeks than at 1 week", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "fig2_horizon.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # fig3 ------------------------------------------------------------
    typ = "conventional"
    rr = min(["ridge_all_change", "ridge_all_level"], key=lambda f: best.loc[(typ, 4, f), "cv_rel_mean"])
    rs, ds = best.loc[(typ, 4, rr), "spec"], best.loc[(typ, 4, "decomp_latent"), "spec"]
    x, y = store[(typ, 4, rs)]["city_rel"], store[(typ, 4, ds)]["city_rel"]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    fl, ny, pit = ["Orlando", "Jacksonville", "Tampa", "MiamiFtLauderdale"], ["Albany", "BuffaloRochester", "Syracuse"], ["Pittsburgh"]
    ax.loglog([.05, 4], [.05, 4], color=GREY, ls=":"); ax.axhline(1, color="k", ls="--", lw=.8); ax.axvline(1, color="k", ls="--", lw=.8)
    for names, col, lab in [(fl, GREEN, "Florida"), (ny, ORANGE, "upstate NY"), (pit, VERM, "Pittsburgh")]:
        idx = [CITIES.index(c) for c in names if c in CITIES]
        ax.scatter(x[idx], y[idx], s=45, color=col, label=lab, zorder=3)
        label_cities(ax, x[idx], y[idx], [CITIES[i] for i in idx])
    other = [i for i, c in enumerate(CITIES) if c not in fl + ny + pit]
    ax.scatter(x[other], y[other], s=25, color=BLUE, alpha=.6, label="other metros")
    ax.set_xlabel(f"ridge on all others ({rs}): relative MAE")
    ax.set_ylabel(f"decomposition latent ({ds}): relative MAE")
    n_better = int((y < x).sum())
    ax.set_title(f"Ridge is better for {N - n_better} of 42 cities; both fail on Pittsburgh\nconventional, h = 4, validation", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig3_per_city.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # fig4 ------------------------------------------------------------
    W = int(best.loc[(typ, 4, "decomp_latent"), "W"])
    models = decomp_fit(typ, 4, TI, W, False)
    B = np.array([m.coef_ for m in models])
    crel = store[(typ, 4, ds)]["city_rel"]
    pd.DataFrame({"city": CITIES, "beta_trend": B[:, 0], "beta_seasonal": B[:, 1], "beta_random": B[:, 2],
                  "intercept": [m.intercept_ for m in models], "val_rel_mae": crel}).to_csv(HERE / "decomp_loadings.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, c, lab, cm in [(axes[0], B[:, 1], "beta_seasonal (follows the others' seasonal swing)", "viridis"),
                           (axes[1], crel, "validation relative MAE", "viridis_r")]:
        sc = ax.scatter(B[:, 0], B[:, 2], c=c, cmap=cm, s=45, edgecolor="k", lw=.4)
        fig.colorbar(sc, ax=ax, label=lab, shrink=.85)
        show = ["Orlando", "Jacksonville", "Tampa", "MiamiFtLauderdale", "Albany", "BuffaloRochester", "Syracuse",
                "Pittsburgh", "LosAngeles", "SanDiego", "Spokane", "StLouis", "Seattle", "Nashville", "Detroit", "Boise", "SanFrancisco"]
        ix = [CITIES.index(c) for c in show if c in CITIES]
        label_cities(ax, B[ix, 0], B[ix, 2], [CITIES[i] for i in ix], {**OFFS, "Orlando": (-44, 4), "Tampa": (6, 0), "MiamiFtLauderdale": (6, -10),
                     "Jacksonville": (6, 0), "LosAngeles": (-12, 7), "SanDiego": (6, -10), "Syracuse": (6, -3), "BuffaloRochester": (6, -3)})
        ax.axhline(1, color=GREY, ls=":", lw=.8); ax.axvline(1, color=GREY, ls=":", lw=.8)
        ax.set_xlabel("beta_trend: slow price drift, follows the others' trend (1 = one-for-one)")
        ax.set_ylabel("beta_random: short-term moves, follows the others' (1 = one-for-one)")
    axes[0].set_title("Each city's 3-number representation"); axes[1].set_title("Same map, coloured by prediction error")
    fig.suptitle(f"Florida cities amplify the others' short-term moves (beta about 1.7-1.9); Albany, Syracuse and Buffalo barely follow the others' trend\n(conventional, W = {W}, h = 4, fitted on train weeks)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig4_decomp_loadings.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # fig5 ------------------------------------------------------------
    city = "Orlando"; ci = CITIES.index(city)
    Tr, S, R, prof = components(typ, W, TI)
    L = LOG[typ]; o = OTHERS[ci]; xs = slice(0, VI); d = CAL[xs]
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.5), sharex=True)
    for col, (name, sel) in enumerate([(city, [ci]), ("mean of the other 41", o)]):
        f = lambda a: a[xs][:, sel].mean(1)
        ax = axes[0, col]; ax.plot(d, f(L), color=BLUE, lw=1.2, label="log price"); ax.plot(d, f(Tr), color=VERM, lw=1.5, label=f"trend (trailing {W}-week mean)")
        ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_title(name)
        axes[1, col].plot(d, f(S), color=ORANGE, lw=1.5); axes[2, col].plot(d, f(R), color=GREEN, lw=1)
    for r_, lab in enumerate(["log price and trend", "seasonal (calendar-month profile)", "random (remainder)"]):
        axes[r_, 0].set_ylabel(lab, fontsize=9)
        lo = min(axes[r_, 0].get_ylim()[0], axes[r_, 1].get_ylim()[0]); hi = max(axes[r_, 0].get_ylim()[1], axes[r_, 1].get_ylim()[1])
        for c in (0, 1):
            axes[r_, c].set_ylim(lo, hi); axes[r_, c].axvline(TRAIN_END, color="k", ls=":", lw=.8)
    import matplotlib.dates as mdates
    for a in axes[2]:
        a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[2, 0].text(TRAIN_END, axes[2, 0].get_ylim()[0], " validation ->", fontsize=8, va="bottom")
    fig.suptitle(f"Orlando moves with the other cities' trend, season and random part (conventional, W = {W})\n"
                 "log price = trend + seasonal + random; seasonal profile fitted on train weeks only", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig5_lecture_decomposition_example.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # fig6 ------------------------------------------------------------
    picks = {"naive": ("naive", GREY), "best ridge": (rs, BLUE), "best decomposition": (ds, VERM),
             "best Fourier": (best.loc[(typ, 4, "fourier_knn"), "spec"], GREEN)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    for ax, city in zip(axes, ["Orlando", "Pittsburgh"]):
        ci = CITIES.index(city); test = store[(typ, 4, rs)]["test"]
        ax.plot(CAL[test], PRICE[typ][test, ci], "k-", lw=2.2, label="actual")
        for lab, (spec, col) in picks.items():
            ax.plot(CAL[test], store[(typ, 4, spec)]["pred_price"][:, ci], "o--" if lab == "naive" else "o-", ms=3, lw=1.3,
                    color=col, label=f"{lab} ({spec})")
        ax.set_title(f"{city}: relative MAE ridge {store[(typ, 4, rs)]['city_rel'][ci]:.2f}, decomposition {store[(typ, 4, ds)]['city_rel'][ci]:.2f}", fontsize=10)
        ax.set_ylabel("price (USD per avocado)"); ax.tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("4-week-ahead prediction in the validation period: Orlando is tracked well, Pittsburgh is not (conventional)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig6_examples.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
