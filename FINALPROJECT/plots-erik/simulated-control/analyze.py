"""Positive/negative control: run the forecasting pipeline on simulated price panels.

Run from plots-erik/:  uv run python simulated-control/analyze.py [--set k=v1,v2]
Pipeline = trend-feature/analyze.py without trend features: lookback L prices -> next 4 weekly
price changes vs the last price, one global model (Ridge / RandomForest) for all markets.
Metric: MAE / MAE of naive "last price" (1 = naive; < 1 = model wins).
Simulated panels have the real shape (42 markets x 169 weeks) and are calibrated to the train
period of the real data (per-market mean price, per-market weekly-change sd, mean cross-market
correlation of changes). Test weeks are never used.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import calendar, load, out_dir, split_dates, sweep, variant_slug, wide

GRID = {
    "process": ["random_walk", "ar_reversion", "seasonal", "common_factor", "real"],
    "amp": [0.05, 0.10, 0.20],          # seasonal amplitude in USD (only used by 'seasonal')
    "type": ["conventional", "organic"],
    "model": ["ridge", "rf"],
    "lookback": [24, 8],
    "seed": [0, 1, 2, 3, 4],            # simulation seed (ignored by 'real')
}
HORIZON = 4
N_FOLDS = 4
CV_START_FRAC = 0.6
RIDGE_ALPHA = 10.0
RF_PARAMS = dict(n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=0, n_jobs=-1)
TARGET_ACF1 = -0.28                      # real lag-1 autocorrelation of weekly changes
PHI_AR = 1 + 2 * TARGET_ACF1             # AR(1) on levels: acf1(diff) = -(1-phi)/2  -> phi = 0.44
PHI_LOCAL = 0.5 ** (1 / 1.5)             # half-life 1.5 weeks
COL = {"random_walk": "#999999", "ar_reversion": "#009E73", "seasonal": "#0072B2",
       "common_factor": "#E69F00", "real": "#D55E00"}
MCOL = {"ridge": "#56B4E9", "rf": "#CC79A7"}
LABEL = {"random_walk": "random walk\n(no structure)", "ar_reversion": "mean-reverting\nAR(1)",
         "seasonal": "seasonal\n(amp {amp})", "common_factor": "common factor\n+ local reversion",
         "real": "REAL\navocado"}
FIG = out_dir(__file__)
DF = load()
CAL = calendar(DF)
TRAIN_END, VAL_END = split_dates(DF)
TI, VI = CAL.get_loc(TRAIN_END), CAL.get_loc(VAL_END)
DOY = CAL.day_of_year.to_numpy()
REAL = {t: wide(DF, t) for t in ["conventional", "organic"]}


# ------------------------------------------------------------ simulator ----
def calibration(typ: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-market train mean price, train weekly-change sd, mean pairwise corr of changes."""
    tr = REAL[typ].iloc[:TI]
    d = tr.diff()
    c = d.corr().to_numpy()
    rho = float(np.nanmean(c[np.triu_indices_from(c, 1)]))
    return tr.mean().to_numpy(), d.std().to_numpy(), max(rho, 0.0)


def ar1(rng, phi, sd_innov, shape):
    """Stationary AR(1) paths, time on axis 0."""
    x = np.zeros(shape)
    x[0] = rng.normal(0, sd_innov / np.sqrt(1 - phi ** 2), shape[1:])
    for t in range(1, shape[0]):
        x[t] = phi * x[t - 1] + rng.normal(0, sd_innov, shape[1:])
    return x


def simulate(process: str, typ: str, seed: int, amp: float = 0.0) -> pd.DataFrame:
    """Date x market panel with the real shape. Weekly-change sd = real sd (random walk: 12-week-change based)."""
    mu, s, rho = calibration(typ)
    T, M = len(CAL), len(mu)
    rng = np.random.default_rng(seed)
    if process == "random_walk":
        # increment sd from 12-week changes (sd12 / sqrt(12)): weekly sd is inflated by reversion
        # noise and would make the walk drift to negative prices
        s12 = REAL[typ].iloc[:TI].diff(12).std().to_numpy() / np.sqrt(12)
        p = mu + np.vstack([np.zeros(M), np.cumsum(rng.normal(0, s12, (T - 1, M)), 0)])
    elif process in ("ar_reversion", "seasonal"):
        # diff variance of AR(1) = 2 sd_e^2 / (1 + phi)
        x = ar1(rng, PHI_AR, s * np.sqrt((1 + PHI_AR) / 2), (T, M))
        p = mu + x
        if process == "seasonal":   # same phase in every market (annual pattern)
            p = p + amp * np.sin(2 * np.pi * DOY / 365.25 - 1.0)[:, None]
    elif process == "common_factor":
        F = np.concatenate([[0.0], np.cumsum(rng.normal(0, 1, T - 1))])   # national random walk
        sd_local_diff = s * np.sqrt(1 - rho)
        x = ar1(rng, PHI_LOCAL, sd_local_diff * np.sqrt((1 + PHI_LOCAL) / 2), (T, M))
        p = mu + np.sqrt(rho) * s * F[:, None] + x
    else:
        raise ValueError(process)
    return pd.DataFrame(p, index=CAL, columns=REAL[typ].columns)


# ------------------------------------------------------------- pipeline ----
def windows(P: pd.DataFrame, L: int) -> dict:
    X, Y, first, last = [], [], [], []
    for m in P.columns:
        p = P[m].to_numpy(float)
        for j in range(L, len(p) - HORIZON + 1):
            x, y = p[j - L:j], p[j:j + HORIZON]
            if np.isfinite(x).all() and np.isfinite(y).all():
                X.append(x); Y.append(y); first.append(j); last.append(j + HORIZON - 1)
    return dict(X=np.array(X), y=np.array(Y), first=np.array(first), last=np.array(last))


def folds(w):
    """(name, train_mask, test_mask): validation, then expanding-window CV inside train."""
    f, l = w["first"], w["last"]
    yield "val", l < TI, (f >= TI) & (l < VI)
    edges = np.linspace(CV_START_FRAC * TI, TI, N_FOLDS + 1).round().astype(int)
    for k in range(N_FOLDS):
        yield f"cv{k + 1}", l < edges[k], (f >= edges[k]) & (l < edges[k + 1])


def make_model(name):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    return RandomForestRegressor(**RF_PARAMS)


def panel(v: dict) -> pd.DataFrame:
    if v["process"] == "real":
        return REAL[v["type"]]
    return simulate(v["process"], v["type"], v["seed"], v["amp"])


def run_variant(v: dict, P: pd.DataFrame) -> dict:
    w = windows(P, v["lookback"])
    ychg = w["y"] - w["X"][:, -1:]
    rel = {}
    for name, tr, te in folds(w):
        pred = make_model(v["model"]).fit(w["X"][tr], ychg[tr]).predict(w["X"][te])
        rel[name] = np.abs(ychg[te] - pred).mean() / np.abs(ychg[te]).mean()
    cv = [rel[f"cv{k + 1}"] for k in range(N_FOLDS)]
    return {**v, "val_rel": rel["val"], "cv_rel_mean": np.mean(cv), "cv_rel_sd": np.std(cv, ddof=1)}


def combos():
    """Grid combinations without duplicates: amp only matters for seasonal, seed not for real."""
    seen = set()
    for v in sweep(GRID):
        if v["process"] != "seasonal":
            v = {**v, "amp": 0.0}
        if v["process"] == "real":
            v = {**v, "seed": 0}
        key = tuple(v.items())
        if key not in seen:
            seen.add(key)
            yield v
    if "ar_reversion" in GRID["process"] and "seasonal" in GRID["process"]:
        pass  # amp 0.0 reference for the amplitude figure is ar_reversion


# -------------------------------------------------------------- figures ----
def style():
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.grid": True, "grid.alpha": .3,
                         "axes.spines.top": False, "axes.spines.right": False})


def groups(res, lookback, amps=None):
    """Ordered x-groups: (process, amp, label)."""
    out = []
    for p in GRID["process"]:
        if p == "seasonal":
            for a in sorted(res[res.process == "seasonal"].amp.unique()):
                out.append((p, a, LABEL[p].format(amp=a)))
        elif p in set(res.process):
            out.append((p, 0.0, LABEL[p]))
    return out


def fig_hero(res, L, col="val_rel", fname=None, title_extra="validation"):
    types = sorted(res["type"].unique())
    fig, axes = plt.subplots(len(types), 1, figsize=(13, 4.8 * len(types)), sharey=True, squeeze=False)
    for ax, typ in zip(axes[:, 0], types):
        g = res[(res.type == typ) & (res.lookback == L)]
        grp = groups(g, L)
        for i, (p, a, lab) in enumerate(grp):
            for k, mod in enumerate(["ridge", "rf"]):
                s = g[(g.process == p) & (g.amp == a) & (g.model == mod)][col]
                x = i + (k - .5) * 0.36
                ax.bar(x, s.mean(), 0.34, color=MCOL[mod], edgecolor=COL[p], linewidth=2.5,
                       label={"ridge": "Ridge", "rf": "Random forest"}[mod] if i == 0 else None)
                if len(s) > 1:
                    ax.scatter(np.full(len(s), x) + np.linspace(-.07, .07, len(s)), s, color="k", s=12, zorder=3)
                ax.text(x, max(s.max(), s.mean()) + 0.02, f"{s.mean():.2f}", ha="center", fontsize=8)
        ax.axhline(1, color="k", ls="--", lw=1.2)
        ax.text(-.45, 1.01, "naive = 1.0", ha="left", va="bottom", fontsize=9)
        ax.set_ylim(0.5, 1.25)
        ax.set_xticks(range(len(grp))); ax.set_xticklabels([x[2] for x in grp], fontsize=9)
        ax.set_ylabel("MAE relative to naive\n(below 1 = beats naive)")
        ax.set_title(f"{typ} avocados")
        if typ == types[0]:
            ax.legend(loc="lower left", fontsize=9)
    fig.suptitle(f"Does the pipeline beat 'last price' when structure exists?  ({title_extra}, lookback {L}, "
                 f"dots = simulation seeds)", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / (fname or f"fig1_hero_{col}__lookback-{L}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_examples(typ="conventional", seed=0, n=3, amp=0.10):
    mk = list(REAL[typ].columns)[::14][:n]
    procs = ["real", "random_walk", "ar_reversion", "seasonal", "common_factor"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=True, sharex=True)
    ls = ["-", "--", ":"]
    for ax, p in zip(axes, procs):
        P = REAL[typ] if p == "real" else simulate(p, typ, seed, amp)
        for m, l in zip(mk, ls):
            ax.plot(P.index, P[m], ls=l, color=COL[p], lw=1.4, label=m)
        ax.axvline(TRAIN_END, color="k", lw=.7); ax.axvline(VAL_END, color="k", lw=.7)
        ax.set_title(LABEL[p].replace("\n", " ").format(amp=amp), fontsize=11, color=COL[p])
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("average price (USD)"); axes[0].legend(fontsize=8)
    fig.suptitle(f"Real vs simulated series, {typ} (same 3 markets as calibration targets; vertical lines = train/val/test)", y=1.03)
    fig.tight_layout(); fig.savefig(FIG / f"fig2_examples__{typ}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_amplitude(res, L=24):
    g = res[(res.lookback == L)]
    types = sorted(g["type"].unique())
    fig, axes = plt.subplots(1, len(types), figsize=(6.5 * len(types), 4.4), sharey=True, squeeze=False)
    for ax, typ in zip(axes[0], types):
        h = g[g.type == typ]
        for mod in ["ridge", "rf"]:
            pts = []
            for a, src in [(0.0, h[h.process == "ar_reversion"])] + [(a, h[(h.process == "seasonal") & (h.amp == a)])
                                                                    for a in sorted(h[h.process == "seasonal"].amp.unique())]:
                s = src[src.model == mod]["val_rel"]
                pts.append((a, s.mean(), s.min(), s.max()))
            a_, m_, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(a_, m_, yerr=[m_ - lo, hi - m_], fmt="o-", color=MCOL[mod], capsize=3,
                        label={"ridge": "Ridge", "rf": "Random forest"}[mod])
        r = h[h.process == "real"]
        for mod in ["ridge", "rf"]:
            ax.axhline(r[r.model == mod]["val_rel"].iloc[0], color=MCOL[mod], ls=":", lw=1.5)
        ax.axhline(1, color="k", ls="--", lw=1)
        ax.set_title(f"{typ} (dotted = real data)"); ax.set_xlabel("seasonal amplitude (USD); 0 = plain mean reversion")
    axes[0, 0].set_ylabel("validation MAE relative to naive"); axes[0, 0].legend(fontsize=9)
    fig.suptitle(f"How much seasonal structure is needed before models win? (lookback {L}, bars = seed min/max)", y=1.03)
    fig.tight_layout(); fig.savefig(FIG / f"fig3_amplitude__lookback-{L}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    style()
    t0, rows = time.time(), []
    cache = {}
    for v in combos():
        key = (v["process"], v["type"], v["seed"], v["amp"])
        if key not in cache:
            cache = {key: panel(v)}      # keep only the current panel
        rows.append(run_variant(v, cache[key]))
        print(f"{variant_slug(v)}  [{time.time() - t0:.0f}s]", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results.csv", index=False)
    for typ in res["type"].unique():
        fig_examples(typ)
    for L in sorted(res.lookback.unique()):
        fig_hero(res, L, "val_rel")
        fig_hero(res, L, "cv_rel_mean", title_extra="CV in train, mean of 4 folds")
    if "seasonal" in set(res.process):
        fig_amplitude(res)
    s = res.groupby(["type", "lookback", "process", "amp", "model"])[["val_rel", "cv_rel_mean"]].agg(["mean", "std"]).round(3)
    print(s.to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
