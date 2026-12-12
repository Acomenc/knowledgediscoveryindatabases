"""Does a cross-market trend feature help aligned markets more than non-aligned ones?

Run from plots-erik/:  uv run python trend-feature/analyze.py [--set k=v1,v2]
Pipeline mirrors forecasting_algorithms_features.ipynb (lookback L prices -> next 4 weekly
price changes vs last price, one global model per variant), plus a trend feature.
trend_feature 'oracle_concurrent' uses FUTURE information and is NOT a real forecast.
"""
from __future__ import annotations

import sys
import time
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (TOTAL, alignment, calendar, changes, load, markets, out_dir,
                    reference, split_dates, sweep, variant_slug, wide)

GRID = {
    "type": ["conventional", "organic"],
    "model": ["ridge", "rf"],
    "lookback": [8, 24],
    "market_set": ["metros", "all"],
    "trend_feature": ["none", "origin_1", "origin_4", "totalus_origin", "oracle_concurrent"],
}
HORIZON = 4
N_FOLDS = 4
CV_START_FRAC = 0.6  # first CV test chunk starts at 60 % of the training calendar
RIDGE_ALPHA = 10.0   # on standardised features
RF_PARAMS = dict(n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=0, n_jobs=-1)
TERCILES = ["aligned", "middle", "non_aligned"]
FEATURES = ["origin_1", "origin_4", "totalus_origin", "oracle_concurrent"]
FEAT_LABEL = {"none": "none", "origin_1": "origin_1", "origin_4": "origin_4",
              "totalus_origin": "totalus_origin", "oracle_concurrent": "ORACLE (future info)"}
TC = {"aligned": "#0072B2", "middle": "#7f7f7f", "non_aligned": "#D55E00"}
FC = {"none": "#999999", "origin_1": "#009E73", "origin_4": "#56B4E9",
      "totalus_origin": "#E69F00", "oracle_concurrent": "#CC79A7"}
FIG = out_dir(__file__)
DF = load()
CAL = calendar(DF)
TRAIN_END, VAL_END = split_dates(DF)
TI, VI = CAL.get_loc(TRAIN_END), CAL.get_loc(VAL_END)


# ---------------------------------------------------------------- data ----
@lru_cache(None)
def alignment_groups(typ: str, mset: str) -> pd.DataFrame:
    """Alignment per market on TRAIN weeks only (log changes, loo_mean, pearson, lag 0)."""
    P = wide(DF, typ, market_set=mset).iloc[:TI]
    chg = changes(P, "log")
    a = alignment(chg, reference(chg, "loo_mean"), "pearson", 0)
    rank = a.rank(ascending=False, method="first")
    n = len(a)
    terc = pd.cut(rank, [0, n / 3, 2 * n / 3, n + 1], labels=TERCILES)
    return pd.DataFrame({"align": a, "tercile": terc.astype(str)})


@lru_cache(None)
def windows(typ: str, mset: str, L: int) -> dict:
    """All windows with finite prices and finite trend features (same set for all features)."""
    P = wide(DF, typ, market_set=mset)
    D = changes(P, "diff")
    REF = reference(D, "loo_mean")
    tot = DF[(DF["type"] == typ) & (DF["region"] == TOTAL)].set_index("Date")["AveragePrice"]
    tot = tot.reindex(CAL)
    if typ == "organic":  # constant placeholder 1.00 in organic TotalUS, 2015-07-05..2015-08-09 -> missing
        tot.loc["2015-07-05":"2015-08-09"] = np.nan
    TOT = tot.diff().to_numpy()
    rows = dict(X=[], y=[], o1=[], o4=[], tot=[], orc=[], market=[], first=[], last=[])
    for m in P.columns:
        p, r = P[m].to_numpy(float), REF[m].to_numpy(float)
        for j in range(L, len(p) - HORIZON + 1):
            o = j - 1
            x, y = p[j - L:j], p[j:j + HORIZON]
            o4, orc = r[o - 3:o + 1], r[j:j + HORIZON]
            tv = TOT[o]
            if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(o4).all()
                    and np.isfinite(orc).all() and np.isfinite(tv)):
                continue
            rows["X"].append(x); rows["y"].append(y); rows["o1"].append(o4[-1:]); rows["o4"].append(o4)
            rows["tot"].append([tv]); rows["orc"].append(orc)
            rows["market"].append(m); rows["first"].append(j); rows["last"].append(j + HORIZON - 1)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["feat"] = {"none": np.empty((len(out["X"]), 0)), "origin_1": out["o1"], "origin_4": out["o4"],
                   "totalus_origin": out["tot"], "oracle_concurrent": out["orc"]}
    return out


def folds(w: dict):
    """(name, train_mask, test_mask): validation first, then expanding-window CV inside train."""
    f, l = w["first"], w["last"]
    yield "val", l < TI, (f >= TI) & (l < VI)
    edges = np.linspace(CV_START_FRAC * TI, TI, N_FOLDS + 1).round().astype(int)
    for k in range(N_FOLDS):
        yield f"cv{k + 1}", l < edges[k], (f >= edges[k]) & (l < edges[k + 1])


def make_model(name: str):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    return RandomForestRegressor(**RF_PARAMS)


def run_variant(v: dict) -> list[dict]:
    w = windows(v["type"], v["market_set"], v["lookback"])
    Xf = np.hstack([w["X"], w["feat"][v["trend_feature"]]])
    last = w["X"][:, -1:]
    ychg = w["y"] - last
    out = []
    for name, tr, te in folds(w):
        model = make_model(v["model"]).fit(Xf[tr], ychg[tr])
        pred = model.predict(Xf[te])
        err = np.abs(ychg[te] - pred)
        nerr = np.abs(ychg[te])  # naive last-price forecast
        d = pd.DataFrame(err, columns=[f"mae{h}" for h in range(1, 5)])
        d[[f"naive{h}" for h in range(1, 5)]] = nerr
        d["market"] = w["market"][te]
        g = d.groupby("market").mean()
        g["n"] = d.groupby("market").size()
        for m, r in g.iterrows():
            out.append({**v, "eval": name, "market": m, **r.to_dict()})
    return out


# ------------------------------------------------------------ summaries ----
KEY = ["type", "model", "lookback", "market_set"]
VKEY = KEY + ["trend_feature"]


def agg(pm: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Window-weighted MAE (mean over horizons and per horizon) and naive MAE."""
    cols = [f"mae{h}" for h in range(1, 5)] + [f"naive{h}" for h in range(1, 5)]
    t = pm[cols].mul(pm["n"], axis=0)
    t[by] = pm[by]; t["n"] = pm["n"]
    s = t.groupby(by).sum()
    r = s[cols].div(s["n"], axis=0)
    r["mae"] = r[[f"mae{h}" for h in range(1, 5)]].mean(axis=1)
    r["naive"] = r[[f"naive{h}" for h in range(1, 5)]].mean(axis=1)
    r["n"] = s["n"]
    return r.reset_index()


def improvement(a: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Add % improvement of each trend_feature vs 'none' (same type/model/lookback/set/group)."""
    base = a[a["trend_feature"] == "none"].drop(columns="trend_feature")
    cols = ["mae"] + [f"mae{h}" for h in range(1, 5)]
    base = base[[c for c in by if c != "trend_feature"] + cols].rename(columns={c: c + "_none" for c in cols})
    m = a.merge(base, on=[c for c in by if c != "trend_feature"])
    for c in cols:
        m["impr" + c[3:]] = 100 * (1 - m[c] / m[c + "_none"])
    m["rel"] = m["mae"] / m["naive"]
    return m


def summarise(pm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    al = {k: alignment_groups(*k) for k in {(r.type, r.market_set) for r in pm[["type", "market_set"]].drop_duplicates().itertuples()}}
    pm = pm.copy()
    pm["tercile"] = [al[(t, s)].loc[m, "tercile"] for t, s, m in zip(pm["type"], pm["market_set"], pm["market"])]
    pm["align"] = [al[(t, s)].loc[m, "align"] for t, s, m in zip(pm["type"], pm["market_set"], pm["market"])]
    pm["phase"] = np.where(pm["eval"] == "val", "val", "cv")
    # per tercile x eval (val + each fold)
    te = improvement(agg(pm, VKEY + ["eval", "tercile"]), VKEY + ["eval", "tercile"])
    al_all = improvement(agg(pm.assign(tercile="all"), VKEY + ["eval", "tercile"]), VKEY + ["eval", "tercile"])
    te = pd.concat([te, al_all])
    # per market pooled over phase (cv = all folds pooled)
    pmk = improvement(agg(pm, VKEY + ["phase", "market"]), VKEY + ["phase", "market"])
    pmk["align"] = [al[(t, s)].loc[m, "align"] for t, s, m in zip(pmk["type"], pmk["market_set"], pmk["market"])]
    pmk["tercile"] = [al[(t, s)].loc[m, "tercile"] for t, s, m in zip(pmk["type"], pmk["market_set"], pmk["market"])]
    return te, pmk


def build_results(te: pd.DataFrame, pmk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in te.groupby(VKEY):
        r = dict(zip(VKEY, key))
        val, cv = g[g["eval"] == "val"].set_index("tercile"), g[g["eval"] != "val"]
        for t in TERCILES + ["all"]:
            r[f"val_rel_{t}"] = val.loc[t, "rel"]
            r[f"val_impr_{t}"] = val.loc[t, "impr"]
            c = cv[cv["tercile"] == t]
            r[f"cv_rel_{t}_mean"] = c["rel"].mean()
            r[f"cv_impr_{t}_mean"] = c["impr"].mean()
            r[f"cv_impr_{t}_std"] = c["impr"].std(ddof=1)
            if t != "all":
                for h in range(1, 5):
                    r[f"val_impr_h{h}_{t}"] = val.loc[t, f"impr{h}"]
                    r[f"cv_impr_h{h}_{t}"] = c[f"impr{h}"].mean()
        r["val_gap"] = r["val_impr_aligned"] - r["val_impr_non_aligned"]
        a = cv[cv["tercile"] == "aligned"].set_index("eval")["impr"]
        n_ = cv[cv["tercile"] == "non_aligned"].set_index("eval")["impr"]
        gap = a - n_
        r["cv_gap_mean"], r["cv_gap_std"], r["cv_gap_pos_folds"] = gap.mean(), gap.std(ddof=1), int((gap > 0).sum())
        for ph in ["val", "cv"]:
            mk = pmk[(pmk["phase"] == ph) & np.logical_and.reduce([pmk[k] == x for k, x in zip(VKEY, key)])]
            r[f"{ph}_spearman_align_vs_impr"] = spearmanr(mk["align"], mk["impr"])[0] if len(mk) > 3 and key[-1] != "none" else np.nan
            r[f"{ph}_slope_impr_per_align"] = np.polyfit(mk["align"], mk["impr"], 1)[0] if len(mk) > 3 and key[-1] != "none" else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- figures ----
def style():
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.grid": True, "grid.alpha": .3,
                         "axes.spines.top": False, "axes.spines.right": False})


def panels(res_keys):
    return [(t, m) for t in ["conventional", "organic"] for m in ["ridge", "rf"]]


def fig_bars(te, mset, L, phase):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), sharey=True)
    feats = ["none"] + FEATURES
    for ax, (typ, mod) in zip(axes, panels(None)):
        g = te[(te["type"] == typ) & (te["model"] == mod) & (te["market_set"] == mset) & (te["lookback"] == L)
               & (te["tercile"].isin(TERCILES))]
        g = g[g["eval"] == "val"] if phase == "val" else g[g["eval"] != "val"]
        if g.empty:
            continue
        for i, f in enumerate(feats):
            for k, t in enumerate(TERCILES):
                s = g[(g["trend_feature"] == f) & (g["tercile"] == t)]["rel"]
                mean, sd = s.mean(), (s.std(ddof=1) if phase == "cv" else 0)
                ax.bar(k + (i - 2) * 0.16, mean, 0.15, color=FC[f], yerr=sd if phase == "cv" else None,
                       capsize=2, hatch="//" if f == "oracle_concurrent" else None, edgecolor="white" if f != "oracle_concurrent" else "k",
                       label=FEAT_LABEL[f] if k == 0 else None)
        ax.axhline(1, color="k", lw=1, ls="--")
        ax.set_xticks(range(3)); ax.set_xticklabels(["aligned\n(top third)", "middle", "non-aligned\n(bottom third)"])
        ax.set_title(f"{typ}, {mod}")
    axes[0].set_ylabel("relative MAE = model / naive (1 = naive)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    ph = "validation" if phase == "val" else f"CV in train, mean ± sd over {N_FOLDS} folds"
    fig.suptitle(f"Relative MAE by alignment tercile and trend feature — {ph} — lookback {L}, {mset} (oracle = future info, not a real forecast)", y=1.02)
    fig.tight_layout(); fig.savefig(FIG / f"fig1_bars_{phase}__set-{mset}__lookback-{L}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_scatter(pmk, mset, L, phase):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, (typ, mod) in zip(axes.flat, panels(None)):
        for f, mk in [("origin_1", "o"), ("oracle_concurrent", "^")]:
            g = pmk[(pmk["type"] == typ) & (pmk["model"] == mod) & (pmk["market_set"] == mset) & (pmk["lookback"] == L)
                    & (pmk["phase"] == phase) & (pmk["trend_feature"] == f)]
            if g.empty:
                continue
            ax.scatter(g["align"], g["impr"], marker=mk, color=FC[f], alpha=.8, s=36, label=FEAT_LABEL[f])
            b, a0 = np.polyfit(g["align"], g["impr"], 1)
            xs = np.linspace(g["align"].min(), g["align"].max(), 10)
            rho = spearmanr(g["align"], g["impr"])[0]
            ax.plot(xs, a0 + b * xs, color=FC[f], lw=2, label=f"fit (Spearman {rho:+.2f})")
            if f == "oracle_concurrent":
                ext = pd.concat([g.nlargest(2, "impr"), g.nsmallest(1, "impr")])
                for _, r in ext.iterrows():
                    ax.annotate(r["market"], (r["align"], r["impr"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="k", lw=.8)
        ax.set_title(f"{typ}, {mod}"); ax.set_ylabel("MAE improvement vs no feature (%)")
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("alignment score (train Pearson r of market vs mean of others, log changes)")
    ph = "validation" if phase == "val" else "CV in train, folds pooled"
    fig.suptitle(f"Per-market alignment vs gain from trend feature — {ph} — lookback {L}, {mset}", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / f"fig2_scatter_{phase}__set-{mset}__lookback-{L}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_horizon(te, mset, L):
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.5), sharex=True)
    for i, typ in enumerate(["conventional", "organic"]):
        for j, (mod, f) in enumerate([(m, f) for m in ["ridge", "rf"] for f in ["origin_1", "oracle_concurrent"]]):
            ax = axes[i, j]
            g = te[(te["type"] == typ) & (te["model"] == mod) & (te["market_set"] == mset) & (te["lookback"] == L)
                   & (te["trend_feature"] == f) & (te["tercile"].isin(TERCILES))]
            for t in TERCILES:
                s = g[g["tercile"] == t]
                v = s[s["eval"] == "val"]
                c = s[s["eval"] != "val"]
                if v.empty:
                    continue
                ax.plot(range(1, 5), [v[f"impr{h}"].iloc[0] for h in range(1, 5)], "o-", color=TC[t], label=f"{t} (val)")
                ax.plot(range(1, 5), [c[f"impr{h}"].mean() for h in range(1, 5)], "s--", color=TC[t], alpha=.7, label=f"{t} (CV mean)")
            ax.axhline(0, color="k", lw=.8)
            ax.set_title(f"{typ}, {mod}, {FEAT_LABEL[f]}", fontsize=10)
            ax.set_xticks(range(1, 5))
            if i == 1: ax.set_xlabel("forecast horizon (weeks)")
            if j == 0: ax.set_ylabel("MAE improvement vs no feature (%)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Improvement by horizon and alignment tercile — lookback {L}, {mset}", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / f"fig3_horizon__set-{mset}__lookback-{L}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_heat(res):
    res = res.copy()
    res["row"] = res["type"].str[:4] + " | " + res["model"] + " | L" + res["lookback"].astype(str) + " | " + res["market_set"]
    order = res.drop_duplicates("row").sort_values(["type", "model", "lookback", "market_set"])["row"].tolist()
    for phase in ["val", "cv"]:
        fig, axes = plt.subplots(1, 4, figsize=(20, 0.42 * len(order) + 2.6), sharey=True)
        for ax, f in zip(axes, FEATURES):
            g = res[res["trend_feature"] == f].set_index("row").reindex(order)
            if phase == "val":
                M = g[[f"val_impr_{t}" for t in TERCILES]].to_numpy()
                S = None
            else:
                M = g[[f"cv_impr_{t}_mean" for t in TERCILES]].to_numpy()
                S = g[[f"cv_impr_{t}_std" for t in TERCILES]].to_numpy()
            lim = max(np.nanpercentile(np.abs(M), 98), 1e-6)
            im = ax.imshow(M, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
            for a in range(M.shape[0]):
                for b in range(3):
                    if np.isnan(M[a, b]): continue
                    txt = f"{M[a, b]:.1f}" if S is None else f"{M[a, b]:.1f}\n±{S[a, b]:.1f}"
                    ax.text(b, a, txt, ha="center", va="center", fontsize=6.5 if S is not None else 8)
            ax.set_xticks(range(3)); ax.set_xticklabels(["aligned", "middle", "non-al."])
            ax.set_title(FEAT_LABEL[f], fontsize=11, color="#CC79A7" if f == "oracle_concurrent" else "k")
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=.06, pad=.02, label="MAE gain (%)")
        axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order, fontsize=8)
        ph = "validation" if phase == "val" else f"CV in train: mean over {N_FOLDS} folds, ±sd below"
        fig.suptitle(f"Robustness: MAE improvement (%) from trend feature by alignment tercile — {ph}\n(blue = better than no feature; oracle uses future information)")
        fig.tight_layout(); fig.savefig(FIG / f"fig4_heatmap_{phase}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_gap(res):
    res = res.copy()
    res["row"] = res["type"].str[:4] + " | " + res["model"] + " | L" + res["lookback"].astype(str) + " | " + res["market_set"]
    order = res.drop_duplicates("row").sort_values(["type", "model", "lookback", "market_set"])["row"].tolist()
    fig, axes = plt.subplots(1, 4, figsize=(19, 0.38 * len(order) + 2.4), sharey=True)
    for ax, f in zip(axes, FEATURES):
        g = res[res["trend_feature"] == f].set_index("row").reindex(order)
        y = np.arange(len(order))
        ax.errorbar(g["cv_gap_mean"], y, xerr=g["cv_gap_std"], fmt="o", color=FC[f], capsize=3, label="CV mean ± sd")
        ax.scatter(g["val_gap"], y, marker="x", color="k", s=40, label="validation", zorder=3)
        ax.axvline(0, color="k", lw=.8)
        ax.set_title(FEAT_LABEL[f], fontsize=11); ax.set_xlabel("gain aligned minus gain non-aligned (pct points)")
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order, fontsize=8); axes[0].invert_yaxis()
    axes[0].legend(fontsize=8)
    fig.suptitle("Does the trend feature help aligned markets more? Gap > 0 = yes (oracle uses future information)")
    fig.tight_layout(); fig.savefig(FIG / "fig5_gap_aligned_minus_nonaligned.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    style()
    t0 = time.time()
    recs = []
    for v in sweep(GRID):
        recs += run_variant(v)
        print(f"{variant_slug(v)}  [{time.time() - t0:.0f}s]", flush=True)
    pm = pd.DataFrame(recs)
    pm.to_csv(HERE / "per_market.csv", index=False)
    te, pmk = summarise(pm)
    res = build_results(te, pmk)
    res.to_csv(HERE / "results.csv", index=False)
    te.to_csv(HERE / "per_tercile_eval.csv", index=False)
    for mset in sorted(pm["market_set"].unique()):
        for L in sorted(pm["lookback"].unique()):
            for ph in ["val", "cv"]:
                fig_bars(te, mset, L, ph)
                fig_scatter(pmk, mset, L, ph)
            fig_horizon(te, mset, L)
    if (te["trend_feature"] == "none").any():
        fig_heat(res); fig_gap(res)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
