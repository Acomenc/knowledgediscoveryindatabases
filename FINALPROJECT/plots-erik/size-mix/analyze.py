"""size-mix: how stable is the mix of avocado sizes, and what changes it?

Run from plots-erik/:  uv run python size-mix/analyze.py [--set type=organic ...]

Statistics use only weeks before the test period (train + validation); time
plots show the whole series with the split shaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr

from common import (MACRO, TOTAL, changes, load, markets, out_dir, split_dates,
                    sweep, variant_slug, wide)

GRID = {
    "type": ["conventional", "organic"],
    "share_base": ["plu_sum", "total_volume"],
    "market_set": ["metros", "macro"],
    "price_control": ["raw", "within"],
    "season_unit": ["month", "weekofyear"],
}
MIN_PLU = 1000  # minimum small+large+xlarge units per market-week, else the share is undefined
SIZES = ["small", "large", "xlarge"]
COL = {"small": "#E69F00", "large": "#0072B2", "xlarge": "#009E73", "bagged": "#999999"}
LAGS = list(range(-4, 5))
HERE = Path(__file__).resolve().parent
FIG = out_dir(__file__)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 100})

df = load()
TRAIN_END, VAL_END = split_dates(df)  # first validation week, first test week
END = df["Date"].max()


def shade(ax, label=True):
    ax.axvspan(TRAIN_END, VAL_END, color="#E69F00", alpha=0.13, lw=0)
    ax.axvspan(VAL_END, END, color="#666666", alpha=0.18, lw=0)
    if label:
        top = ax.get_ylim()[1]
        ax.text(df["Date"].min(), top, " train", va="top", fontsize=8, color="#444")
        ax.text(TRAIN_END, top, " val", va="top", fontsize=8, color="#444")
        ax.text(VAL_END, top, " test", va="top", fontsize=8, color="#444")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ data prep
def shares(W: dict, base: str) -> dict:
    """W holds small/large/xlarge/TotalVolume/TotalBags (Series or Date x market)."""
    plu = W["small"] + W["large"] + W["xlarge"]
    valid = plu >= MIN_PLU
    den = plu if base == "plu_sum" else W["TotalVolume"]
    S = {k: (W[k] / den * 100).where(valid) for k in SIZES}
    if base == "total_volume":
        S["bagged"] = (W["TotalBags"] / den * 100).where(valid)
    return S


_cache_mats: dict = {}


def mats(typ, base, mset):
    key = (typ, base, mset)
    if key not in _cache_mats:
        cols = SIZES + ["TotalVolume", "TotalBags", "AveragePrice"]
        W = {c: wide(df, typ, c, mset) for c in cols}
        S = shares(W, base)
        P = W["AveragePrice"].where(shares(W, "plu_sum")["small"].notna())
        _cache_mats[key] = (S, P)
    return _cache_mats[key]


def national(typ, base):
    sub = df[(df["type"] == typ) & (df["region"] == TOTAL)].set_index("Date")
    return pd.DataFrame(shares({c: sub[c] for c in SIZES + ["TotalVolume", "TotalBags"]}, base))


def to_long(S, P, season_unit, window=True):
    parts = {k: m.unstack() for k, m in S.items()}
    parts["price"] = P.unstack()
    long = pd.DataFrame(parts)
    long.index.names = ["market", "Date"]
    long = long.dropna().reset_index()
    if window:
        long = long[long["Date"] < VAL_END]
    long["season"] = (long["Date"].dt.month if season_unit == "month"
                      else long["Date"].dt.isocalendar().week.clip(upper=52).astype(int))
    long["t"] = (long["Date"] - df["Date"].min()).dt.days / 365.25
    return long.reset_index(drop=True)


# ------------------------------------------------------------------ statistics
def r2_fit(y, Xs):
    X = np.column_stack([np.ones(len(y))] + Xs)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    return 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))


def decomposition(long, target):
    y = long[target].to_numpy(float)
    dm = pd.get_dummies(long["market"]).to_numpy(float)
    ds = pd.get_dummies(long["season"], drop_first=True).to_numpy(float)
    p = long["price"].to_numpy(float)
    pw = (long["price"] - long.groupby("market")["price"].transform("mean")).to_numpy(float)
    t = long["t"].to_numpy(float)
    blocks = {"market": dm, "season": ds, "price": p, "trend": t}
    full = r2_fit(y, list(blocks.values()))
    out = {"full": full}
    for name, b in blocks.items():
        rest = [v for k, v in blocks.items() if k != name]
        out[f"{name}_last"] = full - r2_fit(y, rest)
        out[f"{name}_solo"] = r2_fit(y, [b])
    out["price_solo_raw"] = out["price_solo"]
    out["price_solo_within"] = r2_fit(y, [pw])
    return out


def price_corrs(long, target):
    pooled = long[target].corr(long["price"])
    mm = long.groupby("market")[[target, "price"]].mean()
    between = mm[target].corr(mm["price"])
    dev = long[[target, "price"]] - long.groupby("market")[[target, "price"]].transform("mean")
    within = dev[target].corr(dev["price"])
    per_mkt = long.groupby("market").apply(lambda g: g[target].corr(g["price"]),
                                           include_groups=False)
    return dict(pooled=pooled, between=between, within=within,
                within_median_market=per_mkt.median(),
                within_pos_frac=(per_mkt > 0).mean())


def seasonal_profile(long, target):
    d = long[target] - long.groupby("market")[target].transform("mean")
    g = pd.DataFrame({"d": d, "market": long["market"], "year": long["Date"].dt.year,
                      "season": long["season"]}).groupby(["market", "year", "season"])["d"].mean()
    g = g.reset_index()
    prof = g.groupby("season")["d"].agg(mean="mean", lo=lambda x: x.quantile(.1),
                                        hi=lambda x: x.quantile(.9))
    by_year = g.groupby(["year", "season"])["d"].mean().unstack(0)
    return prof, by_year


def core(typ, base, mset, season_unit):
    S, P = mats(typ, base, mset)
    long = to_long(S, P, season_unit)
    comps = list(S)
    res = {"n_obs": len(long), "n_markets": long["market"].nunique(),
           "valid_frac": float(np.mean([S["small"].notna().mean().mean()]))}
    mid = long["Date"].min() + (long["Date"].max() - long["Date"].min()) / 2
    mm = long.groupby("market")[comps].mean()
    h1 = long[long["Date"] < mid].groupby("market")[comps].mean()
    h2 = long[long["Date"] >= mid].groupby("market")[comps].mean()
    within_sd = long.groupby("market")[comps].std().mean()
    for c in comps:
        res[f"mean_{c}"] = long[c].mean()
        res[f"sd_between_{c}"] = mm[c].std()
        res[f"sd_within_{c}"] = within_sd[c]
        j = h1[c].index.intersection(h2[c].index)
        res[f"fingerprint_rho_{c}"] = spearmanr(h1.loc[j, c], h2.loc[j, c])[0]
    nat = national(typ, base).loc[lambda d: d.index < VAL_END]
    tt = (nat.index - df["Date"].min()).days / 365.25
    for c in comps:
        res[f"nat_trend_pp_yr_{c}"] = np.polyfit(tt, nat[c].fillna(nat[c].mean()), 1)[0]
        res[f"nat_range_pp_{c}"] = nat[c].max() - nat[c].min()
    targets = ["small", "large"] + (["xlarge"] if typ == "conventional" else []) \
        + (["bagged"] if base == "total_volume" else [])
    dec, cor, prof = {}, {}, {}
    for tg in targets:
        dec[tg] = decomposition(long, tg)
        cor[tg] = price_corrs(long, tg)
        prof[tg] = seasonal_profile(long, tg)
        for k, v in dec[tg].items():
            res[f"{tg}_R2_{k}"] = v
        for k, v in cor[tg].items():
            res[f"{tg}_r_{k}"] = v
        pr, by = prof[tg]
        res[f"{tg}_season_amp_pp"] = pr["mean"].max() - pr["mean"].min()
        res[f"{tg}_season_band_pp"] = (pr["hi"] - pr["lo"]).mean()
        res[f"{tg}_season_yoy_corr"] = np.nanmean(
            np.corrcoef(by.dropna().to_numpy().T)[np.triu_indices(by.shape[1], 1)])
    return dict(res=res, long=long, mm=mm, h1=h1, h2=h2, dec=dec, cor=cor, prof=prof, S=S, P=P)


_core_cache: dict = {}


def get_core(typ, base, mset, su):
    k = (typ, base, mset, su)
    if k not in _core_cache:
        _core_cache[k] = core(*k)
    return _core_cache[k]


# ------------------------------------------------------------------ time series stats
def dlog(m):
    return np.log(m.where(m > 0)).diff() * 100


def ts_stats(typ, mset):
    """Volume-change relations between sizes and with price."""
    vols = {k: wide(df, typ, k, mset) for k in SIZES}
    P = wide(df, typ, "AveragePrice", mset)
    nat = df[(df["type"] == typ) & (df["region"] == TOTAL)].set_index("Date")
    nat_v = {k: nat[k] for k in SIZES}
    nat_p = nat["AveragePrice"]
    dv = {k: dlog(v) for k, v in vols.items()}
    dp = changes(P, "log")
    ndv = {k: dlog(v.to_frame())[k] for k, v in nat_v.items()}
    ndp = np.log(nat_p).diff() * 100
    pre = lambda x: x[x.index < VAL_END]
    out = {"rolling": {}, "ccf": {}, "ccf_nat": {}, "res": {}}
    for k in SIZES:
        good = (pre(vols[k]) > 0).mean() > 0.8  # markets with usable series for this size
        cc = {}
        for m in vols[k].columns[good.reindex(vols[k].columns).fillna(False)]:
            cc[m] = [pre(dv[k][m]).corr(pre(dp[m].shift(-L))) for L in LAGS]
        out["ccf"][k] = pd.DataFrame(cc, index=LAGS)
        out["ccf_nat"][k] = pd.Series([pre(ndv[k]).corr(pre(ndp.shift(-L))) for L in LAGS], index=LAGS)
    pairs = [("small", "large"), ("small", "xlarge"), ("large", "xlarge")]
    for a, b in pairs:
        out["rolling"][(a, b, "nat")] = ndv[a].rolling(26, min_periods=20).corr(ndv[b])
        good = [m for m in vols[a].columns if (pre(vols[a][m]) > 0).mean() > .8
                and (pre(vols[b][m]) > 0).mean() > .8]
        r = pd.DataFrame({m: dv[a][m].rolling(26, min_periods=20).corr(dv[b][m]) for m in good})
        out["rolling"][(a, b, "med")] = r.median(axis=1) if len(good) else pd.Series(dtype=float)
        out["res"][f"dvcorr_{a}_{b}_nat"] = pre(ndv[a]).corr(pre(ndv[b]))
        out["res"][f"dvcorr_{a}_{b}_median_mkt"] = np.nanmedian(
            [pre(dv[a][m]).corr(pre(dv[b][m])) for m in good]) if good else np.nan
    for k in SIZES:
        c = out["ccf"][k]
        out["res"][f"ccf_lag0_{k}_median_mkt"] = c.loc[0].median()
        out["res"][f"ccf_lag0_{k}_nat"] = out["ccf_nat"][k].loc[0]
        out["res"][f"ccf_peaklag_{k}_median_mkt"] = int(c.median(axis=1).abs().idxmax())
        out["res"][f"ccf_lead_mean_{k}_median_mkt"] = c.loc[1:4].median(axis=1).mean()  # volume leads price
        out["res"][f"ccf_lag_mean_{k}_median_mkt"] = c.loc[-4:-1].median(axis=1).mean()  # price leads volume
        t = (nat.index[nat.index < VAL_END] - df["Date"].min()).days / 365.25
        y = np.log(nat_v[k][nat.index < VAL_END].clip(lower=1))
        out["res"][f"vol_trend_pct_yr_{k}_nat"] = (np.exp(np.polyfit(t, y, 1)[0]) - 1) * 100
    return out


_ts_cache: dict = {}


def get_ts(typ, mset):
    if (typ, mset) not in _ts_cache:
        _ts_cache[(typ, mset)] = ts_stats(typ, mset)
    return _ts_cache[(typ, mset)]


# ------------------------------------------------------------------ figures
def fig_time(typ, base):
    nat = national(typ, base)
    comps = list(nat.columns)
    _, _ = None, None
    macroS = {}
    for m in MACRO:
        sub = df[(df["type"] == typ) & (df["region"] == m)].set_index("Date")
        macroS[m] = pd.DataFrame(shares({c: sub[c] for c in SIZES + ["TotalVolume", "TotalBags"]}, base))
    fig = plt.figure(figsize=(16, 10.5))
    gs = GridSpec(3, 4, height_ratios=[1.7, 1, 1], hspace=0.4, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])

    def area(a, d, small=False):
        d = d.rolling(4, min_periods=1).mean().fillna(0)
        a.stackplot(d.index, *[d[c] for c in comps], colors=[COL[c] for c in comps],
                    labels=comps, alpha=0.9)
        a.set_ylim(0, 100)
        a.set_xlim(d.index.min(), d.index.max())

    area(ax, nat)
    shade(ax)
    ax.set_ylabel("share of " + ("small+large+xlarge" if base == "plu_sum" else "total volume") + " (%)")
    ax.set_xlabel("week")
    ax.set_title(f"{typ}: national (TotalUS) size mix over time, {base}, 4-week mean; "
                 "shaded = validation (orange) and test (grey)")
    ax.legend(loc="center right", ncol=len(comps), frameon=True)
    for i, m in enumerate(MACRO):
        a = fig.add_subplot(gs[1 + i // 4, i % 4])
        area(a, macroS[m])
        shade(a, label=False)
        a.set_title(m, fontsize=11)
        a.grid(False)
        a.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%y"))
        if i % 4:
            a.set_yticklabels([])
        else:
            a.set_ylabel("share (%)")
        if i >= 4:
            a.set_xlabel("year")
    save(fig, f"01_time__{variant_slug({'type': typ, 'share_base': base})}")


def fig_region(typ, base, mset):
    c = get_core(typ, base, mset, "month")
    mm, comps = c["mm"].sort_values("small", ascending=False), list(c["mm"].columns)
    n = len(mm)
    h = max(4.5, 0.25 * n + 1.5)
    fig, axs = plt.subplots(1, 3, figsize=(17, h + 0.5), gridspec_kw={"width_ratios": [1.3, 1, 1.1]})
    ax = axs[0]
    z = (mm - mm.mean()) / mm.std()
    ax.imshow(z.to_numpy(), aspect="auto", cmap="viridis", vmin=-2.5, vmax=2.5)
    for i in range(n):
        for j, cc in enumerate(comps):
            ax.text(j, i, f"{mm.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="black" if z.iloc[i, j] > 0.3 else "white")
    ax.set_xticks(range(len(comps)), comps)
    ax.set_yticks(range(n), mm.index, fontsize=8 if n > 20 else 11)
    ax.grid(False)
    ax.set_title("mean share (%) per market, sorted by small\n(colour = z-score within column)")
    ax = axs[1]
    h1, h2 = c["h1"], c["h2"]
    j = h1.index.intersection(h2.index)
    for cc in comps:
        ax.scatter(h1.loc[j, cc], h2.loc[j, cc], s=28, color=COL[cc], label=cc, alpha=0.85)
    lim = [0, max(h1.max().max(), h2.max().max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("mean share, first half of window (%)")
    ax.set_ylabel("mean share, second half (%)")
    rho = c["res"][f"fingerprint_rho_small"]
    ax.set_title(f"market fingerprint stable? Spearman rho (small) = {rho:.2f}")
    ax.legend(fontsize=9)
    ax = axs[2]
    x = np.arange(len(comps))
    ax.bar(x - 0.2, [c["res"][f"sd_between_{k}"] for k in comps], 0.4, color="#444", label="between markets")
    ax.bar(x + 0.2, [c["res"][f"sd_within_{k}"] for k in comps], 0.4, color="#CC79A7",
           label="within market over time")
    ax.set_xticks(x, comps)
    ax.set_ylabel("standard deviation of share (pp)")
    ax.set_title("spread: between-market vs over-time")
    ax.legend()
    fig.suptitle(f"{typ}, {base}, {mset} markets (weeks before test period)", y=1.0, fontsize=13)
    fig.tight_layout()
    save(fig, f"02_region__{variant_slug({'type': typ, 'share_base': base, 'market_set': mset})}")


def fig_season(typ, su):
    c = get_core(typ, "plu_sum", "metros", su)
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, k in zip(axs, ["small", "large", "xlarge"]):
        pr, by = c["prof"][k] if k in c["prof"] else (None, None)
        if pr is None:  # organic xlarge: not modelled in decomposition; compute on demand
            pr, by = seasonal_profile(c["long"], k)
        for yr in by.columns:
            ax.plot(by.index, by[yr], color="#888", lw=0.8, alpha=0.7)
            ax.text(by.index[-1], by[yr].iloc[-1], f" {yr}", fontsize=8, color="#666", va="center")
        ax.fill_between(pr.index, pr["lo"], pr["hi"], color=COL[k], alpha=0.2, label="10-90 % of market-years")
        ax.plot(pr.index, pr["mean"], color=COL[k], lw=2.5, label="mean over markets and years")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{k}")
        ax.set_xlabel("month" if su == "month" else "ISO week of year")
        ax.set_ylabel("share minus market mean (pp)")
    axs[0].legend(fontsize=9)
    fig.suptitle(f"{typ}: seasonal profile of size shares (share of small+large+xlarge, 42 metros; "
                 "grey lines = single years)")
    fig.tight_layout()
    save(fig, f"03_season__{variant_slug({'type': typ, 'season_unit': su})}")


def fig_price(typ, base):
    c = get_core(typ, base, "metros", "month")
    long = c["long"]
    tg = ["small", "large"]
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    pm = long.groupby("market")[["price"] + tg].mean()
    for i, k in enumerate(tg):
        ax = axs[i, 0]
        ax.scatter(long["price"], long[k], s=6, color=COL[k], alpha=0.18, label="market-weeks")
        ax.scatter(pm["price"], pm[k], s=45, color="k", marker="D", label="market means")
        for x, y in ((long["price"], long[k]), (pm["price"], pm[k])):
            b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 2)
            ax.plot(xs, np.polyval(b, xs), lw=2, color="k" if x is pm["price"] else "#D55E00")
        r = c["cor"][k]
        ax.set_title(f"{k}, RAW: pooled r = {r['pooled']:.2f}, between markets r = {r['between']:.2f}")
        ax.set_xlabel("AveragePrice (USD)")
        ax.set_ylabel(f"{k} share (%)")
        ax.legend(fontsize=9, loc="best")
        ax = axs[i, 1]
        dx = long["price"] - long.groupby("market")["price"].transform("mean")
        dy = long[k] - long.groupby("market")[k].transform("mean")
        ax.scatter(dx, dy, s=6, color=COL[k], alpha=0.18)
        b = np.polyfit(dx, dy, 1)
        xs = np.linspace(dx.min(), dx.max(), 2)
        ax.plot(xs, np.polyval(b, xs), lw=2, color="#D55E00")
        ax.axhline(0, color="k", lw=.6)
        ax.axvline(0, color="k", lw=.6)
        ax.set_title(f"{k}, WITHIN market (demeaned): r = {r['within']:.2f}; "
                     f"{r['within_pos_frac']*100:.0f}% of markets r>0")
        ax.set_xlabel("price minus market mean (USD)")
        ax.set_ylabel(f"{k} share minus market mean (pp)")
    fig.suptitle(f"{typ}, {base}: size share vs price, raw (left) vs within-market (right), "
                 "42 metros, weeks before test", y=1.0)
    fig.tight_layout()
    save(fig, f"04_price__{variant_slug({'type': typ, 'share_base': base})}")


def fig_decomp(typ, base):
    fig, axs = plt.subplots(2, 2, figsize=(16, 9.5), sharey=True)
    groups = ["market", "season", "price (raw)", "price (within)", "trend"]
    for ax, (mset, su) in zip(axs.ravel(), [(m, s) for m in ["metros", "macro"]
                                            for s in ["month", "weekofyear"]]):
        c = get_core(typ, base, mset, su)["dec"]
        x = np.arange(len(groups))
        for off, (tg, kind, hatch) in zip([-0.3, -0.1, 0.1, 0.3],
                                         [("small", "solo", ""), ("small", "last", "//"),
                                          ("large", "solo", ""), ("large", "last", "//")]):
            d = c[tg]
            vals = [d["market_" + kind], d["season_" + kind],
                    d["price_solo_raw"] if kind == "solo" else d["price_last"],
                    d["price_solo_within"] if kind == "solo" else d["price_last"],
                    d["trend_" + kind]]
            ax.bar(x + off, np.array(vals) * 100, 0.2, color=COL[tg], hatch=hatch, edgecolor="white" if not hatch else "k",
                   label=f"{tg} {'alone' if kind == 'solo' else 'added last'}", lw=0.5)
        ax.set_xticks(x, groups)
        ax.set_title(f"{mset} markets, season = {su}; full-model R2 small {c['small']['full']*100:.0f}%, "
                     f"large {c['large']['full']*100:.0f}%", fontsize=11)
        ax.set_ylabel("R2 (% of variance)")
    axs[0, 0].legend(fontsize=9, ncol=2)
    fig.suptitle(f"{typ}, {base}: what explains the size mix? Solid = factor alone, hatched = unique "
                 "contribution when added last (OLS, weeks before test)")
    fig.tight_layout()
    save(fig, f"05_decomposition__{variant_slug({'type': typ, 'share_base': base})}")


def fig_series(typ):
    regs = [TOTAL, "California", "Northeast", "SouthCentral"]
    fig, axs = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
    for ax, reg in zip(axs.ravel(), regs):
        sub = df[(df["type"] == typ) & (df["region"] == reg)].set_index("Date")
        for k in SIZES:
            v = sub[k].rolling(4, min_periods=1).mean()
            base_ = v.iloc[:13].mean()
            if base_ <= 0:
                continue
            idx = (v / base_ * 100).where(v > 0)
            ax.plot(idx.index, idx, color=COL[k], lw=2, label=k)
        v = sub["TotalBags"].rolling(4, min_periods=1).mean()
        ax.plot(v.index, v / v.iloc[:13].mean() * 100, color=COL["bagged"], lw=2, ls="--", label="bags")
        ax.set_yscale("log")
        ax.axhline(100, color="k", lw=0.6)
        ax.set_title(reg)
        ax.set_ylabel("volume index (first 13 weeks = 100, log)")
        shade(ax, label=False)
    for ax in axs[1]:
        ax.set_xlabel("week")
    axs[0, 0].legend(ncol=4, fontsize=9)
    fig.suptitle(f"{typ}: weekly volume per size, 4-week mean, indexed (do sizes trend differently?)")
    fig.tight_layout()
    save(fig, f"06a_size_series__{variant_slug({'type': typ})}")


def fig_ts(typ, mset):
    s = get_ts(typ, mset)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    ax = axs[0]
    cmap = {("small", "large"): "#D55E00", ("small", "xlarge"): "#CC79A7", ("large", "xlarge"): "#56B4E9"}
    for (a, b), col in cmap.items():
        r = s["rolling"][(a, b, "nat")]
        ax.plot(r.index, r, color=col, lw=1.8, label=f"{a} vs {b}")
    ax.axhline(0, color="k", lw=.6)
    ax.set_ylim(-1, 1)
    shade(ax)
    ax.set_title("26-week rolling corr. of weekly log volume changes, TotalUS")
    ax.set_ylabel("correlation")
    ax.set_xlabel("week")
    ax.legend(fontsize=9, loc="lower left")
    ax = axs[1]
    for (a, b), col in cmap.items():
        r = s["rolling"][(a, b, "med")]
        if len(r):
            ax.plot(r.index, r, color=col, lw=1.8, label=f"{a} vs {b}")
    ax.axhline(0, color="k", lw=.6)
    ax.set_ylim(-1, 1)
    shade(ax)
    ax.set_title(f"same, median across {mset} markets")
    ax.set_xlabel("week")
    ax.legend(fontsize=9, loc="lower left")
    ax = axs[2]
    for k in SIZES:
        c = s["ccf"][k]
        if c.shape[1] == 0:
            continue
        med = c.median(axis=1)
        ax.plot(c.index, med, "-o", color=COL[k], lw=2, label=f"{k} (median of {c.shape[1]} markets)")
        ax.fill_between(c.index, c.quantile(.25, axis=1), c.quantile(.75, axis=1), color=COL[k], alpha=0.15)
        ax.plot(c.index, s["ccf_nat"][k], ":", color=COL[k], lw=2)
    ax.axhline(0, color="k", lw=.6)
    ax.axvline(0, color="k", lw=.6)
    ax.set_xlabel("lag L (weeks):  corr(volume change at t, price change at t+L); L>0 = volume leads")
    ax.set_ylabel("correlation")
    ax.set_title("size volume change vs price change (dotted = TotalUS, band = IQR)")
    ax.legend(fontsize=8)
    for a in axs[:2]:
        a.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    fig.suptitle(f"{typ}, {mset}: do size series move together, and does supply lead price?", y=1.02)
    fig.tight_layout()
    save(fig, f"06b_size_comovement__{variant_slug({'type': typ, 'market_set': mset})}")


# ------------------------------------------------------------------ main loop
rows, seen = [], set()
for v in sweep(GRID):
    c = get_core(v["type"], v["share_base"], v["market_set"], v["season_unit"])
    row = dict(v)
    row.update(c["res"])
    for tg, d in c["dec"].items():
        row[f"{tg}_R2_price_solo_variant"] = d["price_solo_within" if v["price_control"] == "within" else "price_solo_raw"]
        row[f"{tg}_r_price_headline"] = c["cor"][tg]["within" if v["price_control"] == "within" else "pooled"]
    row.update(get_ts(v["type"], v["market_set"])["res"])
    rows.append(row)
    jobs = [("01", fig_time, (v["type"], v["share_base"])),
            ("02", fig_region, (v["type"], v["share_base"], v["market_set"])),
            ("03", fig_season, (v["type"], v["season_unit"])),
            ("04", fig_price, (v["type"], v["share_base"])),
            ("05", fig_decomp, (v["type"], v["share_base"])),
            ("06a", fig_series, (v["type"],)),
            ("06b", fig_ts, (v["type"], v["market_set"]))]
    for tag, fn, args in jobs:
        if (tag, args) not in seen:
            seen.add((tag, args))
            fn(*args)
    print("done", variant_slug(v), flush=True)

res = pd.DataFrame(rows)
res.to_csv(HERE / "results.csv", index=False)

# ------------------------------------------------------------------ robustness figures
cores = [(t, b, m, s) for t in GRID["type"] for b in GRID["share_base"]
         for m in GRID["market_set"] for s in GRID["season_unit"]
         if (res["type"].eq(t) & res["share_base"].eq(b) & res["market_set"].eq(m)
             & res["season_unit"].eq(s)).any()]


def lab(k, season=True):
    t, b, m, s = k
    return f"{t[:4]} | {'plu' if b == 'plu_sum' else 'vol'} | {m}" + (f" | {s[:5]}" if season else "")


def heat(ax, M, rows_, cols, fmt="{:.0f}", cmap="viridis", vmin=None, vmax=None, norm_cols=False):
    A = M.copy()
    Z = (A - np.nanmean(A, 0)) / (np.nanstd(A, 0) + 1e-9) if norm_cols else A
    im = ax.imshow(Z, aspect="auto", cmap=cmap, vmin=vmin if not norm_cols else -2,
                   vmax=vmax if not norm_cols else 2)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isfinite(A[i, j]):
                zz = Z[i, j]
                dark = (zz - (vmin if vmin is not None else -2)) / ((vmax if vmax is not None else 2) -
                                                                  (vmin if vmin is not None else -2)) < 0.45
                ax.text(j, i, fmt.format(A[i, j]), ha="center", va="center", fontsize=8.5,
                        color="white" if cmap == "viridis" and dark else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows_)), rows_)
    ax.grid(False)
    return im


def get(k, col):
    r = res[(res["type"] == k[0]) & (res["share_base"] == k[1]) & (res["market_set"] == k[2])
            & (res["season_unit"] == k[3])]
    return r.iloc[0][col] if col in r and len(r) else np.nan


# 7a variance decomposition across variants
fig, axs = plt.subplots(1, 2, figsize=(17, 0.42 * len(cores) + 2.5), sharey=True)
facs = ["market", "season", "price", "trend"]
for ax, tg in zip(axs, ["small", "large"]):
    M = np.array([[get(k, f"{tg}_R2_{f}_last") * 100 for f in facs] + [get(k, f"{tg}_R2_full") * 100]
                  for k in cores])
    heat(ax, M, [lab(k) for k in cores], [f"{f} (last)" for f in facs] + ["full model"],
         cmap="viridis", vmin=0, vmax=100)
    ax.set_title(f"{tg} share: unique R2 (%) per factor")
fig.suptitle("Robustness: what explains the size mix, across variants (type | base | markets | season unit)")
fig.tight_layout()
save(fig, "07a_robust_decomposition")

# 7b price correlation across variants
pk = [k for k in cores if k[3] == "month"]
cols = [("small", "pooled"), ("small", "between"), ("small", "within"),
        ("large", "pooled"), ("large", "between"), ("large", "within")]
M = np.array([[get(k, f"{tg}_r_{c}") for tg, c in cols] for k in pk])
fig, ax = plt.subplots(figsize=(11, 0.5 * len(pk) + 2.5))
im = heat(ax, M, [lab(k, False) for k in pk], [f"{tg}: {c}" for tg, c in cols], fmt="{:+.2f}",
          cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_title("Robustness: correlation of size share with AveragePrice, raw vs within-market\n"
             "(sign flip between pooled/between and within = Simpson's paradox)")
fig.colorbar(im, ax=ax, label="Pearson r")
fig.tight_layout()
save(fig, "07b_robust_price_correlation")

# 7c stability / trend summary
cols = [("mean_small", "mean small (%)"), ("sd_between_small", "sd between markets (pp)"),
        ("sd_within_small", "sd over time (pp)"), ("fingerprint_rho_small", "fingerprint rho"),
        ("small_season_amp_pp", "season amplitude (pp)"), ("small_season_yoy_corr", "season yoy corr"),
        ("nat_trend_pp_yr_small", "national trend small (pp/yr)"),
        ("nat_trend_pp_yr_large", "national trend large (pp/yr)"),
        ("nat_trend_pp_yr_bagged", "national trend bagged (pp/yr)")]
M = np.array([[get(k, c) for c, _ in cols] for k in pk])
fig, ax = plt.subplots(figsize=(15, 0.5 * len(pk) + 2.8))
heat(ax, M, [lab(k, False) for k in pk], [n for _, n in cols], fmt="{:.2f}", cmap="viridis", norm_cols=True)
ax.set_title("Robustness: stability and trend summary per variant (colour = z-score within column; "
             "month seasons; bagged only for volume base)")
fig.tight_layout()
save(fig, "07c_robust_stability")

print("rows", len(res), "pngs", len(list(FIG.glob('*.png'))))
