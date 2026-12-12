"""Organic premium: organic price / conventional price - 1, per market and week.

Run from plots-erik:  uv run python organic-premium/analyze.py
Only weeks before the validation end (train + validation) are used.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import common as c

GRID = {"definition": ["ratio", "usd_difference"], "market_set": ["metros", "all"],
        "window": [8, 4, 13], "smooth": ["none", "mean3"]}
DEFAULT = {"definition": "ratio", "market_set": "metros", "window": 8, "smooth": "none"}
H = 4                      # forecast horizon, weeks
BASE = 26                  # weeks used for the "usual premium" baseline in the forecast rule
HERE = Path(__file__).resolve().parent
FIG = c.out_dir(__file__)
BLUE, ORANGE, GREY, RED, GREEN = "#0072B2", "#E69F00", "#777777", "#D55E00", "#009E73"
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})

df = c.load()
TR_END, VA_END = c.split_dates(df)
CAL = c.calendar(df)
KEEP = CAL[CAL < VA_END]          # train + validation weeks, nothing later


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def prep(v):
    """Prices (train+val only), premium, volumes for one variant."""
    Pc = c.wide(df, "conventional", market_set=v["market_set"]).loc[KEEP]
    Po = c.wide(df, "organic", market_set=v["market_set"]).loc[KEEP]
    if v["smooth"] == "mean3":
        Pc, Po = Pc.rolling(3, min_periods=3).mean(), Po.rolling(3, min_periods=3).mean()
    prem = Po / Pc - 1 if v["definition"] == "ratio" else Po - Pc
    return Pc, Po, prem


def volumes(v):
    vc = c.wide(df, "conventional", "TotalVolume", v["market_set"]).loc[KEEP]
    vo = c.wide(df, "organic", "TotalVolume", v["market_set"]).loc[KEEP]
    return vc.mean(), vo.mean()


def pooled_corr(a, b):
    z = pd.concat([a.stack(), b.stack()], axis=1).dropna()
    slope = np.polyfit(z.iloc[:, 0], z.iloc[:, 1], 1)
    return z.corr().iloc[0, 1], slope[0], slope[1], len(z)


# ---------------------------------------------------------------- Q1 decomposition
def decomposition(Pc, Po):
    """Jan-Nov of each year (2017 data end in Nov), per-market mean prices, log-point change."""
    m = Pc.index.month <= 11
    yc = Pc[m].groupby(Pc.index[m].year).mean()
    yo = Po[m].groupby(Po.index[m].year).mean()
    rows = []
    for a, b in [(2015, 2016), (2016, 2017), (2015, 2017)]:
        dlo, dlc = np.log(yo.loc[b] / yo.loc[a]), np.log(yc.loc[b] / yc.loc[a])
        rows.append(dict(period=f"{a}->{b}", organic_log_pts=100 * dlo.median(),
                         conventional_log_pts=100 * dlc.median(),
                         premium_log_pts=100 * (dlo - dlc).median(),
                         organic_usd=(yo.loc[b] - yo.loc[a]).median(),
                         conventional_usd=(yc.loc[b] - yc.loc[a]).median(),
                         share_markets_organic_cheaper_than_before=(dlo < 0).mean(),
                         share_markets_conventional_dearer=(dlc > 0).mean()))
    return pd.DataFrame(rows), yc, yo


# ---------------------------------------------------------------- Q2 stickiness
def stickiness(Pc, Po):
    lc, lo = np.log(Pc).diff(), np.log(Po).diff()
    vol = pd.DataFrame({"conventional": lc.std() * 100, "organic": lo.std() * 100})
    rows = []
    dc, do = Pc.diff(), Po.diff()
    for k in range(5):
        r, b, _, n = pooled_corr(dc.shift(k), do)
        rows.append(dict(lag=k, corr=r, usd_per_usd=b, n=n))
    # same on 4-week changes (overlapping windows; descriptive)
    d4c, d4o = Pc.diff(4), Po.diff(4)
    lag4 = [pooled_corr(d4c.shift(k), d4o)[0] for k in range(5)]
    out = pd.DataFrame(rows)
    out["corr_4wk_changes"] = lag4
    return vol, out


# ---------------------------------------------------------------- Q3 cheaper weeks
def cheaper(Pc, Po, prem):
    neg = prem < 0
    pct = lambda P: P.rank(axis=0, pct=True)           # within-market percentile (train+val)
    rc, ro = pct(Pc), pct(Po)
    s = pd.DataFrame({
        "conv_pctile_when_cheaper": [rc[neg].stack().mean()],
        "conv_pctile_other": [rc[~neg & prem.notna()].stack().mean()],
        "org_pctile_when_cheaper": [ro[neg].stack().mean()],
        "org_pctile_other": [ro[~neg & prem.notna()].stack().mean()]})
    by_market = neg.mean().sort_values(ascending=False)
    by_quarter = neg.mean(axis=1).groupby(neg.index.to_period("Q")).mean()
    # change vs the market's own previous-year level: organic dip or conv spike?
    dco = np.log(Pc / Pc.rolling(52, min_periods=40).median().shift(1))
    doo = np.log(Po / Po.rolling(52, min_periods=40).median().shift(1))
    s["conv_vs_52wk_median_pct_when_cheaper"] = 100 * dco[neg].stack().mean()
    s["org_vs_52wk_median_pct_when_cheaper"] = 100 * doo[neg].stack().mean()
    s["conv_vs_52wk_median_pct_other"] = 100 * dco[~neg].stack().mean()
    s["org_vs_52wk_median_pct_other"] = 100 * doo[~neg].stack().mean()
    return s.iloc[0], by_market, by_quarter, neg


# ---------------------------------------------------------------- Q4 markets
def market_table(Pc, Po, prem, v):
    m = Pc.index.month <= 11
    yr = Pc.index.year
    t = pd.DataFrame({"premium_all": prem.mean(),
                      "premium_2015": prem[m & (yr == 2015)].mean(),
                      "premium_2017": prem[m & (yr == 2017)].mean()})
    wk = np.arange(len(prem))
    t["trend_per_year"] = [np.polyfit(wk[prem[k].notna()], prem[k].dropna(), 1)[0] * 52 for k in prem]
    vc, vo = volumes(v)
    t["size_total_volume"], t["organic_share"] = vc + vo, vo / (vc + vo)
    return t


# ---------------------------------------------------------------- Q5 forecast
def forecast_frame(Pc, Po, prem):
    dev = prem - prem.rolling(BASE, min_periods=BASE).mean()          # premium vs its own recent norm
    f = pd.DataFrame({"x": dev.stack(),
                      "level": prem.stack(),
                      "yo": (Po.shift(-H) - Po).stack(),
                      "yc": (Pc.shift(-H) - Pc).stack()}).dropna()
    f.index.names = ["Date", "market"]
    return f


def fit_eval(f, fit_mask, test_mask, target, col="x"):
    a, b = f[fit_mask], f[test_mask]
    if len(a) < 100 or len(b) == 0:
        return None
    coef = np.polyfit(a[col], a[target], 1)
    pred = np.polyval(coef, b[col])
    return pd.DataFrame({"err_rule": (b[target] - pred).abs().values, "err_naive": b[target].abs().values,
                         "pred": pred, "actual": b[target].values}, index=b.index), coef


def forecast_results(f):
    d = f.index.get_level_values("Date")
    out = {}
    for tgt in ["yo", "yc"]:
        # (a) fixed: fit on train (targets known before validation), test on validation
        fit_m = (d + pd.Timedelta(weeks=H)) < TR_END
        te_m = (d >= TR_END) & ((d + pd.Timedelta(weeks=H)) < VA_END)
        res = fit_eval(f, fit_m, te_m, tgt)
        e, coef = res
        out[f"{tgt}_val_skill"] = 1 - e.err_rule.mean() / e.err_naive.mean()
        out[f"{tgt}_val_mae_naive"] = e.err_naive.mean()
        out[f"{tgt}_val_slope"] = coef[0]
        out[f"{tgt}_val_dir_acc"] = (np.sign(e.pred) == np.sign(e.actual)).mean()
        # (b) rolling origin, refit every 4 weeks, expanding window, over train+val
        origins = [o for o in KEEP if o >= pd.Timestamp("2016-07-03")][::4]
        parts = []
        for o in origins:
            fm = (d + pd.Timedelta(weeks=H)) <= o
            tm = (d > o) & (d <= o + pd.Timedelta(weeks=4)) & ((d + pd.Timedelta(weeks=H)) < VA_END)
            r = fit_eval(f, fm, tm, tgt)
            if r is not None:
                parts.append(r[0])
        e = pd.concat(parts)
        out[f"{tgt}_roll_skill"] = 1 - e.err_rule.mean() / e.err_naive.mean()
        out[f"{tgt}_roll_n"] = len(e)
        out[f"{tgt}_roll_corr"] = np.corrcoef(e.pred, e.actual)[0, 1]
        # by-week block bootstrap-free sanity: skill by half-year
        out[f"{tgt}_roll_err"] = e
    return out


def low_premium_rule(f, v_def):
    """If premium is far below its own norm (bottom 10 % of train), what happens over the next 4 weeks?"""
    d = f.index.get_level_values("Date")
    tr = f[(d + pd.Timedelta(weeks=H)) < TR_END]
    lo, hi = tr.x.quantile(0.1), tr.x.quantile(0.9)
    va = f[(d >= TR_END) & ((d + pd.Timedelta(weeks=H)) < VA_END)]
    r = {}
    for name, m in [("low", va.x <= lo), ("high", va.x >= hi), ("mid", (va.x > lo) & (va.x < hi))]:
        r[f"val_{name}_n"] = int(m.sum())
        r[f"val_{name}_organic_chg4"] = va.yo[m].mean()
        r[f"val_{name}_conv_chg4"] = va.yc[m].mean()
    return r


# ================================================================= sweep
rows, cache = [], {}
for v in c.sweep(GRID):
    Pc, Po, prem = prep(v)
    yr = prem.index.year
    row = dict(v)
    med = prem.median(axis=1)
    for y in (2015, 2016, 2017):
        row[f"median_premium_{y}"] = med[yr == y].mean()
    w = v["window"]
    r, b, _, n = pooled_corr(Pc.diff(w), prem.diff(w))
    row.update(corr_conv_vs_premium_change=r, slope_premium_per_usd=b, n_pairs=n)
    ro, bo, _, _ = pooled_corr(Pc.diff(w), Po.diff(w))
    row.update(corr_conv_vs_organic_change=ro, usd_organic_per_usd_conv=bo)
    neg = prem < 0
    row["share_organic_cheaper"] = neg.mean().mean()
    for y in (2015, 2016, 2017):
        row[f"share_cheaper_{y}"] = neg[yr == y].mean().mean()
    dec, _, _ = decomposition(Pc, Po)
    d = dec[dec.period == "2015->2017"].iloc[0]
    row.update(organic_log_pts_2015_17=d.organic_log_pts, conv_log_pts_2015_17=d.conventional_log_pts)
    mt = market_table(Pc, Po, prem, v)
    row["rho_premium_vs_size"] = stats.spearmanr(mt.premium_all, mt.size_total_volume)[0]
    row["rho_premium_vs_org_share"] = stats.spearmanr(mt.premium_all, mt.organic_share)[0]
    vol, _ = stickiness(Pc, Po)
    row["vol_ratio_organic_over_conv"] = vol.organic.median() / vol.conventional.median()
    f = forecast_frame(Pc, Po, prem)
    fr = forecast_results(f)
    for k, val in fr.items():
        if not k.endswith("_err"):
            row[f"fc_{k}"] = val
    rows.append(row)
    cache[tuple(v.values())] = dict(Pc=Pc, Po=Po, prem=prem, f=f, fr=fr)

res = pd.DataFrame(rows)
res.to_csv(HERE / "results.csv", index=False)

# ================================================================= detail for default variant
V = DEFAULT
Pc, Po, prem = [cache[tuple(V.values())][k] for k in ("Pc", "Po", "prem")]
f, fr = cache[tuple(V.values())]["f"], cache[tuple(V.values())]["fr"]
yr = prem.index.year

dec, yc, yo = decomposition(Pc, Po)
dec.to_csv(HERE / "decomposition_by_year.csv", index=False)
vol, lagt = stickiness(Pc, Po)
lagt.to_csv(HERE / "lag_response.csv", index=False)
vol.to_csv(HERE / "volatility_by_market.csv")
chs, by_market, by_q, neg = cheaper(Pc, Po, prem)
chs.to_csv(HERE / "cheaper_summary.csv", header=["value"])
by_market.to_csv(HERE / "cheaper_by_market.csv", header=["share_weeks"])
by_q.to_csv(HERE / "cheaper_by_quarter.csv", header=["share_market_weeks"])
mt = market_table(Pc, Po, prem, V)
mt.to_csv(HERE / "market_table.csv")
lowrule = low_premium_rule(f, V["definition"])
pd.Series(lowrule).to_csv(HERE / "low_premium_rule.csv", header=["value"])

# national medians
medC, medO = Pc.median(axis=1), Po.median(axis=1)
medP = prem.median(axis=1)
q25, q75 = prem.quantile(0.25, axis=1), prem.quantile(0.75, axis=1)
share_neg = neg.mean(axis=1)

# ---- fig1 hero
fig, ax = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.1]})
ax[0].plot(medC.index, medC, color=BLUE, lw=2, label="Conventional (median of 42 metros)")
ax[0].plot(medO.index, medO, color=ORANGE, lw=2, label="Organic (median of 42 metros)")
ax[0].set_ylabel("Average price (USD per avocado)")
ax[0].legend(loc="upper left", frameon=False)
ax[0].set_title("Organic moves less than conventional, so the premium absorbs much of the swing", loc="left", fontweight="bold")
ax[0].annotate("Conventional climbs ~1.0 -> 1.7 USD\n(2016-2017); organic only ~1.5 -> 2.0", xy=(pd.Timestamp("2017-09-24"), medC.loc["2017-09-24"]),
               xytext=(pd.Timestamp("2015-02-01"), 1.3), arrowprops=dict(arrowstyle="->", color=GREY), color="black")
ax[1].fill_between(medP.index, 100 * q25, 100 * q75, color=GREEN, alpha=0.25, label="middle half of markets")
ax[1].plot(medP.index, 100 * medP, color=GREEN, lw=2, label="median premium")
ax[1].axhline(0, color="black", lw=0.8)
ax[1].set_ylabel("Organic premium\n(% above conventional)")
ax[1].legend(loc="lower left", frameon=False)
ax[1].annotate("Premium dips when\nconventional spikes", xy=(pd.Timestamp("2017-09-24"), 100 * medP.loc["2017-09-24"]),
               xytext=(pd.Timestamp("2016-02-01"), -15), arrowprops=dict(arrowstyle="->", color=GREY))
ax[2].bar(share_neg.index, 100 * share_neg, width=6, color=RED)
ax[2].set_ylabel("Markets where\norganic is cheaper (%)")
ax[2].set_xlabel("Week (train + validation period only)")
for a in ax[:2]:
    for d_ in share_neg.index[share_neg >= 0.15]:
        a.axvspan(d_ - pd.Timedelta(days=3.5), d_ + pd.Timedelta(days=3.5), color=RED, alpha=0.12, lw=0)
ax[0].text(0.99, 0.02, "Red shading: at least 15 % of markets have organic cheaper than conventional", transform=ax[0].transAxes,
           ha="right", fontsize=8.5, color=RED)
save(fig, "fig1_hero_prices_and_premium")

# ---- fig2 scatter
w = V["window"]
z = pd.concat([Pc.diff(w).stack(), prem.diff(w).stack()], axis=1).dropna()
r, slope, icpt, n = pooled_corr(Pc.diff(w), prem.diff(w))
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ax.scatter(z[0], 100 * z[1], s=4, alpha=0.15, color=BLUE, rasterized=True)
xs = np.array([z[0].min(), z[0].max()])
ax.plot(xs, 100 * (icpt + slope * xs), color=RED, lw=2, label=f"fitted line: {100*slope:.0f} points per USD (r = {r:.2f})")
ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6)
ax.set_xlabel(f"{w}-week change in conventional price (USD)")
ax.set_ylabel(f"{w}-week change in organic premium (percentage points)")
ax.set_title(f"When conventional jumps, the premium falls\n({n:,} market-weeks, 42 metros)", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper right")
save(fig, "fig2_scatter_conv_change_vs_premium_change")

# ---- fig3 decomposition
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
x = np.arange(len(dec)); wd = 0.27
ax[0].bar(x - wd, dec.organic_log_pts, wd, color=ORANGE, label="organic price")
ax[0].bar(x, -dec.conventional_log_pts, wd, color=BLUE, label="minus conventional price")
ax[0].bar(x + wd, dec.premium_log_pts, wd, color=GREEN, label="= change in premium")
ax[0].axhline(0, color="black", lw=0.8)
ax[0].set_xticks(x, dec.period); ax[0].set_ylabel("Change, log points (~ %), median market")
ax[0].set_title("Why the premium shrank (Jan-Nov of each year)", loc="left", fontweight="bold")
ax[0].legend(frameon=False, fontsize=8.5)
yrs = [2015, 2016, 2017]
ax[1].plot(yrs, yc.median(axis=1).loc[yrs], "o-", color=BLUE, label="conventional")
ax[1].plot(yrs, yo.median(axis=1).loc[yrs], "o-", color=ORANGE, label="organic")
ax[1].set_xticks(yrs); ax[1].set_ylabel("Mean price (USD), median market"); ax[1].legend(frameon=False)
ax[1].set_title("Price levels", loc="left", fontweight="bold")
save(fig, "fig3_decomposition_by_year")

# ---- fig4 per market
mts = mt.sort_values("premium_all")
fig, ax = plt.subplots(figsize=(7.5, 9))
yy = np.arange(len(mts))
ax.hlines(yy, 100 * mts.premium_2017, 100 * mts.premium_2015, color=GREY, lw=1)
ax.scatter(100 * mts.premium_2015, yy, color=ORANGE, label="2015", zorder=3)
ax.scatter(100 * mts.premium_2017, yy, color=BLUE, label="2017 (Jan-Nov)", zorder=3)
ax.set_yticks(yy, mts.index, fontsize=7.5)
ax.set_xlabel("Organic premium (% above conventional)")
ax.set_title("Premium by market: 2015 vs 2017", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="lower right")
save(fig, "fig4_premium_per_market_2015_vs_2017")

# ---- fig5 stickiness
fig, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.2]})
vv = vol.median()
ax[0].bar(["Conventional", "Organic"], [vv.conventional, vv.organic], color=[BLUE, ORANGE])
ax[0].set_ylabel("Std of weekly price change (%), median market")
ax[0].set_title("Week-to-week noise is similar", loc="left", fontweight="bold")
for i, val in enumerate([vv.conventional, vv.organic]):
    ax[0].text(i, val, f"{val:.1f}%", ha="center", va="bottom")
ax[1].bar(lagt.lag, lagt["corr"], color=ORANGE)
for k, rr in lagt.iterrows():
    ax[1].text(rr.lag, rr["corr"] + (0.003 if rr["corr"] >= 0 else -0.012), f"{rr['corr']:.2f}", ha="center")
ax[1].axhline(0, color="black", lw=0.8)
ax[1].set_xlabel("Lag: conventional change this many weeks earlier")
ax[1].set_ylabel("Correlation with organic weekly change")
ax[1].set_title("Organic does not follow conventional, even with delay", loc="left", fontweight="bold", fontsize=9.5)
save(fig, "fig5_stickiness_volatility_and_lag")

# ---- fig6 cheaper
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.1, 1.2, 1]})
top = by_market.head(12)[::-1]
ax[0].barh(top.index, 100 * top.values, color=RED)
ax[0].set_xlabel("% of weeks organic is cheaper"); ax[0].set_title("Top 12 markets", loc="left", fontweight="bold")
ax[1].bar(by_q.index.astype(str), 100 * by_q.values, color=RED)
ax[1].set_xticks(range(0, len(by_q), 2), by_q.index.astype(str)[::2], rotation=60, fontsize=8)
ax[1].set_ylabel("% of markets, organic cheaper"); ax[1].set_title("By quarter", loc="left", fontweight="bold")
lab = ["Conventional", "Organic"]
ax[2].bar(np.arange(2) - 0.18, 100 * np.array([chs.conv_pctile_when_cheaper, chs.org_pctile_when_cheaper]), 0.36, color=RED, label="organic cheaper")
ax[2].bar(np.arange(2) + 0.18, 100 * np.array([chs.conv_pctile_other, chs.org_pctile_other]), 0.36, color=GREY, label="other weeks")
ax[2].set_xticks([0, 1], lab); ax[2].axhline(50, color="black", lw=0.6)
ax[2].set_ylabel("Own price rank in that market (0-100)"); ax[2].legend(frameon=False, fontsize=8.5)
ax[2].set_title("Spike or dip?", loc="left", fontweight="bold")
save(fig, "fig6_when_organic_is_cheaper")

# ---- fig7 market drivers
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for a, col, lab_ in [(ax[0], "size_total_volume", "Market size (mean weekly volume, avocados, log scale)"),
                     (ax[1], "organic_share", "Organic share of volume")]:
    a.scatter(mt[col], 100 * mt.premium_all, color=BLUE, s=22)
    rho, p = stats.spearmanr(mt[col], mt.premium_all)
    a.set_xlabel(lab_); a.set_ylabel("Mean premium (%)")
    a.set_title(f"Spearman rho = {rho:.2f} (p = {p:.2f})", loc="left", fontweight="bold")
    if col == "size_total_volume":
        a.set_xscale("log")
    for k in mt.premium_all.nlargest(2).index.tolist() + mt.premium_all.nsmallest(2).index.tolist():
        a.annotate(k, (mt.loc[k, col], 100 * mt.loc[k, "premium_all"]), fontsize=7.5, xytext=(3, 3), textcoords="offset points")
save(fig, "fig7_market_premium_vs_size_and_share")

# ---- fig8 forecast
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
labels = ["Organic\n(validation)", "Organic\n(rolling)", "Conventional\n(validation)", "Conventional\n(rolling)"]
vals = [fr["yo_val_skill"], fr["yo_roll_skill"], fr["yc_val_skill"], fr["yc_roll_skill"]]
ax[0].bar(labels, 100 * np.array(vals), color=[ORANGE, ORANGE, BLUE, BLUE])
ax[0].axhline(0, color="black", lw=0.8)
for i, val in enumerate(vals):
    ax[0].text(i, 100 * val, f"{100*val:.1f}%", ha="center", va="bottom" if val >= 0 else "top")
ax[0].set_ylabel("Error reduction vs 'no change' (%)\n(MAE, 4 weeks ahead)")
ax[0].set_title("Premium rule vs naive: tiny gain", loc="left", fontweight="bold")
cats = ["low", "mid", "high"]
x = np.arange(3)
ax[1].bar(x - 0.18, [lowrule[f"val_{k}_conv_chg4"] for k in cats], 0.36, color=BLUE, label="conventional")
ax[1].bar(x + 0.18, [lowrule[f"val_{k}_organic_chg4"] for k in cats], 0.36, color=ORANGE, label="organic")
ax[1].set_xticks(x, [f"premium {k}\n(n={lowrule[f'val_{k}_n']})" for k in cats])
ax[1].axhline(0, color="black", lw=0.8); ax[1].legend(frameon=False)
ax[1].set_ylabel("Average price change over next 4 weeks (USD)")
ax[1].set_title("Validation: premium vs its own norm", loc="left", fontweight="bold")
save(fig, "fig8_forecast_usefulness")

# ---- fig9 robustness
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
rs = res.sort_values("corr_conv_vs_premium_change").reset_index(drop=True)
ax[0].scatter(rs.corr_conv_vs_premium_change, rs.index, color=BLUE, s=18)
ax[0].set_xlabel("corr(conv change, premium change)"); ax[0].set_yticks([])
ax[0].set_title(f"Premium absorbs swings: {len(res)} variants", loc="left", fontweight="bold", fontsize=9.5)
ax[0].axvline(0, color="black", lw=0.6)
sub = res.assign(lab=res.definition + "/" + res.market_set)
for (lbl, g), col in zip(sub.groupby("lab"), [BLUE, ORANGE, GREEN, RED]):
    ax[1].scatter(g.share_cheaper_2015.to_numpy() * 0 + [2015] * len(g) + np.random.default_rng(0).normal(0, .04, len(g)), 100 * g.share_cheaper_2015, color=col, s=14, label=lbl)
    ax[1].scatter([2016] * len(g) + np.random.default_rng(1).normal(0, .04, len(g)), 100 * g.share_cheaper_2016, color=col, s=14)
    ax[1].scatter([2017] * len(g) + np.random.default_rng(2).normal(0, .04, len(g)), 100 * g.share_cheaper_2017, color=col, s=14)
ax[1].set_xticks([2015, 2016, 2017]); ax[1].set_ylabel("% of market-weeks organic cheaper")
ax[1].legend(frameon=False, fontsize=7.5); ax[1].set_title("Organic cheaper, by year", loc="left", fontweight="bold", fontsize=9.5)
ax[2].scatter(100 * res.fc_yo_roll_skill, np.arange(len(res)), color=ORANGE, s=18, label="organic")
ax[2].scatter(100 * res.fc_yc_roll_skill, np.arange(len(res)), color=BLUE, s=18, label="conventional")
ax[2].axvline(0, color="black", lw=0.8); ax[2].set_yticks([]); ax[2].legend(frameon=False)
ax[2].set_xlabel("Rolling forecast gain vs naive (%)")
ax[2].set_title("Forecast gain across variants", loc="left", fontweight="bold", fontsize=9.5)
save(fig, "fig9_robustness_summary")

# ---- print key numbers for README
pd.set_option("display.width", 200, "display.max_columns", 40)
print(dec.round(2).to_string()); print(vol.median().round(2).to_dict())
print(lagt.round(3).to_string()); print(chs.round(3).to_string())
print(by_market.head(8).round(3).to_dict()); print((by_q * 100).round(1).to_dict())
print(mt[["premium_2015", "premium_2017", "trend_per_year"]].describe().round(3))
print("rho size", stats.spearmanr(mt.premium_all, mt.size_total_volume), "share", stats.spearmanr(mt.premium_all, mt.organic_share))
print("rho trend vs premium level", stats.spearmanr(mt.premium_all, mt.trend_per_year))
print("markets with premium falling:", (mt.premium_2017 < mt.premium_2015).sum(), "of", len(mt))
print({k: round(v, 4) if isinstance(v, float) else v for k, v in lowrule.items()})
print({k: round(v, 4) for k, v in fr.items() if not k.endswith("_err")})
print(res.describe().T[["min", "50%", "max"]].round(3).to_string())
print(res[(res.definition == "ratio") & (res.market_set == "metros")].round(3).T.to_string())
