"""Which markets move with the national trend, and which do not?

Alignment = correlation of a market's weekly price change with the
leave-one-out cross-market reference change (common.alignment).
Run from plots-erik/:  uv run python alignment/analyze.py [--set k=v1,v2]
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
from scipy import stats

import common as C

HERE = Path(__file__).resolve().parent
FIG = C.out_dir(__file__)

GRID = dict(
    type=["conventional", "organic"],
    measure=["log", "diff", "z"],
    reference=["loo_mean", "loo_median"],
    method=["pearson", "spearman"],
    lag=[0, 1],
    market_set=["metros", "all"],
    period=["train", "full"],
)
DEFAULT = dict(type="conventional", measure="log", reference="loo_mean",
               method="pearson", lag=0, market_set="metros", period="train")
# variants that get their own ranked bar chart (overrides on DEFAULT, both types)
SHOWCASE = [{}, {"period": "full"}, {"measure": "diff"}, {"market_set": "all"}]

# Okabe-Ito colours
BLUE, GREY, RED, ORANGE, GREEN, BLACK = "#0072B2", "#999999", "#D55E00", "#E69F00", "#009E73", "#000000"
TCOL = {"aligned": BLUE, "middle": GREY, "non-aligned": RED}
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                     "figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})

df = C.load()
TRAIN_END, VAL_END = C.split_dates(df)
CAL = C.calendar(df)

# ---------------------------------------------------------------- caching
_P, _CHG, _REF = {}, {}, {}


def prices(t, ms, period):
    k = (t, ms, period)
    if k not in _P:
        p = C.wide(df, t, "AveragePrice", ms)
        _P[k] = p[p.index < TRAIN_END] if period == "train" else p
    return _P[k]


def chg(t, ms, period, measure):
    k = (t, ms, period, measure)
    if k not in _CHG:
        _CHG[k] = C.changes(prices(t, ms, period), measure)
    return _CHG[k]


def ref(t, ms, period, measure, kind):
    k = (t, ms, period, measure, kind)
    if k not in _REF:
        _REF[k] = C.reference(chg(t, ms, period, measure), kind)
    return _REF[k]


def score(v):
    c = chg(v["type"], v["market_set"], v["period"], v["measure"])
    r = ref(v["type"], v["market_set"], v["period"], v["measure"], v["reference"])
    return C.alignment(c, r, v["method"], v["lag"])


def tercile(s: pd.Series) -> pd.Series:
    r = s.rank(ascending=False, method="first")
    n = len(s)
    return pd.Series(np.where(r <= n / 3, "aligned", np.where(r > 2 * n / 3, "non-aligned", "middle")),
                     index=s.index)


def shade(ax, x0=None):
    """Mark validation / test periods on a date axis."""
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.axvspan(TRAIN_END, VAL_END, color=ORANGE, alpha=0.15, lw=0)
    ax.axvspan(VAL_END, CAL[-1], color=RED, alpha=0.10, lw=0)


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def short(v):
    return f"{v['measure']}|{v['reference'][4:]}|{v['method'][:1].upper()}|{v['period'][:2]}" + \
           (f"|L{v['lag']}" if v["lag"] else "")


# ---------------------------------------------------------------- fig 1: bars
def bars(v, s, fname):
    terc = tercile(s)
    s = s.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(s) + 1.8))
    ax.barh(s.index, s.values, color=[TCOL[terc[m]] for m in s.index])
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(s.mean(), color="k", ls="--", lw=1)
    ax.text(s.mean(), len(s) - 0.2, f" mean {s.mean():.2f}", va="bottom", fontsize=9)
    ax.set_xlabel(f"Alignment ({v['method']} correlation of weekly {v['measure']} change with "
                  f"{v['reference']} of other markets, lag {v['lag']} wk)")
    ax.tick_params(axis="y", labelsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=k) for k, c in TCOL.items()], loc="lower right",
              fontsize=9, frameon=False)
    ax.set_title(f"Alignment by market: {v['type']}, {v['market_set']}, {v['period']} period\n"
                 f"{v['measure']} / {v['reference']} / {v['method']} / lag {v['lag']}", loc="left")
    ax.set_ylim(-0.7, len(s) - 0.3)
    save(fig, fname)


# ---------------------------------------------------------------- fig 2: price paths
def price_paths(t):
    v = {**DEFAULT, "type": t}
    s = score(v)
    top, bot = list(s.index[:3]), list(s.index[-3:])
    P = prices(t, "metros", "full")
    idx = P / P[P.index < TRAIN_END].mean() * 100
    allmean = idx.mean(axis=1)
    lc = C.changes(P, "log")
    lref = C.reference(lc, "loo_mean")
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
    cols = [BLUE, GREEN, ORANGE]
    for j, (grp, name) in enumerate([(top, "most aligned"), (bot, "least aligned")]):
        ax = axs[0, j]
        ax.plot(allmean.index, allmean, color=BLACK, lw=2.5, label="mean of all 42 metros")
        for m, c, ls in zip(grp, cols, ["-", "--", ":"]):
            ax.plot(idx.index, idx[m], color=c, lw=1.4, ls=ls, label=f"{m} ({s[m]:.2f})")
        shade(ax)
        ax.set_title(f"{t.capitalize()}: 3 {name} markets (price index, train mean = 100)", loc="left")
        ax.set_ylabel("Price index (train mean = 100, %)")
        ax.set_xlabel("Week")
        ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    for j, (m, name) in enumerate([(top[0], "most aligned"), (bot[-1], "least aligned")]):
        ax = axs[1, j]
        tr = lc.index < TRAIN_END
        ax.scatter(lref[m][tr], lc[m][tr], s=14, color=BLUE if j == 0 else RED, alpha=0.7)
        pair = pd.concat([lref[m][tr], lc[m][tr]], axis=1).dropna()
        b = np.polyfit(pair.iloc[:, 0], pair.iloc[:, 1], 1)
        xs = np.linspace(pair.iloc[:, 0].min(), pair.iloc[:, 0].max(), 10)
        ax.plot(xs, np.polyval(b, xs), color=BLACK, lw=1.2)
        ax.set_xlabel("Weekly log change of the other 41 markets, mean (%)")
        ax.set_ylabel(f"{m} weekly log change (%)")
        ax.set_title(f"{m} ({name}): r = {s[m]:.2f}, slope {b[0]:.2f} (train weeks)", loc="left")
    fig.suptitle(f"What alignment looks like: {t}, log change, loo_mean (shaded: validation, test)",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    save(fig, f"fig2_price_paths__type-{t}.png")


# ---------------------------------------------------------------- run grid
rows, SC = [], {}
for v in C.sweep(GRID):
    s = score(v)
    SC[C.variant_slug(v)] = (v, s)
    base = SC.get(C.variant_slug({**v, "measure": DEFAULT["measure"], "reference": DEFAULT["reference"],
                                   "method": DEFAULT["method"], "lag": DEFAULT["lag"],
                                   "market_set": "metros", "period": "train"}))
    d = score({**DEFAULT, "type": v["type"]})
    common = [m for m in s.index if m in d.index]
    rho = stats.spearmanr(s[common], d[common])[0] if len(common) > 3 else np.nan
    rows.append({**v, "n_markets": len(s), "mean": s.mean(), "median": s.median(), "sd": s.std(),
                 "min": s.min(), "max": s.max(), "share_below_0.2": (s < 0.2).mean(),
                 "top3": ";".join(s.index[:3]), "bottom3": ";".join(s.index[-3:]),
                 "rank_rho_vs_default": rho})
res = pd.DataFrame(rows)
res.to_csv(HERE / "results.csv", index=False)
print(f"{len(res)} variants")

# showcase bars
for t in GRID["type"]:
    for o in SHOWCASE:
        v = {**DEFAULT, "type": t, **o}
        bars(v, score(v), f"fig1_bars__{C.variant_slug(v)}.png")

# default scores csv
out = []
for t in C.TYPES:
    s = score({**DEFAULT, "type": t})
    out.append(pd.DataFrame({"market": s.index, "type": t, "score": s.values, "tercile": tercile(s).values}))
pd.concat(out).to_csv(HERE / "alignment_scores.csv", index=False)

for t in C.TYPES:
    price_paths(t)

# ---------------------------------------------------------------- fig 3: robustness
def sel(t):
    return [(v, s) for v, s in SC.values() if v["type"] == t and v["market_set"] == "metros" and v["lag"] == 0]


robust_rows = []
fig, axs = plt.subplots(1, 2, figsize=(15, 9), sharey=False)
for ax, t in zip(axs, C.TYPES):
    items = sel(t)
    if len(items) < 2:
        continue
    items.sort(key=lambda x: (x[0]["measure"], x[0]["reference"], x[0]["method"], x[0]["period"]))
    R = pd.DataFrame({short(v): s.rank(ascending=False) for v, s in items})
    T = pd.DataFrame({short(v): tercile(s) for v, s in items})
    order = R.mean(axis=1).sort_values().index
    im = ax.imshow(R.loc[order].values, aspect="auto", cmap="cividis_r", vmin=1, vmax=len(R))
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xticks(range(R.shape[1]), R.columns, rotation=90, fontsize=8)
    ax.set_title(f"{t.capitalize()}: alignment rank (1 = most aligned), metros, lag 0", loc="left")
    ax.set_xlabel("Variant: measure | reference | method | period")
    plt.colorbar(im, ax=ax, fraction=0.04, label="Rank among 42 metros")
    bottom = (T == "non-aligned").mean(axis=1)
    topshare = (T == "aligned").mean(axis=1)
    for m in R.index:
        robust_rows.append({"type": t, "market": m, "mean_rank": R.loc[m].mean(), "rank_sd": R.loc[m].std(),
                            "min_rank": R.loc[m].min(), "max_rank": R.loc[m].max(),
                            "share_bottom_tercile": bottom[m], "share_top_tercile": topshare[m]})
fig.tight_layout()
save(fig, "fig3a_rank_heatmap.png")
rob = pd.DataFrame(robust_rows)
rob.to_csv(HERE / "robustness_by_market.csv", index=False)

# share of variants in bottom / top tercile
if len(rob):
    fig, axs = plt.subplots(1, 2, figsize=(14, 9))
    for ax, t in zip(axs, C.TYPES):
        r = rob[rob["type"] == t].sort_values("share_bottom_tercile")
        ax.barh(r["market"], -r["share_bottom_tercile"] * 100, color=RED, label="share of variants non-aligned (bottom third)")
        ax.barh(r["market"], r["share_top_tercile"] * 100, color=BLUE, label="share of variants aligned (top third)")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlim(-105, 105)
        ax.set_xticks([-100, -50, 0, 50, 100], ["100", "50", "0", "50", "100"])
        ax.set_xlabel("Share of the 24 variants (%)")
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"{t.capitalize()}: how often a market lands in the bottom / top third\n"
                     f"(metros, lag 0, {len(sel(t))} variants)", loc="left")
        ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig3b_tercile_share.png")

# variant x variant Spearman of rankings
fig, axs = plt.subplots(1, 2, figsize=(15, 7.5))
for ax, t in zip(axs, C.TYPES):
    items = sel(t)
    if len(items) < 2:
        continue
    items.sort(key=lambda x: (x[0]["measure"], x[0]["reference"], x[0]["method"], x[0]["period"]))
    M = pd.DataFrame({short(v): s for v, s in items}).corr(method="spearman")
    im = ax.imshow(M.values, cmap="viridis", vmin=0.3, vmax=1)
    ax.set_xticks(range(len(M)), M.columns, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(M)), M.columns, fontsize=7.5)
    ax.set_title(f"{t.capitalize()}: Spearman between market rankings of two variants\n"
                 f"(off-diagonal min {M.values[~np.eye(len(M), dtype=bool)].min():.2f}, "
                 f"median {np.median(M.values[~np.eye(len(M), dtype=bool)]):.2f})", loc="left")
    plt.colorbar(im, ax=ax, fraction=0.04, label="Spearman rho")
fig.tight_layout()
save(fig, "fig3c_variant_rank_correlation.png")

# one-factor-at-a-time: ranking vs default when changing a single parameter
ofat = []
for t in C.TYPES:
    base = score({**DEFAULT, "type": t})
    for p, vals in GRID.items():
        if p == "type":
            continue
        for val in vals:
            if val == DEFAULT[p]:
                continue
            key = C.variant_slug({**DEFAULT, "type": t, p: val})
            if key not in SC:
                continue
            s = SC[key][1]
            c = [m for m in s.index if m in base.index]
            ofat.append({"type": t, "change": f"{p}={val}", "rho": stats.spearmanr(s[c], base[c])[0],
                         "overlap_bottom14": len(set(tercile(s[c])[lambda x: x == "non-aligned"].index) &
                                                 set(tercile(base[c])[lambda x: x == "non-aligned"].index))})
ofat = pd.DataFrame(ofat)
if len(ofat):
    ofat.to_csv(HERE / "one_factor_at_a_time.csv", index=False)
    piv = ofat.pivot(index="change", columns="type", values="rho")
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(piv))
    for i, (t, c) in enumerate(zip(C.TYPES, [BLUE, ORANGE])):
        if t in piv:
            ax.barh(y + (i - 0.5) * 0.38, piv[t], height=0.36, color=c, label=t)
    ax.set_yticks(y, piv.index)
    ax.set_xlim(min(0, piv.min().min() - 0.05), 1)
    ax.axvline(1, color="k", lw=0.8)
    ax.set_xlabel("Spearman rho of the 42-metro ranking vs the default variant")
    ax.set_title("Change one setting at a time (default: log / loo_mean / pearson / lag 0 / metros / train)",
                 loc="left", fontsize=10.5)
    ax.legend(frameon=False)
    ax.invert_yaxis()
    fig.tight_layout()
    save(fig, "fig3d_one_factor_at_a_time.png")

# ---------------------------------------------------------------- summary: mean alignment by type
if len(res) > 1:
    res["row"] = res["measure"] + "|" + res["reference"].str[4:] + "|" + res["method"].str[:1].str.upper()
    res["col"] = res["type"].str[:4] + "|" + res["market_set"] + "|" + res["period"] + "|L" + res["lag"].astype(str)
    piv = res.pivot_table(index="row", columns="col", values="mean")
    piv = piv[sorted(piv.columns, key=lambda c: (c.split("|")[3], c.split("|")[0], c.split("|")[1], c.split("|")[2]))]
    fig, ax = plt.subplots(figsize=(13, 6.2))
    im = ax.imshow(piv.values, cmap="cividis", vmin=min(0, piv.values.min()), vmax=piv.values.max(), aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=9)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if val < 0.5 * piv.values.max() else "black")
    plt.colorbar(im, ax=ax, label="Mean alignment across markets")
    ax.set_title("Mean alignment per variant: does organic align less? (columns: type | market set | period | lag)",
                 loc="left", fontsize=11)
    ax.set_xlabel("type | market set | period | lag")
    ax.set_ylabel("measure | reference | method")
    fig.tight_layout()
    save(fig, "summary_mean_alignment_heatmap.png")

# ---------------------------------------------------------------- fig 4: drift
WIN, STEP = 52, 4
drift_stats = []
fig, axs = plt.subplots(2, 1, figsize=(13, 15))
for ax, t in zip(axs, C.TYPES):
    v = {**DEFAULT, "type": t, "period": "full"}
    c = chg(t, "metros", "full", "log")
    r = ref(t, "metros", "full", "log", "loo_mean")
    ends = list(range(WIN, len(c) + 1, STEP))
    roll = {}
    for e in ends:
        w = slice(e - WIN, e)
        roll[c.index[e - 1]] = pd.Series({m: c[m].iloc[w].corr(r[m].iloc[w]) for m in c.columns})
    R = pd.DataFrame(roll)
    s0 = score({**DEFAULT, "type": t})
    R = R.loc[s0.index]
    x = mdates_x = np.arange(R.shape[1])
    im = ax.imshow(R.values, aspect="auto", cmap="cividis", vmin=-0.2, vmax=0.9)
    ax.set_yticks(range(len(R)), R.index, fontsize=8)
    ticks = list(range(0, R.shape[1], 3))
    ax.set_xticks(ticks, [R.columns[i].strftime("%Y-%m") for i in ticks], rotation=45, ha="right")
    for d, lab in [(TRAIN_END, "validation starts"), (VAL_END, "test starts")]:
        pos = np.searchsorted(R.columns.values, np.datetime64(d))
        ax.axvline(pos - 0.5, color="white", lw=2)
        ax.axvline(pos - 0.5, color=RED, lw=1, ls="--")
        ax.text(pos - 0.4, 1.5, lab, color="white", fontsize=9, va="top", rotation=0, bbox=dict(fc=RED, ec="none", alpha=0.8, pad=1))
    ax.set_xlabel("End of the 52-week window (step 4 weeks)")
    ax.set_title(f"{t.capitalize()}: rolling 52-week alignment (log change, loo_mean); rows ordered by train-period alignment",
                 loc="left", fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.03, label="Correlation with others")
    R.to_csv(HERE / f"rolling_alignment__{t}.csv")
    # stability statistics (train + validation only)
    def sc_window(a, b):
        cc, rr = c.loc[a:b], r.loc[a:b]
        return pd.Series({m: cc[m].corr(rr[m]) for m in c.columns})
    wins = {"2015": sc_window("2015-01-01", "2015-12-31"), "2016": sc_window("2016-01-01", "2016-12-31"),
            "2017-train": sc_window("2017-01-01", TRAIN_END - pd.Timedelta(days=1)),
            "validation": sc_window(TRAIN_END, VAL_END - pd.Timedelta(days=1))}
    W = pd.DataFrame(wins)
    rho = W.corr(method="spearman")
    for a in wins:
        for b in wins:
            if a < b:
                drift_stats.append({"type": t, "a": a, "b": b, "spearman": rho.loc[a, b]})
    # rolling sd of each market, and early vs late mean
    drift_stats.append({"type": t, "a": "mean_rolling_sd_per_market", "b": "", "spearman": R.std(axis=1).mean()})
    drift_stats.append({"type": t, "a": "sd_across_markets_of_window_means", "b": "", "spearman": R.mean(axis=0).std()})
    mm = R.loc[:, R.columns < TRAIN_END].mean()
    drift_stats.append({"type": t, "a": "mean_rolling_alignment_min", "b": str(mm.idxmin().date()), "spearman": mm.min()})
    drift_stats.append({"type": t, "a": "mean_rolling_alignment_max", "b": str(mm.idxmax().date()), "spearman": mm.max()})
fig.tight_layout()
save(fig, "fig4_rolling_alignment_heatmap.png")
ds = pd.DataFrame(drift_stats)
ds.to_csv(HERE / "drift_stats.csv", index=False)

# mean rolling alignment + spread over time
fig, ax = plt.subplots(figsize=(11, 4.5))
for t, c_ in zip(C.TYPES, [BLUE, ORANGE]):
    R = pd.read_csv(HERE / f"rolling_alignment__{t}.csv", index_col=0)
    ax.plot(R.columns if False else R.columns.map(pd.Timestamp), R.mean(), color=c_, lw=2, label=f"{t}: mean over markets")
    ax.fill_between(R.columns.map(pd.Timestamp), R.quantile(0.1), R.quantile(0.9), color=c_, alpha=0.2,
                    label=f"{t}: 10-90% of markets")
shade(ax)
ax.set_ylabel("Rolling alignment (correlation)")
ax.set_xlabel("End of 52-week window")
ax.set_title("Is the cross-market co-movement constant over time? (shaded: validation, test)", loc="left")
ax.legend(frameon=False, fontsize=9, ncol=2)
fig.tight_layout()
save(fig, "fig4b_rolling_mean_alignment.png")

# ---------------------------------------------------------------- fig 5: lead / lag
LAGS = list(range(-4, 5))
LL_GRID = dict(type=C.TYPES, measure=["log", "diff", "z"], reference=["loo_mean", "loo_median"], period=["train", "full"])
ll_rows = []
for v in C.sweep(LL_GRID, argv=[]):
    c = chg(v["type"], "metros", v["period"], v["measure"])
    r = ref(v["type"], "metros", v["period"], v["measure"], v["reference"])
    for m in c.columns:
        cc = {L: pd.concat([c[m], r[m].shift(L)], axis=1).dropna().corr().iloc[0, 1] for L in LAGS}
        arr = np.array([cc[L] for L in LAGS])
        ll_rows.append({**v, "market": m, **{f"c{L}": cc[L] for L in LAGS},
                        "peak_lag": LAGS[int(np.argmax(arr))],
                        "peak_lag_nonzero": [L for L in LAGS if L][int(np.argmax([cc[L] for L in LAGS if L]))],
                        "lead_score": cc[-1] - cc[1]})
ll = pd.DataFrame(ll_rows)
ll.to_csv(HERE / "leadlag.csv", index=False)
d = ll[(ll.measure == "log") & (ll.reference == "loo_mean") & (ll.period == "train")]

fig, axs = plt.subplots(1, 2, figsize=(14, 9))
for ax, t in zip(axs, C.TYPES):
    x = d[d.type == t].set_index("market")
    x = x.sort_values("lead_score", ascending=False)
    M = x[[f"c{L}" for L in LAGS]]
    im = ax.imshow(M.values, aspect="auto", cmap="cividis", vmin=-0.3, vmax=0.8)
    ax.set_yticks(range(len(M)), M.index, fontsize=8)
    ax.set_xticks(range(len(LAGS)), [f"{L:+d}" for L in LAGS])
    ax.set_xlabel("Lag in weeks (negative: market leads reference, positive: market follows)")
    ax.set_title(f"{t.capitalize()}: cross-correlation with reference change (log, train)\nrows ordered by lead score = c(-1) - c(+1)", loc="left", fontsize=10.5)
    plt.colorbar(im, ax=ax, fraction=0.04, label="Correlation")
fig.tight_layout()
save(fig, "fig5a_crosscorr_heatmap.png")

fig, axs = plt.subplots(1, 2, figsize=(14, 9))
g = ll.groupby(["type", "market"])["lead_score"].agg(["mean", "min", "max"]).reset_index()
for ax, t in zip(axs, C.TYPES):
    x = g[g.type == t].sort_values("mean")
    colors = [BLUE if m > 0.02 else RED if m < -0.02 else GREY for m in x["mean"]]
    ax.barh(x["market"], x["mean"], color=colors)
    ax.errorbar(x["mean"], x["market"], xerr=[x["mean"] - x["min"], x["max"] - x["mean"]], fmt="none", ecolor="k", lw=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Lead score c(-1) - c(+1): positive = leads the others, negative = follows")
    ax.set_title(f"{t.capitalize()}: leader / follower score\nmean and min-max over 12 variants (measure, reference, period)", loc="left", fontsize=10.5)
fig.tight_layout()
save(fig, "fig5b_lead_score.png")

pk = d.groupby("type")["peak_lag"].value_counts().unstack(0).reindex(LAGS).fillna(0)
fig, ax = plt.subplots(figsize=(8, 4))
w = 0.38
for i, (t, c_) in enumerate(zip(C.TYPES, [BLUE, ORANGE])):
    ax.bar(np.array(LAGS) + (i - 0.5) * w, pk[t], width=w, color=c_, label=t)
ax.set_xlabel("Lag of peak cross-correlation (weeks)")
ax.set_ylabel("Number of markets (of 42)")
ax.set_xticks(LAGS)
ax.set_title("Peak lag per market (log, loo_mean, train)", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
save(fig, "fig5c_peak_lag_counts.png")

# ---------------------------------------------------------------- fig 6: organic vs conventional
sc_c, sc_o = score({**DEFAULT, "type": "conventional"}), score({**DEFAULT, "type": "organic"})
both = sc_c.index.intersection(sc_o.index)
rho_co = stats.spearmanr(sc_c[both], sc_o[both])[0]
fig, ax = plt.subplots(figsize=(9, 8))
ax.scatter(sc_c[both], sc_o[both], s=30, color=BLUE)
lims = [min(sc_c.min(), sc_o.min()) - 0.05, max(sc_c.max(), sc_o.max()) + 0.05]
ax.plot(lims, lims, color=GREY, ls="--", lw=1)
ax.set_xlim(lims); ax.set_ylim(lims)
for m in both:
    ax.annotate(m, (sc_c[m], sc_o[m]), xytext=(3, 2), textcoords="offset points", fontsize=7)
ax.set_xlabel("Conventional alignment (correlation)")
ax.set_ylabel("Organic alignment (correlation)")
ax.set_title(f"Organic vs conventional alignment per metro (train, log, loo_mean)\n"
             f"Spearman {rho_co:.2f}; mean conv {sc_c.mean():.2f}, organic {sc_o.mean():.2f}", loc="left", fontsize=11)
fig.tight_layout()
save(fig, "fig6_organic_vs_conventional.png")
wil = stats.wilcoxon(sc_c[both], sc_o[both])

# ---------------------------------------------------------------- fig 7: drivers
tr = df[(df.Date < TRAIN_END) & df.region.isin(C.markets(df, "metros"))]
vol = tr.pivot_table(index="region", columns="type", values="TotalVolume", aggfunc="mean")
feat_rows = []
fig, axs = plt.subplots(2, 4, figsize=(18, 8.5))
for i, t in enumerate(C.TYPES):
    s = score({**DEFAULT, "type": t})
    P = prices(t, "metros", "train")
    lc = chg(t, "metros", "train", "log")
    F = pd.DataFrame({"log10 mean weekly volume (units)": np.log10(vol[t]),
                      "Mean price (USD)": P.mean(),
                      "Volatility: sd of weekly log change (%)": lc.std(),
                      "Organic share of volume (%)": vol["organic"] / (vol["organic"] + vol["conventional"]) * 100}).loc[s.index]
    for j, col in enumerate(F.columns):
        ax = axs[i, j]
        ax.scatter(F[col], s, s=26, color=BLUE if t == "conventional" else ORANGE)
        r_s, p_s = stats.spearmanr(F[col], s)
        r_p, p_p = stats.pearsonr(F[col], s)
        b = np.polyfit(F[col], s, 1)
        xs = np.linspace(F[col].min(), F[col].max(), 10)
        ax.plot(xs, np.polyval(b, xs), color=BLACK, lw=1)
        for m in list(s.index[:2]) + list(s.index[-3:]):
            ax.annotate(m, (F.loc[m, col], s[m]), xytext=(3, 2), textcoords="offset points", fontsize=7)
        ax.set_xlabel(col)
        ax.set_ylabel(f"{t.capitalize()} alignment")
        ax.set_title(f"Spearman {r_s:.2f} (p={p_s:.3f}), Pearson {r_p:.2f}", fontsize=10, loc="left")
        feat_rows.append({"type": t, "feature": col, "spearman": r_s, "spearman_p": p_s, "pearson": r_p, "pearson_p": p_p})
fig.suptitle("What explains alignment? (metros, train period, default variant)", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "fig7_drivers.png")
drivers = pd.DataFrame(feat_rows)
drivers.to_csv(HERE / "drivers.csv", index=False)

# ---------------------------------------------------------------- clusters among non-aligned markets
c = chg("conventional", "metros", "train", "log")
corr = c.corr()
extra = []
ny = [m for m in ["Albany", "BuffaloRochester", "Syracuse"] if m in c.columns]
if len(ny) == 3:
    pairs = [corr.loc[a, b] for i, a in enumerate(ny) for b in ny[i + 1:]]
    extra.append({"what": "mean pairwise corr within Albany/BuffaloRochester/Syracuse", "value": np.mean(pairs)})
    extra.append({"what": "mean corr of those 3 with the other 39 metros",
                  "value": corr.loc[ny, [m for m in c.columns if m not in ny]].values.mean()})
    extra.append({"what": "mean pairwise corr among all 42 metros", "value": corr.values[np.triu_indices(42, 1)].mean()})
bot = list(sc_c.index[-14:])
extra.append({"what": "mean pairwise corr within bottom-14 conventional", "value": corr.loc[bot, bot].values[np.triu_indices(14, 1)].mean()})
extra.append({"what": "mean corr bottom-14 with top-14", "value": corr.loc[bot, list(sc_c.index[:14])].values.mean()})
extra.append({"what": "organic vs conventional Spearman of alignment", "value": rho_co})
extra.append({"what": "Wilcoxon p, conv vs organic score", "value": wil.pvalue})
pd.DataFrame(extra).to_csv(HERE / "extras.csv", index=False)
print(pd.DataFrame(extra).to_string())
print("done")
