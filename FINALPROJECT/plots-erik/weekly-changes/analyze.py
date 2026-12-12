"""weekly-changes: per-week distribution of price changes across markets.

Run from plots-erik/:  uv run python weekly-changes/analyze.py [--set type=organic]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (TOTAL, calendar, changes, load, out_dir, split_dates, sweep,
                    variant_slug, wide)

GRID = {
    "type": ["conventional", "organic"],
    "measure": ["diff", "log"],
    "market_set": ["metros", "macro", "all"],
}
# Per-variant figures only for this subset (summary figures cover every variant).
DETAIL = lambda v: v["measure"] == "diff" and v["market_set"] in ("metros", "macro")

SYNC_Q = 0.75      # |median change| above this quantile (pre-test weeks) ...
SYNC_AGREE = 0.80  # ... and at least this share of markets moving the same way
IDIO_Q = 0.15      # idiosyncratic = lowest-agreement weeks (pre-test quantile)

C_BOX, C_MED, C_TOT = "#BBBBBB", "#D55E00", "#0072B2"
C_VAL, C_TEST = "#E69F00", "#555555"
C_TYPE = {"conventional": "#0072B2", "organic": "#009E73"}
UNIT = {"diff": "USD", "log": "%"}
MONTHS = list("JFMAMJJASOND")
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

df = load()
FIG = out_dir(__file__)
HERE = Path(__file__).resolve().parent
VAL_START, TEST_START = split_dates(df)
CAL = calendar(df)
PRE = CAL < TEST_START  # train + validation: all thresholds/seasonal stats use only these


def total_series(avocado_type):
    s = df[(df["type"] == avocado_type) & (df["region"] == TOTAL)].set_index("Date")["AveragePrice"]
    # Data artefact: organic TotalUS price is a constant 1.00 placeholder for 6 weeks in
    # Jul-Aug 2015 (all macro regions are normal then); treat as missing.
    s = s.where(~((s == 1.00) & (s.index >= "2015-07-01") & (s.index <= "2015-08-31")))
    return s.reindex(CAL).to_frame(TOTAL)


def shade(ax, label=True):
    ax.axvspan(VAL_START, TEST_START, color=C_VAL, alpha=0.15, lw=0)
    ax.axvspan(TEST_START, CAL[-1] + pd.Timedelta(days=4), color=C_TEST, alpha=0.15, lw=0)
    if label:
        top = ax.get_ylim()[1]
        ax.text(VAL_START, top, " validation", va="top", fontsize=9, color="#8a5a00")
        ax.text(TEST_START, top, " test", va="top", fontsize=9, color=C_TEST)


def draw_boxes(ax, chg, med, tot, width=5.0, ylim=None):
    dates = [d for d in chg.index if chg.loc[d].notna().sum() > 1]
    data = [chg.loc[d].dropna().values for d in dates]
    ax.boxplot(data, positions=mdates.date2num(dates), widths=width, patch_artist=True,
               manage_ticks=False, whis=1.5,
               boxprops=dict(facecolor=C_BOX, edgecolor="#555", lw=0.6),
               medianprops=dict(color="#555", lw=0.8),
               whiskerprops=dict(color="#777", lw=0.6), capprops=dict(lw=0),
               flierprops=dict(marker=".", ms=2, mfc="#888", mec="none", alpha=0.5))
    ax.xaxis_date()
    ax.plot(med.index, med.values, color=C_MED, lw=1.4, label="cross-market median")
    ax.plot(tot.index, tot.values, color=C_TOT, lw=1.0, marker="o", ms=2.5, label="TotalUS change")
    ax.axhline(0, color="k", lw=0.5)
    if ylim:
        ax.set_ylim(*ylim)


def robust_ylim(chg):
    v = chg.stack().values
    lo, hi = np.nanpercentile(v, [0.5, 99.5])
    pad = 0.1 * (hi - lo)
    return lo - pad, hi + pad


def fig_wide(v, chg, med, tot, title):
    fig, ax = plt.subplots(figsize=(28, 6.5))
    draw_boxes(ax, chg, med, tot, ylim=robust_ylim(chg))
    shade(ax)
    ax.set_xlim(CAL[0], CAL[-1] + pd.Timedelta(days=8))
    ax.set_ylabel(f"Weekly price change ({UNIT[v['measure']]})")
    ax.set_xlabel("Week (Sunday)")
    ax.set_title(f"{title}: one box per week = distribution over {chg.shape[1]} markets "
                 f"(extreme outliers clipped from view)")
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / f"wide_{variant_slug(v)}.png", dpi=150)
    plt.close(fig)


def fig_years(v, chg, med, tot, title):
    years = sorted(set(CAL.year))
    ylim = robust_ylim(chg)
    fig, axes = plt.subplots(len(years), 1, figsize=(16, 3.3 * len(years)), sharey=True)
    for ax, y in zip(axes, years):
        sel = CAL.year == y
        draw_boxes(ax, chg[sel], med[sel], tot[sel], width=4.2, ylim=ylim)
        ax.set_xlim(pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31))
        shade(ax, label=False)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_ylabel(f"{y}\nchange ({UNIT[v['measure']]})")
    axes[0].legend(loc="lower left", ncol=2, fontsize=9)
    axes[0].set_title(f"{title}: per-year view (orange band = validation, grey = test)")
    axes[-1].set_xlabel("Month")
    fig.tight_layout()
    fig.savefig(FIG / f"years_{variant_slug(v)}.png", dpi=150)
    plt.close(fig)


def fig_sync(v, med, iqr, agree, sync, idio, title):
    fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    ax = axes[0]
    ax.bar(med.index, med.values, width=5, color=np.where(sync, C_MED, "#999999"))
    ax.set_ylabel(f"Median change ({UNIT[v['measure']]})")
    ax.set_title(f"{title}: dispersion and synchrony "
                 f"(orange bars = synchronised weeks, n={int(sync.sum())})")
    axes[1].plot(iqr.index, iqr.values, color=C_TYPE[v["type"]], lw=1.2)
    axes[1].set_ylabel(f"IQR across markets ({UNIT[v['measure']]})")
    a = axes[2]
    a.plot(agree.index, agree.values, color="#444", lw=1.0)
    a.scatter(agree.index[sync], agree[sync], color=C_MED, s=22, zorder=3, label="synchronised")
    a.scatter(agree.index[idio], agree[idio], color="#0072B2", s=22, marker="v", zorder=3,
              label="idiosyncratic (lowest agreement)")
    a.axhline(SYNC_AGREE, color=C_MED, ls=":", lw=1)
    a.set_ylabel("Agreement share\n(markets moving with median)")
    a.set_ylim(0.3, 1.02)
    a.legend(loc="lower left", ncol=2, fontsize=9)
    a.set_xlabel("Week (Sunday)")
    for ax in axes:
        shade(ax, label=False)
    fig.tight_layout()
    fig.savefig(FIG / f"sync_{variant_slug(v)}.png", dpi=150)
    plt.close(fig)


def binned(x, y, q=5):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d["b"] = pd.qcut(d["x"], q, duplicates="drop")
    g = d.groupby("b", observed=True).agg(x=("x", "median"), y=("y", "median"))
    return g["x"], g["y"]


def fig_scatter(v, med, iqr, agree, title):
    period = np.where(CAL >= TEST_START, "test", np.where(CAL >= VAL_START, "validation", "train"))
    col = {"train": C_TYPE[v["type"]], "validation": C_VAL, "test": C_TEST}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, y, lab in [(axes[0], iqr, f"IQR of changes ({UNIT[v['measure']]})"),
                       (axes[1], agree, "Agreement share")]:
        for p in ["train", "validation", "test"]:
            m = period == p
            ax.scatter(med.abs()[m], y[m], s=22, alpha=0.7, color=col[p], label=p)
        bx, by = binned(med.abs()[PRE], y[PRE])
        ax.plot(bx, by, color="k", lw=2, marker="s", ms=5, label="binned median (train+val)")
        rho = med.abs()[PRE].corr(y[PRE], method="spearman")
        ax.set_title(f"Spearman rho (train+val) = {rho:.2f}")
        ax.set_xlabel(f"|Cross-market median change| ({UNIT[v['measure']]})")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=9)
    fig.suptitle(f"{title}: does dispersion depend on the size of the national move?")
    fig.tight_layout()
    fig.savefig(FIG / f"scatter_{variant_slug(v)}.png", dpi=150)
    plt.close(fig)


def fig_season(v, chg, agree, title):
    c = chg[PRE]
    month = c.index.month
    pooled = [c[month == m].stack().dropna().values for m in range(1, 13)]
    ag = [agree[PRE][month == m].dropna().values for m in range(1, 13)]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].boxplot(pooled, showfliers=False, patch_artist=True,
                    boxprops=dict(facecolor=C_BOX, edgecolor="#555"),
                    medianprops=dict(color=C_MED, lw=2))
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_ylabel(f"Weekly change ({UNIT[v['measure']]})")
    axes[0].set_title(f"{title}: changes by calendar month (train+val weeks only; "
                      "pooled over markets and years)")
    axes[1].boxplot(ag, showfliers=True, patch_artist=True,
                    boxprops=dict(facecolor="#9ecae1", edgecolor="#555"),
                    medianprops=dict(color=C_MED, lw=2))
    axes[1].set_ylabel("Agreement share per week")
    axes[1].set_xticks(range(1, 13), MONTHS)
    axes[1].set_xlabel("Month (J = January)")
    axes[1].set_ylim(0.3, 1.02)
    fig.tight_layout()
    fig.savefig(FIG / f"season_{variant_slug(v)}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- per-variant analysis
rows, store = [], {}
wcache = {}
for v in sweep(GRID):
    key = (v["type"], v["market_set"])
    if key not in wcache:
        wcache[key] = wide(df, v["type"], market_set=v["market_set"])
    prices = wcache[key]
    chg = changes(prices, v["measure"])
    tot = changes(total_series(v["type"]), v["measure"])[TOTAL]
    med = chg.median(axis=1)
    iqr = chg.quantile(0.75, axis=1) - chg.quantile(0.25, axis=1)
    sgn = np.sign(chg)
    same = sgn.eq(np.sign(med), axis=0) & (sgn != 0)
    nz = (sgn != 0) & chg.notna()
    agree = (same.sum(axis=1) / nz.sum(axis=1)).where(np.sign(med) != 0)
    agree[med.isna()] = np.nan

    thr = med.abs()[PRE].quantile(SYNC_Q)
    sync = ((med.abs() >= thr) & (agree >= SYNC_AGREE)).fillna(False)
    idio = (agree <= agree[PRE].quantile(IDIO_Q)).fillna(False)
    store[variant_slug(v)] = dict(v=v, med=med, iqr=iqr, agree=agree, sync=sync, tot=tot)

    title = f"{v['type'].capitalize()}, {v['measure']}, {v['market_set']}"
    if DETAIL(v):
        fig_wide(v, chg, med, tot, title)
        fig_years(v, chg, med, tot, title)
        fig_sync(v, med, iqr, agree, sync, idio, title)
        fig_scatter(v, med, iqr, agree, title)
        fig_season(v, chg, agree, title)

    pre = PRE
    month = CAL.month
    mon_ag = agree[pre].groupby(month[pre]).mean()
    top = med.abs()[sync].sort_values(ascending=False).head(5).index
    rows.append({
        **v, "n_markets": chg.shape[1], "n_weeks": int(med.notna().sum()),
        "median_iqr_pre": iqr[pre].median(),
        "median_abs_med_pre": med.abs()[pre].median(),
        "iqr_to_absmed": iqr[pre].median() / med.abs()[pre].median(),
        "mean_agree_pre": agree[pre].mean(),
        "median_agree_pre": agree[pre].median(),
        "share_sync_pre": sync[pre].mean(),
        "n_sync_all": int(sync.sum()),
        "rho_absmed_iqr": med.abs()[pre].corr(iqr[pre], method="spearman"),
        "rho_absmed_agree": med.abs()[pre].corr(agree[pre], method="spearman"),
        "match_totalus_sign": (np.sign(med) == np.sign(tot))[pre & med.notna().values & tot.notna().values].mean(),
        "best_month": int(mon_ag.idxmax()), "best_month_agree": mon_ag.max(),
        "worst_month": int(mon_ag.idxmin()), "worst_month_agree": mon_ag.min(),
        "top_sync_dates": ";".join(d.strftime("%Y-%m-%d") for d in top),
    })
    print("done", variant_slug(v), flush=True)

res = pd.DataFrame(rows)
res.to_csv(HERE / "results.csv", index=False)

# ---------------------------------------------------------------- summary figures
slugs = list(store)
lab = lambda s: f"{store[s]['v']['type'][:4]}/{store[s]['v']['measure']}/{store[s]['v']['market_set']}"

# S1: variant x metric heatmap
metrics = [("mean_agree_pre", "mean agreement"), ("share_sync_pre", "share synchronised weeks"),
           ("rho_absmed_iqr", "rho(|median|, IQR)"), ("rho_absmed_agree", "rho(|median|, agreement)"),
           ("match_totalus_sign", "sign match TotalUS"), ("iqr_to_absmed", "IQR / |median|"),
           ("worst_month_agree", "lowest monthly agreement"), ("best_month_agree", "highest monthly agreement")]
M = res[[m for m, _ in metrics]].values
Z = (M - M.mean(0)) / (M.std(0) + 1e-9)
fig, ax = plt.subplots(figsize=(13, 0.55 * len(res) + 2.5))
ax.imshow(Z, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_xticks(range(len(metrics)), [l for _, l in metrics], rotation=30, ha="right")
ax.set_yticks(range(len(res)), [lab(s) for s in slugs])
ax.set_title("Headline statistics per variant (train+val weeks; colour = z-score within column)")
fig.tight_layout()
fig.savefig(FIG / "summary_heatmap.png", dpi=150)
plt.close(fig)

# S2: agreement distribution per variant
fig, ax = plt.subplots(figsize=(13, 5.5))
order = sorted(slugs, key=lambda s: (store[s]["v"]["market_set"], store[s]["v"]["measure"], store[s]["v"]["type"]))
data = [store[s]["agree"][PRE].dropna().values for s in order]
bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color="k", lw=2), flierprops=dict(ms=2))
for patch, s in zip(bp["boxes"], order):
    patch.set_facecolor(C_TYPE[store[s]["v"]["type"]])
    patch.set_alpha(0.75)
ax.set_xticks(range(1, len(order) + 1), [lab(s) for s in order], rotation=40, ha="right")
ax.set_ylabel("Weekly agreement share")
ax.axhline(0.5, color="k", ls=":", lw=0.8)
ax.set_title("Agreement share distribution (train+val): blue = conventional, green = organic")
fig.tight_layout()
fig.savefig(FIG / "summary_agreement.png", dpi=150)
plt.close(fig)

# S3: correlation between variants of weekly IQR and of agreement series
if len(slugs) > 1:
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, key, name in [(axes[0], "iqr", "weekly IQR"), (axes[1], "agree", "weekly agreement")]:
        D = pd.DataFrame({lab(s): store[s][key][PRE] for s in order})
        C = D.corr(method="spearman")
        im = ax.imshow(C.values, cmap="viridis", vmin=-0.2, vmax=1)
        ax.set_xticks(range(len(C)), C.columns, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(C)), C.columns, fontsize=8)
        ax.set_title(f"Spearman correlation of {name} across variants")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "summary_variant_correlation.png", dpi=150)
    plt.close(fig)

# S4: raster of synchronised weeks + consensus count per type
types = [t for t in GRID["type"] if any(store[s]["v"]["type"] == t for s in slugs)]
fig, axes = plt.subplots(2 * len(types), 1, figsize=(18, 4.2 * len(types) + 1),
                         gridspec_kw={"height_ratios": [3, 1] * len(types)}, sharex=True)
cons_rows = []
for k, t in enumerate(types):
    ss = [s for s in order if store[s]["v"]["type"] == t]
    ax, ax2 = axes[2 * k], axes[2 * k + 1]
    for i, s in enumerate(ss):
        d = store[s]["sync"]
        ax.scatter(d.index[d], np.full(int(d.sum()), i), color=C_MED, s=25, marker="|")
    ax.set_yticks(range(len(ss)), [lab(s) for s in ss], fontsize=9)
    ax.set_title(f"{t.capitalize()}: weeks flagged as synchronised (strong national move, "
                 f">= {SYNC_AGREE:.0%} of markets agree)")
    cnt = sum(store[s]["sync"].astype(int) for s in ss)
    ax2.bar(cnt.index, cnt.values, width=5, color=C_TYPE[t])
    ax2.set_ylabel("variants\nflagging")
    for a in (ax, ax2):
        shade(a, label=False)
    ref = store[ss[0]]["tot"]
    for d in cnt[cnt == cnt.max()].index if cnt.max() > 0 else []:
        pass
    for d, n in cnt.sort_values(ascending=False).head(12).items():
        cons_rows.append({"type": t, "date": d.date(), "n_variants_flagging": int(n), "n_variants": len(ss)})
axes[-1].set_xlabel("Week (Sunday); orange = validation, grey = test")
fig.tight_layout()
fig.savefig(FIG / "summary_sync_raster.png", dpi=150)
plt.close(fig)
pd.DataFrame(cons_rows).to_csv(HERE / "consensus_sync_weeks.csv", index=False)

print(res.drop(columns=["top_sync_dates"]).round(3).to_string())
print(pd.DataFrame(cons_rows).to_string())
