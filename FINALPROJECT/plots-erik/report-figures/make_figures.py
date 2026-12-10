"""Figures for the report's data-understanding, preprocessing and evaluation sections.

    uv run python report-figures/make_figures.py      # from plots-erik/

Writes report-figures/figures/*.png and prints the numbers quoted in the
figure texts. Descriptive only: no modelling choice is made here, and the
stationarity statistics use train weeks only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from statsmodels.tsa.stattools import acf, adfuller

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import MACRO, STATE_LEVEL, TOTAL, calendar, changes, load, markets, out_dir, split_dates, wide  # noqa: E402

BLUE, ORANGE, GREEN, VERM, SKY, PINK, GREY = ("#0072B2", "#E69F00", "#009E73", "#D55E00",
                                              "#56B4E9", "#CC79A7", "#7f7f7f")
TYPE_COL = {"conventional": BLUE, "organic": GREEN}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})

LOOKBACK, HORIZON = 24, 4          # as in forecasting_algorithms_features.ipynb
N_FOLDS, CV_START_FRAC = 4, 0.6    # as in trend-feature/analyze.py
HAMPEL_WINDOW, HAMPEL_SIGMA = 12, 3  # as in preprocessing.ipynb (applied there to volume)

df = load()
CAL = calendar(df)
TRAIN_END, VAL_END = split_dates(df)
TI, VI = CAL.get_loc(TRAIN_END), CAL.get_loc(VAL_END)
OUT = out_dir(__file__)
METROS = markets(df, "metros")
LEVELS = [("national", [TOTAL]), ("macro regions", MACRO), ("state areas", STATE_LEVEL),
          ("metros", METROS)]
PLACEHOLDER = df[(df.region == TOTAL) & (df.type == "organic") & (df.AveragePrice == 1.0)].Date


def level_of(region: str) -> str:
    return next(name for name, members in LEVELS if region in members)


def shade_splits(ax, label=True):
    ax.axvspan(TRAIN_END, VAL_END, color=ORANGE, alpha=0.12, lw=0)
    ax.axvspan(VAL_END, CAL[-1] + pd.Timedelta(days=7), color=VERM, alpha=0.10, lw=0)
    if label:
        top = ax.get_ylim()[1]
        for x, txt in [(TRAIN_END, "validation"), (VAL_END, "test")]:
            ax.text(x + pd.Timedelta(days=4), top, txt, va="top", fontsize=8, color=GREY)


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- D1 coverage
def fig_coverage():
    order = [r for _, members in LEVELS for r in members]
    fig, axes = plt.subplots(1, 2, figsize=(13, 10), sharey=True)
    cmap = ListedColormap(["#e3e3e3", VERM, ORANGE])
    for ax, t in zip(axes, ["conventional", "organic"]):
        present = df[df.type == t].pivot(index="region", columns="Date", values="AveragePrice")
        present = present.reindex(index=order, columns=CAL)
        grid = np.where(present.isna(), 1, 0)
        if t == "organic":
            grid[order.index(TOTAL), CAL.isin(PLACEHOLDER)] = 2
        ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest",
                  extent=(-0.5, len(CAL) - 0.5, len(order) - 0.5, -0.5))
        row = 0
        for name, members in LEVELS:
            row += len(members)
            if row < len(order):
                ax.axhline(row - 0.5, color="black", lw=0.8)
        for i in (TI, VI):
            ax.axvline(i - 0.5, color="black", lw=1, ls="--")
        for x0, x1, txt in [(0, TI, f"train\n{TI} weeks"), (TI, VI, f"val\n{VI - TI}"),
                            (VI, len(CAL), f"test\n{len(CAL) - VI}")]:
            ax.text((x0 + x1) / 2, -1.2, txt, ha="center", va="bottom", fontsize=8)
        years = [i for i, d in enumerate(CAL) if d.month == 1 and d.day <= 7]
        ax.set_xticks(years, [CAL[i].year for i in years])
        ax.set_title(t, pad=28, fontweight="bold")
        ax.set_yticks(range(len(order)), order, fontsize=6.5)
        ax.tick_params(axis="y", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    row = 0
    for name, members in LEVELS:
        axes[0].text(-48, row + len(members) / 2 - 0.5, f"{name}\n({len(members)})", ha="right",
                     va="center", fontsize=9, fontweight="bold")
        row += len(members)
    fig.legend(handles=[Patch(color="#e3e3e3", label="price observed"),
                        Patch(color=VERM, label="week missing"),
                        Patch(color=ORANGE, label="placeholder price (exactly 1.00)")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.02))
    fig.suptitle(f"{df.region.nunique()} regions x 2 types = {df.groupby(['region', 'type']).ngroups} weekly "
                 f"series, {len(CAL)} weeks ({CAL[0]:%d %b %Y} - {CAL[-1]:%d %b %Y}):\n"
                 "complete except 3 missing weeks and 6 placeholder prices", fontweight="bold", y=1.0)
    save(fig, "D1_coverage.png")


# ---------------------------------------------------------- D2 distributions
def fig_distributions():
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.55})
    bins = np.arange(0.4, 3.3, 0.05)
    for t, c in TYPE_COL.items():
        p = df[df.type == t].AveragePrice
        a.hist(p, bins=bins, color=c, alpha=0.55, label=f"{t}: median {p.median():.2f} USD")
        a.axvline(p.median(), color=c, lw=1.5)
    a.set_xlabel("Average price per avocado (USD), all 18,249 region-weeks")
    a.set_ylabel("number of region-weeks")
    a.set_title("Organic costs more, and both prices vary widely", loc="left", fontweight="bold")
    a.set_ylim(0, a.get_ylim()[1] * 1.25)
    a.legend(frameon=False, loc="upper right", fontsize=9)

    labels, data, cols = [], [], []
    for name, members in LEVELS:
        for t, c in TYPE_COL.items():
            v = df[(df.type == t) & df.region.isin(members)].TotalVolume
            labels.append(f"{name}, {t}")
            data.append(np.log10(v[v > 0]))
            cols.append(c)
    bp = b.boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False)
    for patch, c in zip(bp["boxes"], cols):
        patch.set(facecolor=c, alpha=0.55)
    for med in bp["medians"]:
        med.set(color="black")
    b.set_yticks(range(1, len(labels) + 1), labels, fontsize=8.5)
    b.invert_yaxis()
    ticks = range(3, 9)
    b.set_xticks(list(ticks), [f"$10^{k}$" for k in ticks])
    b.set_xlabel("avocados sold per week (log scale)")
    b.set_title("Weekly volumes span five orders of magnitude", loc="left", fontweight="bold")
    save(fig, "D2_distributions.png")


# ------------------------------------------------------ D3 national over time
def fig_national():
    nat = df[df.region == TOTAL].pivot(index="Date", columns="type", values=["AveragePrice", "TotalVolume"])
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    for t, c in TYPE_COL.items():
        p = nat["AveragePrice"][t].copy()
        if t == "organic":
            ph = p[p.index.isin(PLACEHOLDER)]
            p[p.index.isin(PLACEHOLDER)] = np.nan
            a.plot(ph.index, ph, "x", color=ORANGE, ms=6, label="organic placeholder weeks (1.00)")
        a.plot(p.index, p, color=c, lw=1.8, label=f"{t}")
        b.plot(nat.index, nat["TotalVolume"][t] / 1e6, color=c, lw=1.6, label=t)
    a.set_ylabel("USD per avocado")
    a.set_title("National (TotalUS) price and volume", loc="left", fontweight="bold")
    a.legend(frameon=False, ncol=3, loc="upper left")
    b.set_yscale("log")
    b.set_ylabel("million avocados / week\n(log scale)")
    b.legend(frameon=False, loc="center left")
    for ax in (a, b):
        shade_splits(ax, label=ax is a)
    b.set_xlabel("week")
    save(fig, "D3_national_over_time.png")


# -------------------------------------------------------- P1 hierarchy check
def fig_hierarchy():
    vol = df.pivot_table(index="Date", columns=["type", "region"], values="TotalVolume")
    ratios = {t: vol[t][MACRO].sum(axis=1) / vol[t][TOTAL] for t in ["conventional", "organic"]}
    all_r = pd.concat(ratios.values())
    metro_share = {t: (vol[t][METROS].sum(axis=1) / vol[t][TOTAL]).median() for t in ratios}
    print(f"P1 macro/Total ratio min {all_r.min():.6f} max {all_r.max():.6f} over {len(all_r)} type-weeks; "
          f"metros cover median {metro_share['conventional']:.0%} conv / {metro_share['organic']:.0%} org of TotalUS")

    fig, ax = plt.subplots(figsize=(12, 4.8))
    t = "conventional"
    stack = vol[t][MACRO] / 1e6
    cols = plt.get_cmap("tab20c")(np.linspace(0, 0.75, len(MACRO)))
    ax.stackplot(stack.index, stack.T.to_numpy(), labels=MACRO, colors=cols, alpha=0.9)
    ax.plot(vol.index, vol[t][TOTAL] / 1e6, color="black", lw=1.4, ls="--", label="TotalUS (reported)")
    ax.set_ylabel("million conventional avocados / week")
    ax.set_title("The 8 macro regions add up exactly to TotalUS, so mixing levels counts sales twice",
                 loc="left", fontweight="bold")
    ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper left")
    ax.set_ylim(0, stack.sum(axis=1).max() * 1.25)
    fig.text(0.01, -0.02,
            f"sum of macro regions / TotalUS = {all_r.min():.4f} to {all_r.max():.4f} in all {len(all_r)} "
            f"type-weeks\nthe 42 metros cover about {metro_share['conventional']:.0%} (conventional) and "
            f"{metro_share['organic']:.0%} (organic) of national volume\n"
            "-> forecasting and descriptive analyses use one level: the 42 metros",
            ha="left", va="top", fontsize=9.5,
            bbox=dict(facecolor="white", edgecolor=GREY, boxstyle="round,pad=0.4"))
    save(fig, "P1_hierarchy_check.png")


# ----------------------------------------------------------- P2 data cleaning
def hampel_flags(s: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    med = s.rolling(HAMPEL_WINDOW, center=True, min_periods=HAMPEL_WINDOW // 2).median()
    mad = (s - med).abs().rolling(HAMPEL_WINDOW, center=True, min_periods=HAMPEL_WINDOW // 2).median()
    band = HAMPEL_SIGMA * 1.4826 * mad
    return (s - med).abs() > band, med, band


def fig_cleaning():
    fig, axes = plt.subplots(3, 1, figsize=(12, 10.5))

    # a) placeholder
    a = axes[0]
    tot = df[(df.region == TOTAL) & (df.type == "organic")].set_index("Date").AveragePrice.reindex(CAL)
    med = wide(df, "organic").median(axis=1)
    win = (CAL >= "2015-03-01") & (CAL <= "2015-12-31")
    a.plot(CAL[win], med[win], color=GREY, lw=1.5, label="median of the 42 metros (organic)")
    a.plot(CAL[win], tot[win], color=GREEN, lw=1.8, label="TotalUS organic, as reported")
    a.scatter(PLACEHOLDER, [1.0] * len(PLACEHOLDER), color=ORANGE, zorder=5, s=30,
              label="exactly 1.00 for 6 weeks")
    gap = med[CAL.isin(PLACEHOLDER)].mean()
    a.set_title(f"a) Placeholder: organic TotalUS is exactly 1.00 from {PLACEHOLDER.min():%d %b} to "
                f"{PLACEHOLDER.max():%d %b %Y} (median city: {gap:.2f})\n    ->  TotalUS is dropped from modelling; where it is shown, these weeks are set to missing",
                loc="left", fontweight="bold", fontsize=10)
    a.set_ylabel("USD per avocado")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")

    # b) missing weeks
    b = axes[1]
    s = wide(df, "organic", market_set="all")["WestTexNewMexico"]
    b.plot(CAL, s, color=GREEN, lw=1.3)
    miss = CAL[s.isna()]
    for d in miss:
        b.axvline(d, color=VERM, lw=2, alpha=0.8)
    b.set_title(f"b) Missing weeks: only organic WestTexNewMexico has gaps ({', '.join(f'{d:%d %b %Y}' for d in miss)})"
                "  ->  left missing; windows that touch a gap are skipped",
                loc="left", fontweight="bold", fontsize=10)
    b.set_ylabel("USD per avocado")
    shade_splits(b)

    # c) Hampel outliers on price
    c = axes[2]
    flags = {}
    for t in ["conventional", "organic"]:
        w = wide(df, t)
        for m in w.columns:
            flags[(t, m)] = hampel_flags(w[m])[0].sum()
    fl = pd.Series(flags)
    worst = fl.idxmax()
    t, m = worst
    s = wide(df, t)[m]
    f, mm, band = hampel_flags(s)
    c.fill_between(CAL, mm - band, mm + band, color=SKY, alpha=0.3, lw=0,
                   label=f"rolling median ± {HAMPEL_SIGMA}·MAD band ({HAMPEL_WINDOW} weeks)")
    c.plot(CAL, s, color=TYPE_COL[t], lw=1.2, label=f"{m}, {t}")
    c.scatter(CAL[f], s[f], color=VERM, zorder=5, s=25, label="flagged by Hampel filter")
    share = fl.sum() / sum(wide(df, tt).notna().sum().sum() for tt in ["conventional", "organic"])
    c.set_title(f"c) Outliers: the Hampel filter flags {fl.sum()} of the metro price-weeks ({share:.1%}); "
                f"most-flagged series shown\n    ->  kept: they are real price moves (spikes and level shifts) "
                "that a forecast has to handle", loc="left", fontweight="bold", fontsize=10)
    c.set_ylabel("USD per avocado")
    c.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    shade_splits(c, label=False)
    print(f"P2 Hampel price flags: total {fl.sum()}, share {share:.2%}, series with >0: {(fl > 0).sum()}/{len(fl)}, "
          f"worst {worst} ({fl.max()})")
    fig.tight_layout(h_pad=2.2)
    save(fig, "P2_cleaning.png")


# ------------------------------------------------ P3 levels vs weekly changes
def fig_levels_changes():
    w = wide(df, "conventional")
    tr = w[w.index < TRAIN_END]
    ch = changes(tr, "diff")
    nlags = 12
    acf_lv = np.array([acf(tr[m].dropna(), nlags=nlags)[1:] for m in tr.columns])
    acf_ch = np.array([acf(ch[m].dropna(), nlags=nlags)[1:] for m in ch.columns])
    adf_lv = np.array([adfuller(tr[m].dropna(), autolag="AIC")[1] for m in tr.columns])
    adf_ch = np.array([adfuller(ch[m].dropna(), autolag="AIC")[1] for m in ch.columns])
    neg = (acf_ch[:, 0] < 0).sum()
    print(f"P3 ADF p<0.05: levels {(adf_lv < 0.05).sum()}/42, changes {(adf_ch < 0.05).sum()}/42; "
          f"lag-1 ACF of changes median {np.median(acf_ch[:, 0]):.2f}, negative in {neg}/42")

    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.8, 1], hspace=0.35, wspace=0.22)
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    for m in tr.columns:
        a.plot(tr.index, tr[m], color=GREY, lw=0.5, alpha=0.5)
        b.plot(ch.index, ch[m], color=GREY, lw=0.5, alpha=0.5)
    a.plot(tr.index, tr.median(axis=1), color=BLUE, lw=2, label="median metro")
    b.plot(ch.index, ch.median(axis=1), color=BLUE, lw=1.5)
    a.set_title(f"Price level: drifts, no fixed mean (ADF test rejects a unit root in "
                f"{(adf_lv < 0.05).sum()}/42 metros)", loc="left", fontweight="bold", fontsize=10)
    b.set_title(f"Weekly change: fluctuates around 0 (ADF rejects in {(adf_ch < 0.05).sum()}/42)",
                loc="left", fontweight="bold", fontsize=10)
    a.set_ylabel("USD per avocado")
    b.set_ylabel("USD change vs last week")
    a.legend(frameon=False, loc="upper left")
    import matplotlib.dates as mdates
    for ax in (a, b):
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    lags = np.arange(1, nlags + 1)
    for arr, col, lab in [(acf_lv, BLUE, "price level"), (acf_ch, VERM, "weekly change")]:
        c.fill_between(lags, np.percentile(arr, 25, axis=0), np.percentile(arr, 75, axis=0), color=col, alpha=0.2)
        c.plot(lags, np.median(arr, axis=0), "o-", color=col, label=lab)
    c.axhline(0, color="black", lw=0.8)
    c.axhspan(-1.96 / np.sqrt(len(tr)), 1.96 / np.sqrt(len(tr)), color=GREY, alpha=0.15, lw=0,
              label="95 % band for no autocorrelation")
    c.set_xticks(lags)
    c.set_xlabel("lag (weeks)")
    c.set_ylabel("autocorrelation (median and middle half of 42 metros)")
    c.set_title(f"Levels remember for months; changes\nreverse next week (lag 1 < 0 in {neg}/42)",
                loc="left", fontweight="bold", fontsize=10)
    c.legend(frameon=False)
    fig.suptitle("Conventional, 42 metros, train weeks: models are trained on changes relative to the "
                 "last price, not on levels", fontweight="bold", y=0.99)
    save(fig, "P3_levels_vs_changes.png")


# --------------------------------------------------- P6 split and windowing
def count_windows(regions, types):
    counts = {"train": 0, "validation": 0, "test": 0}
    for t in types:
        w = wide(df, t, market_set="all")
        for m in regions:
            v = w[m].to_numpy()
            for j in range(LOOKBACK, len(CAL) - HORIZON + 1):
                if np.isnan(v[j - LOOKBACK:j + HORIZON]).any():
                    continue
                first, last = j, j + HORIZON - 1
                if last < TI:
                    counts["train"] += 1
                elif first >= TI and last < VI:
                    counts["validation"] += 1
                elif first >= VI:
                    counts["test"] += 1
    return counts


def fig_split():
    regions = markets(df, "all")
    cnt = count_windows(regions, ["conventional", "organic"])
    print("P6 windows (all regions except TotalUS, both types):", cnt)

    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 6.2), gridspec_kw={"height_ratios": [0.6, 1.6]})
    parts = [(0, TI, "train", BLUE), (TI, VI, "validation", ORANGE), (VI, len(CAL), "test", VERM)]
    for x0, x1, name, col in parts:
        a.barh(0, x1 - x0, left=x0, color=col, alpha=0.75, height=0.6)
        if name == "train":
            a.text((x0 + x1) / 2, 0, f"{name}\n{x1 - x0} weeks · {cnt[name]:,} windows", ha="center",
                   va="center", color="white", fontweight="bold", fontsize=9)
        else:
            a.text((x0 + x1) / 2, 0, name, ha="center", va="center", color="white", fontweight="bold", fontsize=9)
            a.text((x0 + x1) / 2, 0.36, f"{x1 - x0} weeks\n{cnt[name]:,} windows", ha="center",
                   va="bottom", fontsize=8)
    for i in (0, TI, VI):
        a.text(i, -0.45, f"{CAL[i]:%d %b %Y}", ha="center", va="top", fontsize=8)
    a.text(len(CAL), -0.45, f"{CAL[-1]:%d %b %Y}", ha="center", va="top", fontsize=8)
    a.set_xlim(-2, len(CAL) + 2)
    a.set_ylim(-0.9, 0.75)
    a.axis("off")
    a.set_title("Chronological 80 / 10 / 10 split of the weekly calendar, same for every series",
                loc="left", fontweight="bold")

    s = wide(df, "conventional")["Chicago"]
    origin = CAL.get_loc(pd.Timestamp("2016-10-30"))
    b.plot(CAL, s, color=GREY, lw=1.2, label="Chicago, conventional")
    b.plot(CAL[origin - LOOKBACK:origin], s.iloc[origin - LOOKBACK:origin], color=BLUE, lw=2.4,
           label=f"input: last {LOOKBACK} weekly prices")
    b.plot(CAL[origin:origin + HORIZON], s.iloc[origin:origin + HORIZON], "o-", color=ORANGE, lw=2.4,
           label=f"target: next {HORIZON} prices (as change vs last input price)")
    b.hlines(s.iloc[origin - 1], CAL[origin - 1], CAL[origin + HORIZON - 1], color=BLUE, ls=":", lw=1.5,
             label="naive benchmark: last price repeated")
    b.axvline(TRAIN_END, color="black", ls="--", lw=1)
    b.axvline(VAL_END, color="black", ls="--", lw=1)
    shade_splits(b)
    b.set_ylabel("USD per avocado")
    b.set_title("One sliding window. Windows are built per series; a window belongs to the split that holds "
                "its whole 4-week target\n(inputs may reach back into the previous split; windows touching a "
                "missing week are skipped)", loc="left", fontsize=9.5)
    b.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, "P6_split_and_windows.png")


# ----------------------------------------------------------- E1 CV scheme
def fig_cv():
    edges = np.linspace(CV_START_FRAC * TI, TI, N_FOLDS + 1).round().astype(int)
    rows = [(f"CV fold {k + 1}", edges[k], edges[k + 1]) for k in range(N_FOLDS)]
    rows += [("validation", TI, VI), ("final test (once)", VI, len(CAL))]
    print("E1 fold edges (week index):", edges.tolist())
    fig, ax = plt.subplots(figsize=(12, 3.6))
    for i, (name, e0, e1) in enumerate(rows):
        y = len(rows) - 1 - i
        fit_end = e0 if name != "final test (once)" else VI
        ax.barh(y, fit_end, color=BLUE, alpha=0.7, height=0.55)
        ax.barh(y, e1 - e0, left=e0, color=VERM if "test" in name else ORANGE, alpha=0.85, height=0.55)
        ax.text(-3, y, name, ha="right", va="center", fontsize=9)
        ax.text(e1 + 1, y, f"{CAL[e0]:%b %Y} - {CAL[e1 - 1]:%b %Y}", va="center", fontsize=8, color=GREY)
    ax.axvline(TI, color="black", ls="--", lw=1)
    ax.axvline(VI, color="black", ls="--", lw=1)
    years = [i for i, d in enumerate(CAL) if d.month == 1 and d.day <= 7]
    ax.set_xticks(years, [CAL[i].year for i in years])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, len(CAL) + 30)
    ax.legend(handles=[Patch(color=BLUE, alpha=0.7, label="fit on these weeks"),
                       Patch(color=ORANGE, alpha=0.85, label="evaluate (MAE vs naive)"),
                       Patch(color=VERM, alpha=0.85, label="final test, used once")],
              frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.12))
    ax.set_title("Evaluation plan: expanding-window CV inside the training period, then validation, "
                 "then one final test", loc="left", fontweight="bold")
    save(fig, "E1_evaluation_scheme.png")


if __name__ == "__main__":
    fig_coverage()
    fig_distributions()
    fig_national()
    fig_hierarchy()
    fig_cleaning()
    fig_levels_changes()
    fig_split()
    fig_cv()
