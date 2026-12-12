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


# ----------------------------------------------- D5 stack plot: PLUs and bags
STACK = [("small", "PLU 4046 small", "#0072B2"), ("large", "PLU 4225 large", "#56B4E9"),
         ("xlarge", "PLU 4770 extra large", "#009E73"), ("SmallBags", "small bags", "#E69F00"),
         ("LargeBags", "large bags", "#D55E00"), ("XLargeBags", "extra-large bags", "#CC79A7")]


def fig_stack_plu():
    nat = df[df.region == TOTAL]
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    for j, t in enumerate(["conventional", "organic"]):
        s = nat[nat.type == t].set_index("Date").sort_index()
        parts = np.array([s[c].to_numpy() for c, _, _ in STACK])
        cols = [c for _, _, c in STACK]
        a, b = axes[0, j], axes[1, j]
        a.stackplot(s.index, parts / 1e6, labels=[l for _, l, _ in STACK], colors=cols, alpha=0.9)
        a.set_title(f"{t}: national weekly sales by size (PLU) and bag type", loc="left",
                    fontweight="bold", fontsize=10)
        a.set_ylabel("million avocados / week")
        b.stackplot(s.index, 100 * parts / parts.sum(0), colors=cols, alpha=0.9)
        b.set_ylabel("share of weekly volume (%)")
        b.set_ylim(0, 100)
        first, last = s.iloc[:52], s.iloc[-52:]
        bag0 = first.TotalBags.sum() / first.TotalVolume.sum()
        bag1 = last.TotalBags.sum() / last.TotalVolume.sum()
        b.set_title(f"bagged share: {bag0:.0%} (first 52 weeks) -> {bag1:.0%} (last 52 weeks)",
                    loc="left", fontsize=9.5)
        print(f"D5 {t} bagged share {bag0:.1%} -> {bag1:.1%}")
    import matplotlib.dates as mdates
    for ax in axes.flat:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    fig.text(0.01, -0.01, "PLU 4046 + 4225 + 4770 + small, large and extra-large bags add up to Total Volume "
             "(within 0.4 %). Bags are a packaging channel, not a fruit size.", fontsize=9)
    fig.tight_layout()
    save(fig, "D5_stack_plu_bags.png")


# ------------------------------------------------ D6 organic share of sales
def fig_organic_share():
    nat = df[df.region == TOTAL].pivot(index="Date", columns="type", values="TotalVolume").sort_index()
    share = 100 * nat["organic"] / nat.sum(axis=1)
    y0, y1 = share.iloc[:52].mean(), share.iloc[-52:].mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(nat.index, share, color=GREEN, lw=1.8)
    ax.set_ylim(0, share.max() * 1.15)
    ax.set_ylabel("organic share of\nnational volume (%)")
    ax.set_title(f"Organic avocados are a small but growing part of sales: {y0:.1f} % (first 52 weeks) "
                 f"-> {y1:.1f} % (last 52 weeks)", loc="left", fontweight="bold")
    shade_splits(ax)
    print(f"D6 organic share {y0:.2f}% -> {y1:.2f}%")
    save(fig, "D6_organic_share.png")


# ------------------------- D7 weekly price change across cities, sales-weighted
def weighted_quantiles(values, weights, qs):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, cw, v)


QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
QCOLS = [f"q{int(q * 100):02d}" for q in QS]


def pooled_matrices(value_fn, weight_fn):
    """Stack conventional and organic metro series side by side (42 x 2 = 84 columns)."""
    vals, wts = [], []
    for t in ["conventional", "organic"]:
        p, v = wide(df, t), wide(df, t, value="TotalVolume")
        vals.append(value_fn(p).add_suffix(f"|{t}"))
        wts.append(weight_fn(v).add_suffix(f"|{t}"))
    return pd.concat(vals, axis=1), pd.concat(wts, axis=1)


def weekly_quantiles(vals, wts):
    rows = []
    for d in vals.index:
        ok = vals.loc[d].notna() & wts.loc[d].notna()
        if ok.sum() < 5:
            continue
        q = weighted_quantiles(vals.loc[d][ok].to_numpy(), wts.loc[d][ok].to_numpy(), QS)
        rows.append((d, *q, vals.loc[d][ok].median()))
    return pd.DataFrame(rows, columns=["Date", *QCOLS, "unweighted"]).set_index("Date")


def draw_quantile_boxes(ax, r):
    """Box-plot-like: thin 5-95 whisker, thicker 10-90 bar, 25-75 box, median dot."""
    x = mdates_num(r.index)
    ax.vlines(x, r.q05, r.q95, color="#9ecae1", lw=1.0, zorder=2, label="5-95 %")
    ax.vlines(x, r.q10, r.q90, color="#4292c6", lw=2.2, zorder=3, label="10-90 %")
    ax.bar(x, r.q75 - r.q25, bottom=r.q25, width=4.5, color="#08519c", zorder=4,
           label="25-75 % (middle half of sales)")
    ax.scatter(x, r.q50, s=7, color="white", edgecolor="black", linewidth=0.5, zorder=5,
               label="sales-weighted median")
    ax.xaxis_date()


def mdates_num(idx):
    import matplotlib.dates as mdates
    return mdates.date2num(idx.to_pydatetime())


def draw_quantile_bands(ax, r):
    """Quantiles connected over time; graded solid colours between them, median as a line."""
    shades = {"outer": "#c6dbef", "mid": "#6baed6", "inner": "#2171b5"}
    for lo, hi, key, lab in [("q05", "q10", "outer", "5-10 % and 90-95 %"), ("q90", "q95", "outer", None),
                             ("q10", "q25", "mid", "10-25 % and 75-90 %"), ("q75", "q90", "mid", None),
                             ("q25", "q75", "inner", "25-75 % (middle half of sales)")]:
        ax.fill_between(r.index, r[lo], r[hi], color=shades[key], lw=0, zorder=2, label=lab)
    ax.plot(r.index, r.q50, color="black", lw=1.6, zorder=4, label="sales-weighted median")


def fig_weighted_price():
    vals, wts = pooled_matrices(lambda p: p, lambda v: v)     # level: weight = this week's sales
    r = weekly_quantiles(vals, wts)
    fig, ax = plt.subplots(figsize=(14, 5.2))
    draw_quantile_bands(ax, r)
    ax.set_ylabel("average price\n(USD per avocado)")
    ax.set_title("Weekly price across the 42 metros (conventional and organic together), weighted by sales: "
                 "quantiles 5, 10, 25, 50, 75, 90, 95 %", loc="left", fontsize=10, fontweight="bold")
    shade_splits(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    print(f"D7 price: weighted median {r.q50.min():.2f}-{r.q50.max():.2f} USD; typical 25-75 width "
          f"{(r.q75 - r.q25).median():.2f}, 5-95 width {(r.q95 - r.q05).median():.2f} USD; "
          f"unweighted median higher than weighted by {(r.unweighted - r.q50).median():.3f} USD (median)")
    fig.tight_layout()
    save(fig, "D7_weighted_price_by_week.png")


def fig_weighted_change():
    vals, wts = pooled_matrices(lambda p: p.diff(), lambda v: (v + v.shift(1)) / 2)  # mean sales of both weeks
    r = weekly_quantiles(vals.iloc[1:], wts.iloc[1:])
    fig, ax = plt.subplots(figsize=(14, 5.2))
    draw_quantile_boxes(ax, r)
    ax.axhline(0, color="black", lw=0.6, zorder=1)
    ax.set_ylabel("price change vs last week\n(USD per avocado)")
    ax.set_title("Weekly price change across the 42 metros (conventional and organic together), weighted by "
                 "sales: quantiles 5, 10, 25, 50, 75, 90, 95 %", loc="left", fontsize=10, fontweight="bold")
    shade_splits(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    diff = (r.q50 - r.unweighted).abs().median()
    oneside = ((r.q25 > 0) | (r.q75 < 0)).mean()
    print(f"D8 change: median |weighted - unweighted median| = {diff:.3f} USD; weeks with middle 50 % on one side "
          f"of 0: {oneside:.0%}; median width 25-75 {(r.q75 - r.q25).median():.3f}, 5-95 {(r.q95 - r.q05).median():.3f} USD")
    fig.tight_layout()
    save(fig, "D8_weighted_change_by_week.png")


# ------------------- D9 log price change (fixed sales weights) vs log change of total sales volume
def block_bootstrap(x, y, block=8, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    n, rs, ss = len(x), [], []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, n - block, n // block + 1)])[:n]
        rs.append(np.corrcoef(x[idx], y[idx])[0, 1])
        ss.append(np.polyfit(x[idx], y[idx], 1)[0])
    return np.percentile(rs, [2.5, 97.5]), np.percentile(ss, [2.5, 97.5])


def fig_price_vs_volume():
    P = pd.concat([wide(df, t).add_suffix(f"|{t}") for t in TYPE_COL], axis=1)
    V = pd.concat([wide(df, t, value="TotalVolume").add_suffix(f"|{t}") for t in TYPE_COL], axis=1)
    lp = (100 * np.log(P).diff()).iloc[1:]                         # log price change x100 (about %)
    wf = V[V.index < TRAIN_END].mean()                              # fixed weights: train-period mean sales
    price = (lp * wf).sum(axis=1) / wf.sum()
    vol = (100 * np.log(V.sum(axis=1)).diff()).iloc[1:]            # log change of total sales x100
    r = price.corr(vol)
    slope = np.polyfit(price, vol, 1)[0]
    r_ci, s_ci = block_bootstrap(price.to_numpy(), vol.to_numpy())
    lv = (100 * np.log(V).diff()).iloc[1:]
    per = pd.Series({c: np.polyfit(lp[c], lv[c], 1)[0] for c in lp.columns if lp[c].notna().all()})
    print(f"D9 log/fixed weights: r = {r:+.3f} CI [{r_ci[0]:+.2f}, {r_ci[1]:+.2f}]; slope {slope:.2f} "
          f"CI [{s_ci[0]:.2f}, {s_ci[1]:.2f}]; per-series slope negative in {(per < 0).sum()}/{len(per)}, "
          f"median {per.median():.2f}; sd price {price.std():.1f}, volume {vol.std():.1f}")

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(vol.index, vol, color=ORANGE, lw=1.6, label="total sales volume change")
    ax.plot(price.index, price, color="black", lw=1.6, zorder=5,
            label="price change (average over the 84 series, fixed sales weights)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("change vs last week\n(log change x 100, about %)")
    shade_splits(ax)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.set_title(f"When prices fall, sales rise the same week: r = {r:+.2f} (95 % CI {r_ci[0]:+.2f} to {r_ci[1]:+.2f}); "
                 f"1 % lower price goes with {abs(slope):.1f} % more sales (CI {abs(s_ci[1]):.1f}-{abs(s_ci[0]):.1f})",
                 loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, "D9_price_vs_volume_change.png")


# ------------------------------------------------- D0 bubble map of the 42 metros
# Approximate location of each metro's main city (two-city metros: midpoint). Entered by hand.
METRO_LATLON = {
    "Albany": (42.65, -73.75), "Atlanta": (33.75, -84.39), "BaltimoreWashington": (39.05, -76.85),
    "Boise": (43.62, -116.20), "Boston": (42.36, -71.06), "BuffaloRochester": (43.02, -78.25),
    "Charlotte": (35.23, -80.84), "Chicago": (41.88, -87.63), "CincinnatiDayton": (39.45, -84.35),
    "Columbus": (39.96, -83.00), "DallasFtWorth": (32.78, -97.00), "Denver": (39.74, -104.99),
    "Detroit": (42.33, -83.05), "GrandRapids": (42.96, -85.67), "HarrisburgScranton": (40.84, -76.27),
    "HartfordSpringfield": (41.93, -72.63), "Houston": (29.76, -95.37), "Indianapolis": (39.77, -86.16),
    "Jacksonville": (30.33, -81.66), "LasVegas": (36.17, -115.14), "LosAngeles": (34.05, -118.24),
    "Louisville": (38.25, -85.76), "MiamiFtLauderdale": (25.95, -80.20), "Nashville": (36.16, -86.78),
    "NewOrleansMobile": (30.35, -89.10), "NewYork": (40.71, -74.01), "Orlando": (28.54, -81.38),
    "Philadelphia": (39.95, -75.17), "PhoenixTucson": (32.85, -111.50), "Pittsburgh": (40.44, -79.99),
    "Portland": (45.52, -122.68), "RaleighGreensboro": (35.90, -79.30), "RichmondNorfolk": (37.20, -76.90),
    "Roanoke": (37.27, -79.94), "Sacramento": (38.58, -121.49), "SanDiego": (32.72, -117.16),
    "SanFrancisco": (37.77, -122.42), "Seattle": (47.61, -122.33), "Spokane": (47.66, -117.43),
    "StLouis": (38.63, -90.20), "Syracuse": (43.05, -76.15), "Tampa": (27.95, -82.46),
}
STATES_ZIP = Path(__file__).resolve().parent.parent / "data" / "cb_2018_us_state_20m.zip"   # US Census, 2018


def fig_region_map():
    import geopandas as gpd
    from matplotlib.lines import Line2D
    assert set(METROS) == set(METRO_LATLON), set(METROS) ^ set(METRO_LATLON)
    states = gpd.read_file(f"zip://{STATES_ZIP}")
    states = states[~states.STUSPS.isin(["AK", "HI", "PR"])].to_crs(5070)    # contiguous US, Albers equal area
    sub = df[df.region.isin(METROS)]
    g = sub.groupby("region")
    vol = g.TotalVolume.sum() / sub.Date.nunique() / 1e6                    # mean weekly sales, million avocados
    price = (sub.AveragePrice * sub.TotalVolume).groupby(sub.region).sum() / g.TotalVolume.sum()
    pts = gpd.GeoDataFrame({"region": list(METRO_LATLON), "vol": [vol[r] for r in METRO_LATLON],
                            "price": [price[r] for r in METRO_LATLON]},
                           geometry=gpd.points_from_xy([v[1] for v in METRO_LATLON.values()],
                                                       [v[0] for v in METRO_LATLON.values()]), crs=4326).to_crs(5070)
    pts = pts.sort_values("vol", ascending=False)                          # big bubbles drawn first
    scale = 900
    fig, ax = plt.subplots(figsize=(13, 8))
    states.plot(ax=ax, color="#f2f2f2", edgecolor="#bdbdbd", linewidth=0.6)
    sc = ax.scatter(pts.geometry.x, pts.geometry.y, s=scale * pts.vol, c=pts.price, cmap="viridis",
                    vmin=pts.price.min(), vmax=pts.price.max(), alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
    for _, r in pts.nlargest(14, "vol").iterrows():
        if r.region == "SanDiego":                                   # would overlap Los Angeles
            continue
        ax.annotate(r.region, (r.geometry.x, r.geometry.y), fontsize=7.5, ha="center", va="center", zorder=4,
                    xytext=(0, -(np.sqrt(scale * r.vol) / 2 + 7)), textcoords="offset points")
    cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.01)
    cb.set_label("average price paid (USD per avocado, sales-weighted)")
    sizes = [0.25, 1, 3]
    handles = [Line2D([], [], marker="o", ls="", markersize=np.sqrt(scale * v), markerfacecolor="none",
                      markeredgecolor=GREY) for v in sizes]
    ax.legend(handles, [f"{v:g} million / week" for v in sizes], title="mean weekly sales", frameon=False,
              loc="lower left", bbox_to_anchor=(-0.02, -0.02), labelspacing=2.6, borderpad=1.4,
              handletextpad=2.6, fontsize=8.5, title_fontsize=9)
    ax.set_axis_off()
    ax.set_title("The 42 metro markets: bubble area = mean weekly sales (both types), colour = average price, "
                 "Jan 2015 - Mar 2018", loc="left", fontweight="bold")
    print(f"D0 map: sales {vol.min():.2f}-{vol.max():.2f} M/week (largest {vol.idxmax()}), "
          f"price {price.min():.2f} ({price.idxmin()}) - {price.max():.2f} ({price.idxmax()})")
    save(fig, "D0_region_bubble_map.png")


# --------------------------- D10 conventional vs organic price, sales-weighted
def fig_type_prices():
    sub = df[df.region.isin(METROS)].copy()
    sub["pv"] = sub.AveragePrice * sub.TotalVolume
    g = sub.groupby(["Date", "type"])[["pv", "TotalVolume"]].sum()
    avg = (g.pv / g.TotalVolume).unstack("type")
    prem = 100 * (avg["organic"] / avg["conventional"] - 1)
    by_year = prem.groupby(prem.index.year).mean()
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for t, c in TYPE_COL.items():
        a.plot(avg.index, avg[t], color=c, lw=1.8, label=t)
    a.set_ylabel("average price\n(USD per avocado)")
    a.legend(frameon=False, loc="upper left")
    a.set_title("Conventional and organic prices, sales-weighted average of the 42 metros:\n"
                f"the organic premium shrinks from {by_year[2015]:.0f} % (2015) to {by_year[2017]:.0f} % (2017)",
                loc="left", fontweight="bold")
    shade_splits(a)
    b.plot(prem.index, prem, color=GREY, lw=1.5)
    b.axhline(0, color="black", lw=0.6)
    b.set_ylim(min(0, prem.min()) - 5, prem.max() * 1.1)
    b.set_yticks([0, 25, 50, 75])
    b.set_ylabel("organic premium\n(% above conventional)")
    shade_splits(b, label=False)
    print("D10 premium by year: " + ", ".join(f"{y} {v:.1f}%" for y, v in by_year.items())
          + f"; min {prem.min():.1f}% ({prem.idxmin().date()}), max {prem.max():.1f}% ({prem.idxmax().date()})")
    print("D10 yearly mean price: " + avg.groupby(avg.index.year).mean().round(2).to_string().replace("\n", " | "))
    save(fig, "D10_type_prices.png")


# ------------------------------ D11 DTW distance matrix of the 42 metro prices
DTW_WINDOW = 4  # weeks one series may lead or lag the other (Sakoe-Chiba band)


def region_price_levels() -> pd.DataFrame:
    """Weekly price per metro, types combined with fixed weights (train-mean sales), weeks before VAL_END."""
    num, den = 0, 0
    for t in ["conventional", "organic"]:
        p, v = wide(df, t), wide(df, t, value="TotalVolume")
        w = v[v.index < TRAIN_END].mean()
        num, den = num + p * w, den + w
    x = num / den
    return x[x.index < VAL_END]


def dtw(a: np.ndarray, b: np.ndarray, window: int) -> float:
    """Dynamic time warping distance (squared-difference cost, square root of the path sum)."""
    n = len(a)
    D = np.full((n + 1, n + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - window), min(n, i + window)
        for j in range(lo, hi + 1):
            D[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(np.sqrt(D[n, n]))


def fig_similarity_matrix():
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    P = region_price_levels()
    Z = ((P - P.mean()) / P.std()).to_numpy()
    names = list(P.columns)
    N = len(names)
    Dm = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            Dm[i, j] = Dm[j, i] = dtw(Z[:, i], Z[:, j], DTW_WINDOW)
    D = pd.DataFrame(Dm, index=names, columns=names)
    D.to_csv(OUT / "D11_dtw_distance.csv")
    order = [names[k] for k in leaves_list(linkage(squareform(Dm), "average", optimal_ordering=True))]
    Do = D.loc[order, order]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(Do.to_numpy(), cmap="viridis", interpolation="nearest")
    ax.set_xticks(range(N), order, rotation=90, fontsize=7.5)
    ax.set_yticks(range(N), order, fontsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label=f"DTW distance of z-normalised prices (window ±{DTW_WINDOW} weeks)")
    ax.set_title("Price-shape distance between the 42 metros (Jan 2015 - Nov 2017; dark = similar)",
                 loc="left", fontweight="bold")
    off = Dm[np.triu_indices(N, 1)]
    pairs = sorted(((Dm[i, j], names[i], names[j]) for i in range(N) for j in range(i + 1, N)))
    mean_to_others = D.sum() / (N - 1)
    print(f"D11 DTW: T={len(P)}, mean {off.mean():.2f}, median {np.median(off):.2f}, min {off.min():.2f}, max {off.max():.2f}")
    print("D11 closest pairs: " + "; ".join(f"{a}-{b} {d:.2f}" for d, a, b in pairs[:8]))
    print("D11 farthest pairs: " + "; ".join(f"{a}-{b} {d:.2f}" for d, a, b in pairs[-5:]))
    print("D11 most typical: " + ", ".join(f"{k} {v:.2f}" for k, v in mean_to_others.nsmallest(5).items()))
    print("D11 most unusual: " + ", ".join(f"{k} {v:.2f}" for k, v in mean_to_others.nlargest(6).items()))
    print("D11 order: " + ", ".join(order))
    save(fig, "D11_similarity_matrix.png")


if __name__ == "__main__":
    fig_type_prices()
    fig_similarity_matrix()
    fig_region_map()
    fig_price_vs_volume()
    fig_stack_plu()
    fig_organic_share()
    fig_weighted_price()
    fig_weighted_change()
    fig_coverage()
    fig_distributions()
    fig_national()
    fig_hierarchy()
    fig_cleaning()
    fig_levels_changes()
    fig_split()
    fig_cv()
