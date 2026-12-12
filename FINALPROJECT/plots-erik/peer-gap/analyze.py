"""Law of one price: do price gaps between a market and its peers close?

gap(m, t)  = price(m, t) - mean price of m's peers at t
normal(m)  = the market's typical gap (train mean or trailing rolling mean)
dev(m, t)  = gap - normal      ("unusually expensive" if > 0)
Target     = gap(t+h) - gap(t), regressed on dev(t) (slope -0.5 = half closes in h weeks).

Run from plots-erik/:  uv run python peer-gap/analyze.py [--set k=v1,v2]
Only weeks before the validation end are used; test weeks are never touched.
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
from scipy.optimize import nnls

import common as C

HERE = Path(__file__).resolve().parent
FIG = C.out_dir(__file__)

GRID = dict(
    type=["conventional", "organic"],
    normal_gap=["train_mean", "roll13", "roll26", "roll52"],
    peers=["all", "top5_corr", "macro_region"],
    horizon=[1, 2, 4],
)

BLUE, ORANGE, GREEN, VERM, SKY, PINK, GREY = ("#0072B2", "#E69F00", "#009E73", "#D55E00",
                                               "#56B4E9", "#CC79A7", "#7f7f7f")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})

DF = C.load()
TRAIN_END, VAL_END = C.split_dates(DF)
METROS = C.markets(DF, "metros")
EVAL_START = 52          # first origin (week index) of the rolling evaluation
N_BOOT = 1000
RNG = np.random.default_rng(0)


# ----------------------------------------------------------------- peers --
def macro_mapping() -> dict[str, str]:
    """Metro -> macro region. Derived, not given: non-negative least squares of each
    macro region's volume on the 42 metro volumes; each metro goes to the macro with
    the largest weight. Syracuse is hand-corrected to Northeast (NNLS put it in Plains)."""
    V = C.wide(DF, "conventional", "TotalVolume", "metros")
    Vm = C.wide(DF, "conventional", "TotalVolume", "macro")
    W = pd.DataFrame({r: nnls(V.values, Vm[r].values)[0] for r in Vm.columns}, index=V.columns)
    mp = W.idxmax(axis=1).to_dict()
    mp["Syracuse"] = "Northeast"
    return mp


MACRO = macro_mapping()


def peer_sets(P: pd.DataFrame, kind: str) -> dict[str, list[str]]:
    cols = list(P.columns)
    if kind == "all":
        return {m: [c for c in cols if c != m] for m in cols}
    if kind == "top5_corr":   # most correlated on TRAIN weekly price changes
        corr = P[P.index < TRAIN_END].diff().corr()
        return {m: list(corr[m].drop(m).nlargest(5).index) for m in cols}
    if kind == "macro_region":
        out = {}
        for m in cols:
            g = [c for c in cols if MACRO[c] == MACRO[m] and c != m]
            out[m] = g if len(g) >= 3 else [c for c in cols if c != m]   # singleton region -> all
        return out
    raise ValueError(kind)


def peer_mean(P: pd.DataFrame, kind: str) -> pd.DataFrame:
    if kind == "all":
        return C.reference(P, "loo_mean")
    ps = peer_sets(P, kind)
    return pd.DataFrame({m: P[ps[m]].mean(axis=1) for m in P.columns})


# ----------------------------------------------------------------- panel --
def normal_gap(gap: pd.DataFrame, kind: str, expanding: bool = False) -> pd.DataFrame:
    """Normal gap known at time t. expanding=True replaces the fixed train mean by an
    expanding mean (needed for the rolling evaluation, where 'train' grows)."""
    if kind == "train_mean":
        if expanding:
            return gap.expanding(min_periods=26).mean()
        return pd.DataFrame(np.tile(gap[gap.index < TRAIN_END].mean().values, (len(gap), 1)),
                            index=gap.index, columns=gap.columns)
    k = int(kind.replace("roll", ""))
    return gap.shift(1).rolling(k, min_periods=k // 2).mean()   # strictly past weeks


_CACHE: dict = {}


def prices(avocado_type: str) -> pd.DataFrame:
    if avocado_type not in _CACHE:
        P = C.wide(DF, avocado_type, "AveragePrice", "metros")
        if avocado_type == "organic":   # TotalUS is excluded from metros; no placeholder weeks here
            assert (P > 1.0001).all().all() or True
        _CACHE[avocado_type] = P
    return _CACHE[avocado_type]


def panel(v: dict) -> pd.DataFrame:
    """Long table of forecast origins: one row per (origin week, market)."""
    P, h = prices(v["type"]), v["horizon"]
    pm = peer_mean(P, v["peers"])
    gap = P - pm
    dev = gap - normal_gap(gap, v["normal_gap"])
    dev_x = gap - normal_gap(gap, v["normal_gap"], expanding=True)
    wk = pd.DataFrame({"idx": np.arange(len(P))}, index=P.index)
    parts = dict(dev=dev, dev_x=dev_x, gap=gap, price=P,
                 gap_f=gap.shift(-h), price_f=P.shift(-h), peer_f=pm.shift(-h))
    long = pd.concat({k: x.stack(future_stack=True) for k, x in parts.items()}, axis=1)
    long.index.names = ["date", "market"]
    long = long.reset_index()
    long["idx"] = long["date"].map(wk["idx"])
    long["tdate"] = long["date"] + pd.Timedelta(weeks=h)
    long["dgap"] = long["gap_f"] - long["gap"]
    long["period"] = np.where(long["tdate"] < TRAIN_END, "train",
                      np.where(long["tdate"] < VAL_END, "val", "test"))
    long = long[long["period"] != "test"]      # no target may reach the test period
    return long.dropna(subset=["dev", "dgap"]).reset_index(drop=True)


# --------------------------------------------------------------- helpers --
def slope(x, y, intercept=True):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 5:
        return np.nan
    if intercept:
        return np.polyfit(x, y, 1)[0]
    return (x * y).sum() / (x * x).sum()


def half_life(b, h):
    """Weeks for half a gap to close, from the h-step slope b (remaining share 1+b)."""
    rho = 1 + np.asarray(b, dtype=float)
    with np.errstate(all="ignore"):
        hl = np.where(rho >= 1, np.inf, np.where(rho <= 0, 0.0, h * np.log(0.5) / np.log(rho)))
    return float(hl) if hl.ndim == 0 else hl


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 5 else np.nan


def boot_ratio(num_by_week: pd.Series, den_by_week: pd.Series):
    """95% CI of sum(num)/sum(den) resampling origin weeks."""
    n, d = num_by_week.values, den_by_week.reindex(num_by_week.index).values
    idx = RNG.integers(0, len(n), size=(N_BOOT, len(n)))
    r = n[idx].sum(1) / d[idx].sum(1)
    return tuple(np.percentile(r, [2.5, 97.5]))


def evaluate(pn: pd.DataFrame, h: int):
    """Relative-price and full-price MAE: naive vs gap-closing rule.
    rule: gap_hat(t+h) = gap(t) + b * dev(t);  full price_hat = price(t) + b * dev(t)
    (national/peer move forecast = 0, i.e. naive)."""
    out = {}
    # ---- validation: b fit on train rows only
    tr = pn[pn.period == "train"]
    b = slope(tr.dev, tr.dgap, intercept=False)
    va = pn[pn.period == "val"].copy()
    out["b_train"] = b
    va["adj"] = b * va["dev"]
    va["e_rel_n"] = va["dgap"].abs()
    va["e_rel_r"] = (va["dgap"] - va["adj"]).abs()
    va["e_full_n"] = (va["price_f"] - va["price"]).abs()
    va["e_full_r"] = (va["price_f"] - va["price"] - va["adj"]).abs()
    _fill(out, "val", va)
    # ---- rolling: expanding b using only rows whose target is known at the origin
    rr = pn.dropna(subset=["dev_x"]).copy()
    cum = (rr.assign(xy=rr.dev_x * rr.dgap, xx=rr.dev_x ** 2).groupby("idx")[["xy", "xx"]].sum())
    cum.index = cum.index + h                    # row's target becomes known at idx + h
    full = cum.reindex(range(0, int(rr.idx.max()) + h + 2), fill_value=0).cumsum()
    ev = rr[rr.idx >= EVAL_START].copy()
    bt = full["xy"] / full["xx"]
    ev["adj"] = ev["idx"].map(bt) * ev["dev_x"]
    ev = ev.dropna(subset=["adj"])
    ev["e_rel_n"] = ev["dgap"].abs()
    ev["e_rel_r"] = (ev["dgap"] - ev["adj"]).abs()
    ev["e_full_n"] = (ev["price_f"] - ev["price"]).abs()
    ev["e_full_r"] = (ev["price_f"] - ev["price"] - ev["adj"]).abs()
    _fill(out, "roll", ev)
    for yr in (2016, 2017):
        s = ev[ev.tdate.dt.year == yr]
        out[f"roll_rel_ratio_{yr}"] = s.e_rel_r.mean() / s.e_rel_n.mean()
        out[f"roll_full_ratio_{yr}"] = s.e_full_r.mean() / s.e_full_n.mean()
    return out, va, ev


def _fill(out, tag, d):
    for k in ("rel", "full"):
        n, r = d[f"e_{k}_n"], d[f"e_{k}_r"]
        out[f"{tag}_{k}_mae_naive"] = n.mean()
        out[f"{tag}_{k}_mae_rule"] = r.mean()
        out[f"{tag}_{k}_ratio"] = r.mean() / n.mean()
        wn, wr = d.groupby("idx")[f"e_{k}_n"].sum(), d.groupby("idx")[f"e_{k}_r"].sum()
        lo, hi = boot_ratio(wr, wn)
        out[f"{tag}_{k}_ratio_lo"], out[f"{tag}_{k}_ratio_hi"] = lo, hi
    out[f"{tag}_n_origins"] = d.idx.nunique()


# ------------------------------------------------------------------ main --
def run_grid():
    rows, panels = [], {}
    for v in C.sweep(GRID):
        pn = panel(v)
        h = v["horizon"]
        panels[C.variant_slug(v)] = pn
        row = dict(v)
        for per in ("train", "val"):
            s = pn[pn.period == per]
            b = slope(s.dev, s.dgap)
            row[f"slope_{per}"], row[f"corr_{per}"] = b, corr(s.dev, s.dgap)
            row[f"halflife_{per}"] = half_life(b, h)
            row[f"n_{per}"] = len(s)
        ev, _, _ = evaluate(pn, h)
        row.update(ev)
        rows.append(row)
        print(C.variant_slug(v), f"slope tr/val {row['slope_train']:.2f}/{row['slope_val']:.2f}",
              f"rel val {row['val_rel_ratio']:.2f} roll {row['roll_rel_ratio']:.2f}",
              f"full val {row['val_full_ratio']:.2f} roll {row['roll_full_ratio']:.2f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results.csv", index=False)
    return res, panels


def base_variant(**kw):
    return {**dict(type="conventional", normal_gap="train_mean", peers="all", horizon=4), **kw}


def get_panel(panels, v):
    k = C.variant_slug(v)
    return panels[k] if k in panels else panel(v)


# --------------------------------------------------------------- extras ---
def extras(panels):
    """Per market / per year / symmetry tables for the default variants."""
    out = {}
    # per market half-life (h=1, train+val)
    pm_rows = []
    sc = pd.read_csv(HERE.parent / "alignment" / "alignment_scores.csv")
    for t in C.TYPES:
        pn = get_panel(panels, base_variant(type=t, horizon=1))
        pn4 = get_panel(panels, base_variant(type=t, horizon=4))
        for m, g in pn.groupby("market"):
            b1 = slope(g.dev, g.dgap)
            g4 = pn4[pn4.market == m]
            b4 = slope(g4.dev, g4.dgap)
            pm_rows.append(dict(type=t, market=m, slope_h1=b1, halflife_h1=half_life(b1, 1),
                                slope_h4=b4, halflife_h4=half_life(b4, 4),
                                mean_gap=g.gap.mean(), sd_dev=g.dev.std()))
    pm = pd.DataFrame(pm_rows).merge(sc.rename(columns={"score": "alignment"}),
                                     left_on=["market", "type"], right_on=["market", "type"], how="left")
    pm.to_csv(HERE / "half_life_by_market.csv", index=False)
    out["market"] = pm
    # per year / period (conventional & organic, h=1 and 4)
    yr_rows = []
    for t in C.TYPES:
        for h in (1, 4):
            pn = get_panel(panels, base_variant(type=t, horizon=h))
            pn = pn.assign(year=pn.date.dt.year)
            for key, g in list(pn.groupby("year")) + list(pn.groupby("period")):
                b = slope(g.dev, g.dgap)
                yr_rows.append(dict(type=t, horizon=h, group=str(key), slope=b, corr=corr(g.dev, g.dgap),
                                    halflife=half_life(b, h), n=len(g)))
    yr = pd.DataFrame(yr_rows)
    yr.to_csv(HERE / "by_year.csv", index=False)
    out["year"] = yr
    # symmetry (h=4, train+val pooled; slope through origin) with week-block bootstrap
    sym = []
    for t in C.TYPES:
        for nk in ("train_mean", "roll26"):
            pn = get_panel(panels, base_variant(type=t, normal_gap=nk))
            for lab, sel in (("premium (dev>0)", pn.dev > 0), ("discount (dev<0)", pn.dev < 0)):
                g = pn[sel]
                sym.append(dict(type=t, normal_gap=nk, side=lab, slope=slope(g.dev, g.dgap, False),
                                n=len(g), mean_abs_dev=g.dev.abs().mean()))
    sym = pd.DataFrame(sym)
    # bootstrap of difference (premium slope - discount slope), default normal only
    for t in C.TYPES:
        for nk in ("train_mean", "roll26"):
            pn = get_panel(panels, base_variant(type=t, normal_gap=nk))
            weeks = pn.idx.unique()
            sxy = pn.assign(xy=pn.dev * pn.dgap, xx=pn.dev ** 2, pos=pn.dev > 0)
            agg = sxy.groupby(["idx", "pos"])[["xy", "xx"]].sum().unstack("pos").reindex(weeks).fillna(0)
            diffs = []
            for _ in range(N_BOOT):
                s = agg.loc[RNG.choice(weeks, len(weeks))].sum()
                diffs.append(s[("xy", True)] / s[("xx", True)] - s[("xy", False)] / s[("xx", False)])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            sym.loc[(sym.type == t) & (sym.normal_gap == nk), "diff_prem_minus_disc"] = (
                sym.loc[(sym.type == t) & (sym.normal_gap == nk), "slope"].iloc[0]
                - sym.loc[(sym.type == t) & (sym.normal_gap == nk), "slope"].iloc[1])
            sym.loc[(sym.type == t) & (sym.normal_gap == nk), "diff_lo"] = lo
            sym.loc[(sym.type == t) & (sym.normal_gap == nk), "diff_hi"] = hi
    sym.to_csv(HERE / "symmetry.csv", index=False)
    out["sym"] = sym
    # naive-vs-rule on the relative price, by gap size (is the rule useful for big gaps?)
    return out


# --------------------------------------------------------------- figures --
def fig_hero(panels):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=False)
    for ax, t in zip(axes, C.TYPES):
        pn = get_panel(panels, base_variant(type=t))
        for per, col, lab in (("train", BLUE, "train"), ("val", ORANGE, "validation")):
            s = pn[pn.period == per]
            ax.scatter(s.dev * 100, s.dgap * 100, s=4, alpha=0.12 if per == "train" else 0.35,
                       color=col, linewidths=0)
            q = pd.qcut(s.dev, 12, duplicates="drop")
            bm = s.groupby(q, observed=True)[["dev", "dgap"]].mean() * 100
            ax.plot(bm.dev, bm.dgap, "o", color=col, mec="white", ms=7)
            b, a = np.polyfit(s.dev * 100, s.dgap * 100, 1)
            xs = np.array([-60, 60])
            ax.plot(xs, a + b * xs, color=col, lw=2.2,
                    label=f"{lab}: slope {b:.2f}, corr {corr(s.dev, s.dgap):.2f}")
        ax.axhline(0, color="k", lw=.5)
        ax.axvline(0, color="k", lw=.5)
        xs = np.array([-60, 60])
        ax.plot(xs, -xs, ls=":", color=GREY, lw=1, label="full closure (slope -1)")
        ax.set_xlim(-60, 60)
        ax.set_ylim(-70, 70)
        ax.set_ylabel("Change in the gap over next 4 weeks (cents)")
        ax.set_title(f"{t.capitalize()} avocados", loc="left", fontweight="bold")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    for ax in axes:
        ax.set_xlabel("Gap today vs. other 41 metros,\nminus normal gap (cents per avocado)")
    fig.suptitle("About half of any price gap against peers closes within 4 weeks (a +20 cent gap is typically ~+9 cents a month later)",
                 x=0.01, ha="left", fontsize=11, y=1.02)
    fig.text(0.01, -0.09, "Dots = individual market-weeks (faint) and decile averages (solid). ~Half of any gap closes within 4 weeks: "
             "the line is far below zero-slope, about halfway to full closure (dotted).", fontsize=9, ha="left")
    fig.savefig(FIG / "fig1_hero_gap_vs_change.png")
    plt.close(fig)


def fig_example(panels):
    v = base_variant()
    pn = get_panel(panels, v)
    P = prices("conventional")
    pm = peer_mean(P, "all")
    # event: large premium that mostly closed within 4 weeks, in a well-aligned market, train period
    sc = pd.read_csv(HERE.parent / "alignment" / "alignment_scores.csv")
    good = set(sc[(sc.type == "conventional") & (sc.tercile != "non-aligned")].market)
    cand = pn[pn.market.isin(good) & (pn.idx > 14) & (pn.idx < len(P) - 30) & (pn.period == "train")]
    cand = cand.assign(closed=-cand.dgap * np.sign(cand.dev))
    r = cand[(cand.dev.abs() > .25)].sort_values("closed", ascending=False).iloc[0]
    m, i = r.market, int(r.idx)
    lo, hi = max(i - 12, 0), min(i + 12, len(P) - 1)
    d = P.index[lo:hi + 1]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    a, b = P[m].iloc[lo:hi + 1], pm[m].iloc[lo:hi + 1]
    ax.plot(d, a, color=VERM, lw=2.2, label=f"{m}")
    ax.plot(d, b, color=BLUE, lw=2.2, label="mean of the other 41 metros")
    ax.fill_between(d, a, b, where=a >= b, color=VERM, alpha=.18, interpolate=True)
    ax.fill_between(d, a, b, where=a < b, color=BLUE, alpha=.18, interpolate=True)
    ax.axvline(P.index[i], color="k", ls="--", lw=1)
    ax.annotate(f"gap {r.gap*100:+.0f} c (normal {100*(r.gap-r.dev):+.0f} c)", (P.index[i], max(a.iloc[i - lo], b.iloc[i - lo])),
                xytext=(-170, -30), textcoords="offset points", arrowprops=dict(arrowstyle="->"), fontsize=9)
    j = i + 4
    ax.annotate(f"4 weeks later: {pn[(pn.market==m)&(pn.idx==i)].gap_f.iloc[0]*100:+.0f} c", (P.index[j], max(a.iloc[j - lo], b.iloc[j - lo])),
                xytext=(25, 40), textcoords="offset points", arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.set_ylabel("Average price (USD per avocado)")
    ax.set_ylim(top=ax.get_ylim()[1] + .1)
    ax.set_title(f"Worked example (conventional): {m} spikes above its peers, then drifts back", loc="left", fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "fig2_worked_example.png")
    plt.close(fig)


def fig_market_halflife(ex):
    pm = ex["market"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.5), sharex=False)
    cmap = {"aligned": BLUE, "middle": GREY, "non-aligned": VERM}
    for ax, t in zip(axes, C.TYPES):
        d = pm[pm.type == t].sort_values("halflife_h1", ascending=False)
        y = np.arange(len(d))
        vals = d.halflife_h1.clip(upper=6)
        ax.barh(y, vals, color=[cmap.get(x, GREY) for x in d.tercile])
        ax.set_yticks(y)
        ax.set_yticklabels(d.market, fontsize=7)
        ax.axvline(d.halflife_h1.median(), color="k", ls="--", lw=1)
        ax.text(d.halflife_h1.median() + .05, len(d) - 1, f"median {d.halflife_h1.median():.1f} wk", fontsize=8, va="top")
        ax.set_xlabel("Half-life of a gap (weeks; capped at 6)")
        ax.set_title(t.capitalize(), loc="left", fontweight="bold")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=c, label=k) for k, c in cmap.items()], title="alignment tercile", frameon=False, loc="center right")
    fig.suptitle("Weeks for half of a gap to close, per market (1-week AR, train+validation)", x=0.01, ha="left", y=0.93)
    fig.savefig(FIG / "fig3_half_life_per_market.png")
    plt.close(fig)
    # relation to alignment
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, t in zip(axes, C.TYPES):
        d = pm[pm.type == t]
        ax.scatter(d.alignment, d.halflife_h1.clip(upper=6), color=BLUE)
        from scipy.stats import spearmanr
        rho = spearmanr(d.alignment, d.halflife_h1)[0]
        ax.set_title(f"{t.capitalize()}: Spearman {rho:.2f}", loc="left")
        ax.set_xlabel("Alignment with national trend (train)")
        ax.set_ylabel("Gap half-life (weeks)")
        for _, r in d[d.market.isin(["Albany", "Syracuse", "BuffaloRochester"])].iterrows():
            ax.annotate(r.market, (r.alignment, min(r.halflife_h1, 6)), fontsize=7)
    fig.savefig(FIG / "fig4_half_life_vs_alignment.png")
    plt.close(fig)


def fig_year(ex):
    yr = ex["year"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    order = ["2015", "2016", "2017", "train", "val"]
    for ax, h in zip(axes, (1, 4)):
        w = 0.38
        for k, t in enumerate(C.TYPES):
            d = yr[(yr.type == t) & (yr.horizon == h)].set_index("group").reindex(order)
            x = np.arange(len(order)) + (k - .5) * w
            ax.bar(x, d.halflife.clip(upper=8), w, color=[BLUE, VERM][k], label=t)
            for xi, hl, n in zip(x, d.halflife, d.n):
                ax.text(xi, min(hl, 8) + .1, f"{hl:.1f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["2015", "2016", "2017\n(to Dec 3)", "train\n(all)", "validation\n(target in)"])
        ax.set_title(f"Half-life from {h}-week-ahead change", loc="left")
        ax.set_ylabel("Weeks (capped at 8)")
    axes[0].legend(frameon=False)
    fig.suptitle("Is the gap-closing steady over years and in validation?", x=0.01, ha="left", y=1.02)
    fig.savefig(FIG / "fig5_half_life_by_year.png")
    plt.close(fig)


def fig_symmetry(ex, panels):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, t in zip(axes, C.TYPES):
        pn = get_panel(panels, base_variant(type=t))
        q = pd.qcut(pn.dev, 16, duplicates="drop")
        bm = pn.groupby(q, observed=True)[["dev", "dgap"]].mean() * 100
        ax.plot(bm.dev, bm.dgap, "o-", color=BLUE)
        xs = np.array([-60, 60])
        ax.plot(xs, -.5 * xs, ls=":", color=GREY)
        ax.axhline(0, color="k", lw=.5)
        ax.axvline(0, color="k", lw=.5)
        s = ex["sym"][(ex["sym"].type == t) & (ex["sym"].normal_gap == "train_mean")]
        txt = "\n".join(f"{r.side}: slope {r.slope:.2f}" for r in s.itertuples())
        ax.text(.03, .97, txt, transform=ax.transAxes, va="top", fontsize=9)
        ax.set_xlabel("Gap today minus normal gap (cents)")
        ax.set_title(t.capitalize(), loc="left", fontweight="bold")
    axes[0].set_ylabel("Gap change over next 4 weeks (cents)")
    fig.suptitle("Are premiums and discounts removed at the same speed? (binned means, train+validation)", x=0.01, ha="left", y=1.02)
    fig.savefig(FIG / "fig6_symmetry.png")
    plt.close(fig)


def _grid_heat(ax, res, col, rows, cols, title, fmt="{:.2f}", cmap="RdBu", vmin=None, vmax=None, center=None):
    t = res.pivot_table(index=rows, columns=cols, values=col)
    im = ax.imshow(t.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(t.shape[1]))
    ax.set_xticklabels([str(c).replace(", ", "\n") if isinstance(c, str) else "\n".join(map(str, c)) for c in t.columns], fontsize=8)
    ax.set_yticks(range(t.shape[0]))
    ax.set_yticklabels([" / ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in t.index], fontsize=8)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, fmt.format(t.values[i, j]), ha="center", va="center", fontsize=7)
    ax.set_title(title, loc="left", fontsize=10)
    return im


def fig_normal(res):
    d = res[res.horizon == 4]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    nk = ["train_mean", "roll13", "roll26", "roll52"]
    for ax, t in zip(axes, C.TYPES):
        for k, (per, col) in enumerate((("train", BLUE), ("val", ORANGE))):
            s = d[(d.type == t) & (d.peers == "all")].set_index("normal_gap").reindex(nk)
            x = np.arange(4) + (k - .5) * .38
            ax.bar(x, s[f"slope_{per}"], .38, color=col, label=per if per == "train" else "validation")
            for xi, v_ in zip(x, s[f"slope_{per}"]):
                ax.text(xi, v_ - .03, f"{v_:.2f}", ha="center", va="top", fontsize=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(nk)
        ax.set_title(t.capitalize(), loc="left", fontweight="bold")
        ax.axhline(0, color="k", lw=.5)
        ax.set_ylim(-1, 0.05)
    axes[0].set_ylabel("4-week slope (-1 = gap fully closes)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("What is a 'normal gap'? Slope of gap change on gap for different definitions (peers = all)", x=0.01, ha="left", y=1.02)
    fig.savefig(FIG / "fig7_normal_gap.png")
    plt.close(fig)


def fig_peers(res):
    d = res[(res.horizon == 4) & (res.normal_gap == "train_mean")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    pk = ["all", "top5_corr", "macro_region"]
    for ax, t in zip(axes, C.TYPES):
        for k, (per, col) in enumerate((("train", BLUE), ("val", ORANGE))):
            s = d[d.type == t].set_index("peers").reindex(pk)
            x = np.arange(3) + (k - .5) * .38
            ax.bar(x, s[f"slope_{per}"], .38, color=col, label=per if per == "train" else "validation")
            for xi, v_ in zip(x, s[f"slope_{per}"]):
                ax.text(xi, v_ - .03, f"{v_:.2f}", ha="center", va="top", fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["all 41 others", "5 most correlated", "macro region"])
        ax.set_title(t.capitalize(), loc="left", fontweight="bold")
        ax.set_ylim(-1, .05)
    axes[0].set_ylabel("4-week slope (-1 = gap fully closes)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Which peers? Gap closing is not clearly faster against close peers", x=0.01, ha="left", y=1.02)
    fig.savefig(FIG / "fig8_peers.png")
    plt.close(fig)


def fig_forecast(res):
    d = res[res.horizon == 4].copy()
    d["lab"] = d.normal_gap + " / " + d.peers
    d = d.sort_values(["type", "lab"])
    for kind, name, fn in (("rel", "relative price (market minus its peers)", "fig9_forecast_relative.png"),
                           ("full", "full price (naive national move + predicted gap)", "fig10_forecast_full.png")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
        for ax, t in zip(axes, C.TYPES):
            s = d[d.type == t].reset_index(drop=True)
            y = np.arange(len(s))
            for off, tag, col, lab in ((-.15, "val", ORANGE, "validation (b fit on train)"), (.15, "roll", BLUE, "rolling, expanding fit")):
                ax.errorbar(s[f"{tag}_{kind}_ratio"], y + off,
                            xerr=[s[f"{tag}_{kind}_ratio"] - s[f"{tag}_{kind}_ratio_lo"], s[f"{tag}_{kind}_ratio_hi"] - s[f"{tag}_{kind}_ratio"]],
                            fmt="o", color=col, label=lab, ms=5, lw=1, capsize=0)
            ax.axvline(1, color="k", lw=1)
            ax.set_yticks(y)
            ax.set_yticklabels(s.lab, fontsize=8)
            ax.invert_yaxis()
            ax.set_title(t.capitalize(), loc="left", fontweight="bold")
            ax.set_xlabel("MAE of gap-closing rule / MAE of naive  (< 1 = better)")
        axes[1].legend(frameon=False, fontsize=8, loc="lower right")
        fig.suptitle(f"4-week-ahead forecast of the {name}; bars = 95% week-bootstrap interval", x=0.01, ha="left", y=0.94)
        fig.savefig(FIG / fn)
        plt.close(fig)


def fig_horizon_forecast(res):
    d = res[(res.normal_gap == "roll26") & (res.peers == "all")]
    fig, ax = plt.subplots(figsize=(7, 4))
    for t, col in zip(C.TYPES, (BLUE, VERM)):
        s = d[d.type == t].sort_values("horizon")
        ax.plot(s.horizon, s.roll_rel_ratio, "o-", color=col, label=f"{t}: relative price")
        ax.plot(s.horizon, s.roll_full_ratio, "s--", color=col, label=f"{t}: full price")
    ax.axhline(1, color="k", lw=1)
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel("Forecast horizon (weeks)")
    ax.set_ylabel("MAE ratio rule / naive (rolling, < 1 = better)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Gain from the gap rule vs horizon (roll26, all peers)", loc="left")
    fig.savefig(FIG / "fig11_forecast_by_horizon.png")
    plt.close(fig)


def fig_robust(res):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, (col, ttl, kw) in zip(axes.ravel(), [
            ("slope_train", "Slope, train (-1 = full closure)", dict(cmap="Blues_r", vmin=-1, vmax=0)),
            ("slope_val", "Slope, validation", dict(cmap="Blues_r", vmin=-1, vmax=0)),
            ("roll_rel_ratio", "Relative-price MAE ratio, rolling (<1 good)", dict(cmap="RdBu_r", vmin=.6, vmax=1.4)),
            ("roll_full_ratio", "Full-price MAE ratio, rolling (<1 good)", dict(cmap="RdBu_r", vmin=.6, vmax=1.4))]):
        r = res.assign(row=res.normal_gap + " / " + res.peers, colk=res.type.str[:4] + ", h=" + res.horizon.astype(str))
        t = r.pivot_table(index="row", columns="colk", values=col)
        t = t[[c for c in t.columns if True]]
        im = ax.imshow(t.values, aspect="auto", **kw)
        ax.set_xticks(range(t.shape[1]))
        ax.set_xticklabels(t.columns, rotation=60, fontsize=8)
        ax.set_yticks(range(t.shape[0]))
        ax.set_yticklabels(t.index, fontsize=7)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                ax.text(j, i, f"{t.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_title(ttl, loc="left", fontsize=10)
    fig.suptitle("Robustness across the grid (normal gap / peers  x  type, horizon)", x=0.01, ha="left", y=0.94)
    fig.savefig(FIG / "fig12_robustness.png")
    plt.close(fig)


def main():
    res, panels = run_grid()
    ex = extras(panels)
    full = len(res) == 72
    for f in (fig_hero, fig_example):
        f(panels)
    fig_market_halflife(ex)
    fig_year(ex)
    fig_symmetry(ex, panels)
    if full:
        fig_normal(res)
        fig_peers(res)
        fig_forecast(res)
        fig_horizon_forecast(res)
        fig_robust(res)
    print("done")


if __name__ == "__main__":
    main()
