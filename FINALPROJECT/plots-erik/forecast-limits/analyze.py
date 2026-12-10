"""Forecast limits: how much of a 4-week avocado price forecast error is the national
swing (unpredictable) and how much is local (partly predictable)?

Decomposition (exact, for every national definition):
    price_i(t) = national(t) + local_i(t)         change over h weeks = d_national + d_local_i
With national = cross-market MEAN the local terms sum to zero each week, so
    mean_i (d_price_i)^2 = d_national^2 + mean_i (d_local_i)^2        (no cross term).
For median / volume-weighted national a small cross term appears and is reported.

Two-part forecast:  price_i(t+h) = price_i(t) + b * dev_i(t)
    national move forecast = 0 (naive); local move forecast = b * dev,
    dev = local_i(t) - its train-mean normal; b = slope fit on train targets only
    (validation) or on all targets known at the origin (rolling, expanding fit).

Run from plots-erik/:  uv run python forecast-limits/analyze.py [--set k=v1,v2]
No test week is used: every origin's h-week target ends before the validation end.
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

import common as C

HERE = Path(__file__).resolve().parent
FIG = C.out_dir(__file__)

GRID = dict(
    type=["conventional", "organic"],
    national=["mean", "median", "vol_weighted"],
    market_set=["metros", "all"],
    horizon=[1, 2, 4, 8],
)
DEFAULT = dict(national="mean", market_set="metros", horizon=4)

BLUE, ORANGE, GREEN, VERM, SKY, PINK, GREY = ("#0072B2", "#E69F00", "#009E73", "#D55E00",
                                               "#56B4E9", "#CC79A7", "#7f7f7f")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})

DF = C.load()
CAL = C.calendar(DF)
TRAIN_END, VAL_END = C.split_dates(DF)
IT, IV = int(CAL.get_loc(TRAIN_END)), int(CAL.get_loc(VAL_END))   # first val / first test index
EVAL_START, MIN_NORMAL, N_BOOT, BLOCK = 52, 26, 2000, 4
RNG = np.random.default_rng(0)


# ------------------------------------------------------------- building ---
def national_series(P: pd.DataFrame, V: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "mean":
        return P.mean(axis=1)
    if kind == "median":
        return P.median(axis=1)
    if kind == "vol_weighted":
        return (P * V).sum(axis=1) / V.where(P.notna()).sum(axis=1)
    raise ValueError(kind)


def build(v: dict) -> dict:
    """All arrays (weeks x markets) needed for the decomposition and the forecasts."""
    h = v["horizon"]
    P = C.wide(DF, v["type"], "AveragePrice", v["market_set"])
    V = C.wide(DF, v["type"], "TotalVolume", v["market_set"])
    nat = national_series(P, V, v["national"])
    L = P.sub(nat, axis=0)
    idx = np.arange(len(P))
    ok = idx + h < IV                                   # target ends before test
    d = dict(P=P, nat=nat, L=L, h=h, ok=ok, idx=idx, dates=P.index)
    d["dP"] = (P.shift(-h) - P).values
    d["dN"] = (nat.shift(-h) - nat).values[:, None] * np.ones((1, P.shape[1]))
    d["dL"] = (L.shift(-h) - L).values
    normal = L.iloc[:IT].mean()                          # train-mean normal local gap
    d["dev"] = (L - normal).values
    # expanding normal for the rolling evaluation (known at the origin)
    d["dev_x"] = (L - L.expanding(min_periods=MIN_NORMAL).mean()).values
    d["tr"] = ok & (idx + h < IT)                        # target in train
    d["va"] = ok & (idx + h >= IT)                       # target in validation
    return d


def fit_b(dev, dL, rows):
    x, y = dev[rows], dL[rows]
    m = np.isfinite(x) & np.isfinite(y)
    return float((x[m] * y[m]).sum() / (x[m] ** 2).sum())


def budget(d, rows, b=0.0):
    """Mean squared 4-week price error split into national / local / cross term,
    for naive (b = 0) and for the two-part forecast (b > 0)."""
    dN, dL, dev = d["dN"][rows], d["dL"][rows], d["dev"][rows]
    loc_err = dL - b * dev
    m = np.isfinite(loc_err) & np.isfinite(dN)
    n2 = np.mean(dN[m] ** 2)
    l2 = np.mean(loc_err[m] ** 2)
    x2 = np.mean(2 * dN[m] * loc_err[m])
    return dict(national=n2, local=l2, cross=x2, total=n2 + l2 + x2)


# ---------------------------------------------------------- evaluation ---
def block_ci(num: np.ndarray, den: np.ndarray, block: int = BLOCK):
    """95% circular block bootstrap CI of sum(num)/sum(den) over origin weeks."""
    n = len(num)
    nb = int(np.ceil(n / block))
    starts = RNG.integers(0, n, size=(N_BOOT, nb))
    ix = ((starts[:, :, None] + np.arange(block)) % n).reshape(N_BOOT, -1)[:, :n]
    r = num[ix].sum(1) / den[ix].sum(1)
    return tuple(np.percentile(r, [2.5, 97.5]))


def weekly_errors(d, rows, adj):
    """Per origin week: summed |error| for naive, two-part and mean-of-3 (same markets)."""
    P = d["P"].values
    mean3 = d["P"].rolling(3).mean().values
    e_n = np.abs(d["dP"])
    e_t = np.abs(d["dP"] - adj)
    e_m = np.abs(P.copy() * np.nan)
    fut = P + d["dP"]
    e_m = np.abs(fut - mean3)
    valid = np.isfinite(e_n) & np.isfinite(e_t) & np.isfinite(e_m) & rows[:, None]
    out = {k: np.where(valid, e, 0).sum(1)[rows] for k, e in
           (("naive", e_n), ("twopart", e_t), ("mean3", e_m))}
    out["n"] = valid.sum(1)[rows]
    return out


def evaluate(d):
    """Relative MAE vs naive: validation (b from train) and rolling (expanding fit)."""
    res, h = {}, d["h"]
    # ---- validation
    b = fit_b(d["dev"], d["dL"], d["tr"])
    res["b_train"] = b
    we = weekly_errors(d, d["va"], b * d["dev"])
    _summ(res, "val", we)
    # ---- rolling: b_i uses only origins j <= i - h (target known at i)
    xy = np.nansum(d["dev_x"] * d["dL"], axis=1)
    xx = np.nansum(d["dev_x"] ** 2, axis=1)
    csxy, csxx = np.cumsum(xy), np.cumsum(xx)
    bt = np.full(len(xy), np.nan)
    j = d["idx"] - h
    good = j >= MIN_NORMAL
    bt[good] = csxy[j[good]] / csxx[j[good]]
    rows = d["ok"] & (d["idx"] >= EVAL_START) & np.isfinite(bt)
    adj = np.nan_to_num(bt)[:, None] * d["dev_x"]
    we_r = weekly_errors(d, rows, adj)
    _summ(res, "roll", we_r)
    res["b_roll_last"] = float(bt[rows][-1])
    return res, we, we_r


def _summ(res, tag, we):
    for k in ("twopart", "mean3"):
        res[f"{tag}_{k}"] = we[k].sum() / we["naive"].sum()
        lo, hi = block_ci(we[k], we["naive"])
        res[f"{tag}_{k}_lo"], res[f"{tag}_{k}_hi"] = lo, hi
    res[f"{tag}_mae_naive"] = we["naive"].sum() / we["n"].sum()
    res[f"{tag}_n_weeks"] = len(we["n"])


def run_grid():
    rows, store = [], {}
    for v in C.sweep(GRID):
        d = build(v)
        row = dict(v)
        for per, mask in (("train", d["tr"]), ("val", d["va"]), ("all", d["tr"] | d["va"])):
            bd = budget(d, mask)
            row[f"{per}_mse_naive"] = bd["total"]
            row[f"{per}_national_share"] = bd["national"] / bd["total"]
            row[f"{per}_local_share"] = bd["local"] / bd["total"]
            row[f"{per}_cross_share"] = bd["cross"] / bd["total"]
        b = fit_b(d["dev"], d["dL"], d["tr"])
        for per, mask in (("train", d["tr"]), ("val", d["va"])):
            bt = budget(d, mask, b)
            row[f"{per}_mse_twopart"] = bt["total"]
            row[f"{per}_mse_ratio"] = bt["total"] / row[f"{per}_mse_naive"]
            row[f"{per}_local_removed"] = 1 - bt["local"] / budget(d, mask)["local"]
        ev, we, we_r = evaluate(d)
        row.update(ev)
        rows.append(row)
        store[C.variant_slug(v)] = (d, ev, we, we_r)
        print(C.variant_slug(v), f"nat share {row['all_national_share']:.2f}",
              f"val {row['val_twopart']:.2f} roll {row['roll_twopart']:.2f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results.csv", index=False)
    return res, store


def key(t, **kw):
    return C.variant_slug({"type": t, **{**DEFAULT, **kw}} if False else
                          {"type": t, "national": DEFAULT["national"],
                           "market_set": DEFAULT["market_set"], "horizon": DEFAULT["horizon"], **kw})


def get(store, t, **kw):
    k = key(t, **kw)
    if k not in store:
        v = {"type": t, **DEFAULT, **kw}
        d = build(v)
        ev, we, we_r = evaluate(d)
        store[k] = (d, ev, we, we_r)
    return store[k]


# --------------------------------------------------------------- figures --
def savefig(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def fig_hero(store):
    """Error budget: naive vs two-part, share of naive's squared error (train, validation)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    tab = []
    for ax, t in zip(axes, C.TYPES):
        d = get(store, t)[0]
        b = fit_b(d["dev"], d["dL"], d["tr"])
        x = 0
        for per, mask, lab in (("train", d["tr"], "train\n(rule fitted here)"),
                               ("val", d["va"], "validation\n(out of sample)")):
            n, tp = budget(d, mask), budget(d, mask, b)
            tot = n["total"]
            for i, (name, bd) in enumerate((("naive", n), ("two-part", tp))):
                xs = x + i * 0.9
                ax.bar(xs, bd["national"] / tot * 100, 0.8, color=ORANGE,
                       label="national swing" if (x == 0 and i == 0) else None)
                ax.bar(xs, bd["local"] / tot * 100, 0.8, bottom=bd["national"] / tot * 100,
                       color=BLUE, label="local move (city vs national)" if (x == 0 and i == 0) else None)
                if name == "two-part":
                    ax.bar(xs, (n["local"] - bd["local"]) / tot * 100, 0.8,
                           bottom=(bd["national"] + bd["local"]) / tot * 100, fill=False,
                           ec=BLUE, ls="--", hatch="//", lw=1.2, label="removed by the local rule" if x == 0 else None)
                    ax.text(xs, bd["total"] / tot * 100 + 1.5, f"{bd['total']/tot*100:.0f}%", ha="center", fontsize=10, weight="bold")
                else:
                    ax.text(xs, 101.5, "100%", ha="center", fontsize=10, weight="bold")
                ax.text(xs, bd["national"] / tot * 50, f"{bd['national']/tot*100:.0f}%", ha="center",
                        va="center", color="black", fontsize=9)
                ax.text(xs, bd["national"] / tot * 100 + bd["local"] / tot * 50,
                        f"{bd['local']/tot*100:.0f}%", ha="center", va="center", color="white", fontsize=9)
                ax.text(xs, -5, name, ha="center", fontsize=9)
            ax.text(x + 0.45, -13, lab, ha="center", fontsize=9, va="top")
            tab.append(dict(type=t, period=per, national_pct=n["national"] / tot * 100,
                            local_pct=n["local"] / tot * 100, twopart_total_pct=tp["total"] / tot * 100,
                            local_removed_pct=(1 - tp["local"] / n["local"]) * 100, b=b,
                            mse_naive_usd2=tot))
            x += 2.4
        ax.set_title(f"{t}", weight="bold")
        ax.set_xticks([]); ax.set_ylim(0, 126)
        ax.axhline(100, color="k", lw=0.5)
    axes[0].set_ylabel("share of the naive forecast's squared error (%)\n4-week-ahead price, 42 metros")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Where the forecast error comes from, and what a local rule removes", y=1.08, weight="bold")
    savefig(fig, "fig1_hero_error_budget.png")
    pd.DataFrame(tab).to_csv(HERE / "error_budget.csv", index=False)


def half_year(dates):
    return pd.Series([f"{x.year}H{1 if x.month <= 6 else 2}" for x in dates])


def fig_halfyear(store):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5))
    rows = []
    for ax, t in zip(axes, C.TYPES):
        d = get(store, t)[0]
        b = fit_b(d["dev"], d["dL"], d["tr"])
        hy = half_year(d["dates"]).values
        labs = [h for h in dict.fromkeys(hy) if (d["ok"] & (hy == h)).sum() >= 4]
        for gi, hlab in enumerate(labs):
            mask = d["ok"] & (hy == hlab)
            if mask.sum() < 4:
                continue
            n, tp = budget(d, mask), budget(d, mask, b)
            oos = bool(d["va"][mask].mean() > 0.5)
            for i, (bd, nm) in enumerate(((n, "naive"), (tp, "two-part"))):
                xs = gi * 2.6 + i * 0.95
                ax.bar(xs, bd["national"], 0.85, color=ORANGE, hatch="" if not oos else "..",
                       label="national swing" if gi == 0 and i == 0 else None, ec="white")
                ax.bar(xs, bd["local"], 0.85, bottom=bd["national"], color=BLUE if i == 0 else SKY,
                       label=("local move, naive" if gi == 0 and i == 0 else
                              "local move left after the rule" if gi == 0 and i == 1 else None), ec="white")
                ax.text(xs, bd["total"], nm, ha="center", va="bottom", fontsize=7, rotation=90)
            rows.append(dict(type=t, half_year=hlab, n_origin_weeks=int(mask.sum()),
                             out_of_sample=oos, national_share=n["national"] / n["total"],
                             mse_naive=n["total"], mse_twopart=tp["total"],
                             local_removed=1 - tp["local"] / n["local"]))
        ax.set_xticks([gi * 2.6 + 0.47 for gi, h in enumerate(labs)])
        ax.set_xticklabels([h + (" (val.)" if h == "2017H2" else "") for h in labs])
        ax.set_ylabel("mean squared error\nof 4-week price change (USD$^2$)")
        ax.set_title(f"{t}  (by half-year of the forecast origin)", loc="left", weight="bold")
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    savefig(fig, "fig2_error_budget_by_half_year.png")
    pd.DataFrame(rows).to_csv(HERE / "error_budget_half_year.csv", index=False)


def variance_ratio(S: pd.DataFrame, ks, last):
    S = S[S.index <= last]
    v1 = S.diff().var()
    return pd.DataFrame({k: S.diff(k).var() / (k * v1) for k in ks}).T


def fig_variance_ratio(store):
    ks = list(range(1, 27))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    rows = []
    for ax, t in zip(axes, C.TYPES):
        d = get(store, t)[0]
        P = d["P"]
        last = CAL[IV - 4]
        vr = variance_ratio(P, ks, last)
        q1, med, q3 = vr.quantile(.25, axis=1), vr.median(axis=1), vr.quantile(.75, axis=1)
        nat_med = variance_ratio(P.median(axis=1).to_frame("n"), ks, last)["n"]
        nat_mean = variance_ratio(P.mean(axis=1).to_frame("n"), ks, last)["n"]
        # control: independent random walks of the same length -> sample bias of the estimator
        T = int((P.index <= last).sum())
        sims = []
        for _ in range(100):
            W = pd.DataFrame(RNG.standard_normal((T, 42)).cumsum(0))
            sims.append(variance_ratio(W, ks, W.index[-1]).median(axis=1).values)
        sim = np.mean(sims, axis=0)
        ax.axhline(1, color="k", ls="--", lw=1.2, label="random walk (=1)")
        ax.plot(ks, sim, color=GREY, lw=1.5, ls=":", label="what a true random walk\nshows in this sample")
        ax.fill_between(ks, q1, q3, color=BLUE, alpha=0.25, label="42 metros, middle half")
        ax.plot(ks, med, color=BLUE, lw=2.2, label="metros, median")
        ax.plot(ks, nat_mean, color=ORANGE, lw=2.2, label="national (mean of metros)")
        ax.plot(ks, nat_med, color=VERM, lw=1.5, ls="--", label="national (median of metros)")
        ax.set_title(t, weight="bold"); ax.set_xlabel("weeks k"); ax.set_ylim(0, 1.15)
        for k in (2, 4, 8, 13, 26):
            rows.append(dict(type=t, k=k, metros_median=med[k], metros_q1=q1[k], metros_q3=q3[k],
                             national_median=nat_med[k], national_mean=nat_mean[k], random_walk_sim=sim[k - 1]))
    axes[0].set_ylabel("variance of k-week change /\n(k x variance of 1-week change)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Local prices are pulled back; the national price is not (much)", weight="bold")
    fig.tight_layout()
    savefig(fig, "fig3_variance_ratio.png")
    pd.DataFrame(rows).to_csv(HERE / "variance_ratio.csv", index=False)


def fig_seasonality(store):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cols = {2015: BLUE, 2016: ORANGE, 2017: GREEN}
    rows = []
    months = pd.to_datetime([f"2016-{m:02d}-01" for m in range(1, 13)]).day_of_year
    for ax, t in zip(axes, C.TYPES):
        d = get(store, t)[0]
        nat = d["P"].median(axis=1)
        nat = nat[nat.index < VAL_END]
        for yr, g in nat.groupby(nat.index.year):
            ax.plot(g.index.day_of_year, g.values, color=cols[yr], lw=2,
                    label=f"{yr}" + (" (to Nov)" if yr == 2017 else ""))
        ax.set_xticks(months); ax.set_xticklabels(list("JFMAMJJASOND"))
        ax.set_title(t, weight="bold"); ax.set_ylabel("national price (USD per avocado)")
        ax.set_xlabel("calendar month")
        # same-week correlations (levels and 4-week moves)
        s = {y: g.values for y, g in nat.groupby(nat.index.year)}
        mv = (nat.shift(-4) - nat).dropna()
        mvy = {y: g.values for y, g in mv.groupby(mv.index.year)}
        for a, b_ in ((2015, 2016), (2016, 2017)):
            n_ = min(len(s[a]), len(s[b_]), 48)
            m_ = min(len(mvy[a]), len(mvy[b_]), 44)
            rows.append(dict(type=t, pair=f"{a} vs {b_}", corr_levels=np.corrcoef(s[a][:n_], s[b_][:n_])[0, 1],
                             corr_4wk_moves=np.corrcoef(mvy[a][:m_], mvy[b_][:m_])[0, 1]))
    axes[0].legend(frameon=False)
    fig.suptitle("The years do not line up: no reliable calendar pattern", weight="bold")
    fig.tight_layout()
    savefig(fig, "fig4_seasonality_by_year.png")
    pd.DataFrame(rows).to_csv(HERE / "seasonality_corr.csv", index=False)


def fig_eval(store, res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, t in zip(axes, C.TYPES):
        r = res[(res.type == t) & (res.national == "mean") & (res.market_set == "metros")
                & (res.horizon == 4)].iloc[0]
        ypos, labels = [], []
        y = 0
        for tag, name in (("val", "validation\n(17 weeks)"), ("roll", "rolling, train+val\n(expanding fit)")):
            ax.plot([1, 1], [y - .3, y + .3], color="k", lw=0)
            for k, col, lab in (("twopart", BLUE, "two-part (national naive + local rule)"),
                                ("mean3", GREY, "mean of last 3 weeks")):
                v, lo, hi = r[f"{tag}_{k}"], r[f"{tag}_{k}_lo"], r[f"{tag}_{k}_hi"]
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", color=col, capsize=4, ms=7,
                            label=lab if tag == "val" else None)
                ax.text(hi + .01, y, f"{v:.2f}", va="center", fontsize=9)
                y -= 0.4
            ypos.append(y + 0.6); labels.append(name); y -= 0.5
        ax.axvline(1, color="k", ls="--", lw=1.2); ax.text(1.005, 0.4, "naive = 1", fontsize=8)
        ax.set_yticks(ypos); ax.set_yticklabels(labels)
        ax.set_title(t, weight="bold"); ax.set_xlabel("MAE relative to naive (below 1 = better)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Full-price MAE vs naive, 4 weeks ahead (95% block-bootstrap CI)", weight="bold")
    fig.tight_layout()
    savefig(fig, "fig5_forecast_evaluation.png")


def fig_robust(res):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    styles = {("mean", "metros"): (BLUE, "-"), ("median", "metros"): (SKY, "--"),
              ("vol_weighted", "metros"): (GREEN, ":"), ("mean", "all"): (ORANGE, "-"),
              ("median", "all"): (VERM, "--"), ("vol_weighted", "all"): (PINK, ":")}
    for j, t in enumerate(C.TYPES):
        for (nat, ms), (col, ls) in styles.items():
            s = res[(res.type == t) & (res.national == nat) & (res.market_set == ms)].sort_values("horizon")
            axes[0, j].plot(s.horizon, s.all_national_share * 100, color=col, ls=ls, marker="o",
                            label=f"{nat}, {ms}")
            axes[1, j].plot(s.horizon, s.roll_twopart, color=col, ls=ls, marker="o")
        axes[0, j].set_title(t, weight="bold"); axes[0, j].set_ylim(0, 100)
        axes[1, j].axhline(1, color="k", ls="--", lw=1); axes[1, j].set_xlabel("forecast horizon (weeks)")
        axes[1, j].set_ylim(0.85, 1.1); axes[1, j].set_xticks([1, 2, 4, 8])
    axes[0, 0].set_ylabel("national share of naive\nsquared error (%)")
    axes[1, 0].set_ylabel("two-part MAE / naive MAE\n(rolling evaluation)")
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("Robustness over national definition, market set and horizon", weight="bold")
    fig.tight_layout()
    savefig(fig, "fig6_robustness.png")


def fig_national(store):
    """National series only: does anything beat naive? (median-of-metros national)"""
    H = 4
    fig, ax = plt.subplots(figsize=(8, 4))
    rows, w = [], 0.2
    for ti, t in enumerate(C.TYPES):
        P = get(store, t)[0]["P"]
        nat = P.median(axis=1)
        fc = {"mean of last 3": nat.rolling(3).mean(),
              "last year's move": nat + (nat.shift(52 - H) - nat.shift(52)),
              "half of last year's move": nat + 0.5 * (nat.shift(52 - H) - nat.shift(52))}
        tgt = nat.shift(-H)
        last = CAL[IV - H]
        for pi, (per, mask) in enumerate((
                ("train (2016+)", (nat.index >= "2016-01-01") & (nat.index < TRAIN_END - pd.Timedelta(weeks=H))),
                ("validation", (nat.index >= TRAIN_END) & (nat.index <= last)))):
            en = (tgt - nat).abs()[mask]
            for fi, (name, f) in enumerate(fc.items()):
                e = (tgt - f).abs()[mask]
                r = e.sum() / en.sum()
                lo, hi = block_ci(e.values, en.values)
                rows.append(dict(type=t, period=per, forecast=name, rel_mae=r, lo=lo, hi=hi))
    r = pd.DataFrame(rows)
    names = list(fc)
    cols = [GREY, VERM, ORANGE]
    xs = 0
    ticks, tl = [], []
    for t in C.TYPES:
        for per in ("train (2016+)", "validation"):
            for fi, nm in enumerate(names):
                q = r[(r.type == t) & (r.period == per) & (r.forecast == nm)].iloc[0]
                ax.bar(xs + fi * w, q.rel_mae, w * 0.9, color=cols[fi], label=nm if xs == 0 else None)
                ax.errorbar(xs + fi * w, q.rel_mae, yerr=[[q.rel_mae - q.lo], [q.hi - q.rel_mae]], color="k", lw=1)
            ticks.append(xs + w); tl.append(f"{t}\n{per}"); xs += 1
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=8)
    ax.set_ylabel("MAE relative to naive"); ax.set_ylim(0.6, 2.4)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.set_title("National price, 4 weeks ahead: nothing beats 'no change'", weight="bold")
    savefig(fig, "fig7_national_forecasts.png")
    r.to_csv(HERE / "national_forecasts.csv", index=False)


# ------------------------------------------------------------------ main --
def main():
    res, store = run_grid()
    full = len(res) == np.prod([len(g) for g in GRID.values()])
    fig_hero(store)
    fig_halfyear(store)
    fig_variance_ratio(store)
    fig_seasonality(store)
    fig_national(store)
    if full:
        fig_eval(store, res)
        fig_robust(res)
    print("done")


if __name__ == "__main__":
    main()
