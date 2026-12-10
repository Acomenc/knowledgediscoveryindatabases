"""When does smoothing beat 'last price', and can a simple rule tell in advance?

Family of 4-week-ahead forecasts (naive, mean of last k, EWMA, naive+drift),
accuracy as MAE relative to naive, and a switching rule
  "if the recent trend is weak -> mean of last 3, else -> naive (or drift)"
whose threshold is chosen only from past, fully-resolved forecasts.
No target ever reaches into the test period (targets < val_end).
Run from plots-erik/:  uv run python smoothing-regimes/analyze.py [--set k=v1,v2]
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
    market_set=["metros", "all"],
    horizon=["h4", "avg1-4"],       # 4 weeks ahead only, or mean error of 1..4 weeks ahead
    trend_window=[8, 4, 13],        # weeks used to measure trend strength in the rule
    strong=["naive", "drift"],      # what the rule uses when the trend is strong
    trend_measure=["z", "er", "nat"],  # z: |change| in noise units; er: efficiency ratio; nat: national median % change
)
DEFAULT = dict(type="conventional", market_set="metros", horizon="h4",
               trend_window=8, strong="naive", trend_measure="z")

START = 26          # first forecast origin (needs history for noise estimate)
MIN_HIST = 26       # resolved origins needed before a threshold is chosen
THR_GRID = {"z": np.r_[0.0, np.arange(0.25, 3.01, 0.25), np.inf],
            "er": np.r_[0.0, np.arange(0.1, 1.01, 0.1), np.inf],
            "nat": np.r_[0.0, np.arange(0.02, 0.301, 0.02), np.inf]}   # candidate thresholds per measure
MEASURE_NAME = {"z": "|change| / noise", "er": "efficiency ratio", "nat": "national % change"}
LOOKBACKS = [8, 13, 26]   # weeks of resolved forecasts the track-record rule looks at
METHODS = ["naive", "mean2", "mean3", "mean4", "mean8", "ewma0.3", "ewma0.5", "ewma0.7", "drift", "drift25"]
LABEL = {"naive": "last price", "mean2": "mean 2", "mean3": "mean 3", "mean4": "mean 4",
         "mean8": "mean 8", "ewma0.3": "EWMA 0.3", "ewma0.5": "EWMA 0.5",
         "ewma0.7": "EWMA 0.7", "drift": "last + 4-wk trend", "drift25": "last + 1/4 of trend"}
# Okabe-Ito colourblind-safe
BLUE, ORANGE, GREEN, RED, SKY, YEL, PINK, BLACK = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#F0E442", "#CC79A7", "#000000")
MCOL = {"naive": BLACK, "mean2": SKY, "mean3": BLUE, "mean4": "#005588", "mean8": "#003355",
        "ewma0.3": GREEN, "ewma0.5": "#00775A", "ewma0.7": "#8FD1B8", "drift": ORANGE, "drift25": "#F5CB7A"}


# ---------------------------------------------------------------- core
class Setup:
    """Forecast errors for one (type, market_set, horizon) combination."""

    def __init__(self, df, typ, mset, horizon):
        self.P = C.wide(df, typ, market_set=mset)
        self.train_end, self.val_end = C.split_dates(df)
        self.dates = self.P.index
        self.X = self.P.to_numpy()
        self.T, self.M = self.X.shape
        self.H = [4] if horizon == "h4" else [1, 2, 3, 4]
        self.forecast_all()

    def point(self, name, h):
        P, X = self.P, self.X
        if name == "naive":
            return X
        if name.startswith("mean"):
            return P.rolling(int(name[4:])).mean().to_numpy()
        if name.startswith("ewma"):
            return P.ewm(alpha=float(name[4:]), adjust=False).mean().to_numpy()
        if name in ("drift", "drift25"):
            phi = 1.0 if name == "drift" else 0.25      # share of the recent trend that is continued
            ok4 = np.where(np.arange(self.T) >= 4, 1, np.nan)[:, None]
            return X + phi * h * (X - np.roll(X, 4, axis=0)) / 4 * ok4
        raise ValueError(name)

    def forecast_all(self):
        self.E = {}
        for m in METHODS:
            errs = []
            for h in self.H:
                e = np.full_like(self.X, np.nan)
                e[:-h] = np.abs(self.X[h:] - self.point(m, h)[:-h])
                errs.append(e)
            self.E[m] = np.mean(errs, axis=0)       # nan if any horizon is missing
        # origin t is usable iff its 4-week target is before test and history exists
        ok = np.zeros(self.T, bool)
        for t in range(START, self.T - 4):
            ok[t] = self.dates[t + 4] < self.val_end
        self.ok = ok
        valid = np.isfinite(self.E["naive"])
        for m in METHODS:
            valid &= np.isfinite(self.E[m])
        self.valid = valid & ok[:, None]

    def trend_z(self, w, measure="z"):
        """Trend strength at each origin (uses weeks <= t only); higher = stronger trend.
        z   : |price change over w weeks| / (typical weekly move * sqrt(w))
        er  : efficiency ratio |net change| / sum of |weekly changes| (1 = straight line, 0 = wobble)
        nat : |median over markets of the w-week % change| (market-wide trend, same for all markets)"""
        if measure == "er":
            net = np.abs(self.X - np.roll(self.X, w, axis=0))
            path = self.P.diff().abs().rolling(w).sum().to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                er = net / path
            er[:w] = np.nan
            return er
        if measure == "nat":
            nat = (self.P / self.P.shift(w) - 1).median(axis=1).abs().to_numpy()
            return np.repeat(nat[:, None], self.M, axis=1)
        d = self.P.diff()
        sigma = d.expanding(min_periods=20).std().to_numpy()    # uses weeks <= t only
        chg = np.abs(self.X - np.roll(self.X, w, axis=0))
        chg[:w] = np.nan
        return chg / (sigma * np.sqrt(w))

    # --- aggregation
    def tot(self, m, tmask):
        sel = self.valid & tmask[:, None]
        return np.where(sel, self.E[m], 0).sum()

    def rel(self, m, tmask):
        den = self.tot("naive", tmask)
        return self.tot(m, tmask) / den if den > 0 else np.nan

    def masks(self):
        d = self.dates
        t = np.arange(self.T)
        return dict(
            train=self.ok & (d + pd.Timedelta(weeks=4) < self.train_end),
            val=self.ok & (d >= self.train_end),
            all=self.ok.copy(),
        )


def rule_errors(S, w, strong, measure):
    """Per-origin/market error of the switching rule for every threshold.
    Returns z, err[thr] arrays."""
    z = S.trend_z(w, measure)
    Es, Ex = S.E["mean3"], S.E[strong]
    errs = [np.where(z < thr, Es, Ex) for thr in THR_GRID[measure]]
    return z, errs


def choose_thr(S, errs, origins):
    """Threshold minimising pooled error over the given (resolved) origins."""
    sel = np.zeros(S.T, bool)
    sel[origins] = True
    sel = S.valid & sel[:, None] & np.isfinite(errs[0])
    tots = [np.where(sel, e, 0).sum() for e in errs]
    return int(np.argmin(tots))


def rule_forecast(S, w, strong, measure="z"):
    """Return dict of rule results: fixed-on-train threshold, expanding threshold."""
    z, errs = rule_errors(S, w, strong, measure)
    zv = np.isfinite(z)
    idx = np.arange(S.T)
    resolved = lambda t: idx[(idx >= START) & (idx + 4 <= t) & S.ok]   # target known at t
    # fixed: pick on train-resolved origins only
    train_orig = idx[(idx >= START) & S.ok & (S.dates + pd.Timedelta(weeks=4) < S.train_end)]
    k_fix = choose_thr(S, errs, train_orig)
    # expanding: re-chosen at every origin from resolved past
    exp_err = np.full_like(S.X, np.nan)
    exp_k = np.full(S.T, -1)
    for t in idx[S.ok]:
        r = resolved(t)
        if len(r) < MIN_HIST:
            continue
        k = choose_thr(S, errs, r)
        exp_k[t] = k
        exp_err[t] = errs[k][t]
    return dict(z=z, errs=errs, k_fix=k_fix, exp_err=exp_err, exp_k=exp_k, thrs=THR_GRID[measure])


def agg(S, E, tmask):
    sel = S.valid & tmask[:, None] & np.isfinite(E)
    return np.where(sel, E, 0).sum(), np.where(sel, S.E["naive"], 0).sum()


# ---------------------------------------------------------------- per variant
def run_variant(v, S, store):
    mk = S.masks()
    w, strong = v["trend_window"], v["strong"]
    R = rule_forecast(S, w, strong, v["trend_measure"])
    row = dict(v)
    for per, mask in mk.items():
        for m in METHODS[1:]:
            row[f"rel_{m}_{per}"] = S.rel(m, mask)
    first_eval = np.isfinite(R["exp_err"][:, 0]) & S.ok
    ev_all = first_eval.copy()
    ev_val = first_eval & mk["val"]
    # rule: fixed threshold on train, validation
    E_fix = R["errs"][R["k_fix"]]
    num, den = agg(S, E_fix, mk["val"])
    row["rule_fixed_val"] = num / den
    row["thr_fixed"] = R["thrs"][R["k_fix"]]
    # rule: expanding threshold, validation and rolling over all evaluated origins
    for name, mask in [("val", ev_val), ("roll", ev_all)]:
        num, den = agg(S, R["exp_err"], mask)
        row[f"rule_exp_{name}"] = num / den
    # reference single methods on the same evaluated origins
    for name, mask in [("val", ev_val), ("roll", ev_all)]:
        rels = {m: S.rel(m, mask) for m in METHODS[1:]}
        best = min(rels, key=rels.get)
        row[f"best_single_{name}"] = rels[best]
        row[f"best_single_{name}_name"] = best
        row[f"mean3_{name}"] = rels["mean3"]
        row[f"drift_{name}"] = rels["drift"]
    # best single chosen on train only, evaluated on validation
    trel = {m: S.rel(m, mk["train"]) for m in METHODS[1:]}
    bt = min(trel, key=trel.get)
    row["best_train_name"] = bt
    row["best_train_val"] = S.rel(bt, mk["val"])
    sm = R["exp_k"][ev_all]
    row["share_smooth_roll"] = np.nan  # filled below
    z = R["z"]
    thr_t = np.where(R["exp_k"] >= 0, R["thrs"][np.clip(R["exp_k"], 0, None)], np.nan)
    use_s = (z < thr_t[:, None]) & S.valid & ev_all[:, None]
    row["share_smooth_roll"] = use_s.sum() / (S.valid & ev_all[:, None]).sum()
    # track-record rule: use mean3 if it beat last price over the last L *resolved* forecasts
    dn = np.where(S.valid, S.E["naive"], 0).sum(1)
    dm = np.where(S.valid, S.E["mean3"], 0).sum(1)
    for L in LOOKBACKS:
        res = np.full(S.T, np.nan); ev = np.zeros(S.T, bool)
        for t in np.flatnonzero(S.ok):
            lo = t - 4 - L + 1
            if lo < START:
                continue
            a, b = dm[lo:t - 3].sum(), dn[lo:t - 3].sum()
            res[t] = dm[t] if a < b else dn[t]
            ev[t] = True
        for name, mask in [("val", ev & mk["val"]), ("roll", ev)]:
            row[f"perf{L}_{name}"] = np.nansum(res[mask]) / dn[mask].sum()
            row[f"perf{L}_naive_{name}"] = 1.0
            row[f"perf{L}_mean3_{name}"] = dm[mask].sum() / dn[mask].sum()
    store[slug_key(v)] = (S, R, mk)
    return row


def slug_key(v):
    return C.variant_slug(v)


# ---------------------------------------------------------------- figures
def halfyear(S):
    d = S.dates
    return np.array([f"{x.year}H{1 if x.month <= 6 else 2}" for x in d])


def style(ax):
    ax.grid(alpha=.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def shade_val(ax, S, label=True):
    ax.axvspan(S.train_end, S.val_end, color="#999999", alpha=.2,
               label="validation" if label else None, lw=0)


def rolling_ratio(S, m, w=13):
    num = np.where(S.valid, S.E[m], 0).sum(1)
    den = np.where(S.valid, S.E["naive"], 0).sum(1)
    n = pd.Series(num, S.dates).rolling(w).sum()
    d = pd.Series(den, S.dates).rolling(w).sum()
    r = n / d
    r[~S.ok] = np.nan
    return r


def fig_hero(S, typ, slug):
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True,
                               gridspec_kw=dict(height_ratios=[1, 1.35]))
    last = S.dates[S.dates < S.val_end][-1]
    med = S.P.median(axis=1)
    med = med[med.index <= last]
    a.plot(med.index, med.values, color=BLACK, lw=1.8)
    a.set_ylabel("median metro price\n(USD per avocado)")
    a.set_title(f"{typ.capitalize()} avocados, 42 metros: when does averaging beat the last price?",
                loc="left", fontweight="bold")
    shade_val(a, S)
    a.legend(loc="upper left", frameon=False)
    style(a)
    for m, c, lab in [("mean3", BLUE, "average of last 3 weeks"),
                      ("drift", ORANGE, "last price + 4-week trend")]:
        r = rolling_ratio(S, m).dropna()
        b.plot(r.index, r.values, color=c, lw=2, label=lab)
    b.axhline(1, color=BLACK, lw=1.2)
    b.text(S.dates[S.ok][0], 1.012, "same as last price", fontsize=8, va="bottom")
    shade_val(b, S, label=False)
    b.set_ylabel("4-week-ahead error ÷ error of\n'last price' (13-wk rolling)")
    b.text(0.99, 0.04, "below 1 = better than last price", transform=b.transAxes,
           ha="right", fontsize=9, color="#444")
    b.legend(loc="upper left", frameon=False)
    style(b)
    b.set_xlabel("forecast made in week of (target 4 weeks later; test period never used)")
    fig.tight_layout()
    fig.savefig(FIG / f"fig1_hero__type-{typ}.png", dpi=150)
    plt.close(fig)


def fig_halfyear(Ss, v):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    for ax, typ in zip(axes, C.TYPES):
        S = Ss[typ]
        hy = halfyear(S)
        periods = [p for p in sorted(set(hy[S.ok]))]
        wd = 0.9 / (len(METHODS) - 1)
        for j, m in enumerate(METHODS[1:]):
            vals = [S.rel(m, S.ok & (hy == p)) for p in periods]
            xs = np.arange(len(periods)) + (j - (len(METHODS) - 2) / 2) * wd
            ax.bar(xs, vals, wd, color=MCOL[m], label=LABEL[m])
            for x_, v_ in zip(xs, vals):
                if v_ > 1.3:
                    ax.text(x_, 1.295, f"{v_:.1f}", ha="center", va="top", fontsize=6, rotation=90)
        ax.axhline(1, color=BLACK, lw=1.2)
        ax.set_ylim(0.8, 1.3)
        ax.set_xticks(range(len(periods)))
        ax.set_xticklabels([p + (" (Jul-Nov)" if p == "2017H2" else "") for p in periods])
        ax.set_ylabel("error ÷ error of last price")
        ax.set_title(f"{typ.capitalize()} (42 metros, 4 weeks ahead): below 1.0 beats 'last price'",
                     loc="left", fontweight="bold")
        style(ax)
    axes[0].legend(ncol=5, frameon=False, fontsize=7, loc="upper left")
    fig.text(0.5, 0.005, "half-year of forecast origin", ha="center")
    fig.tight_layout(rect=(0, .02, 1, 1))
    fig.savefig(FIG / "fig2_halfyear_bars.png", dpi=150)
    plt.close(fig)


def fig_mechanism(Ss, store_R, v):
    """Binned by trend strength: rel MAE of mean3 and drift."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    out = {}
    for ax, typ in zip(axes, C.TYPES):
        S = Ss[typ]
        z = S.trend_z(v["trend_window"], v["trend_measure"])
        sel = S.valid & S.ok[:, None] & np.isfinite(z)
        zz = z[sel]
        edges = np.quantile(zz, np.linspace(0, 1, 6))
        b = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, 4)
        xs, labs = np.arange(5), []
        for m, c in [("mean3", BLUE), ("drift", ORANGE)]:
            ys = [np.where(sel & (b == k), S.E[m], 0).sum() / np.where(sel & (b == k), S.E["naive"], 0).sum()
                  for k in range(5)]
            ax.plot(xs, ys, "-o", color=c, lw=2, label=LABEL[m] if m == "drift" else "average of last 3 weeks")
            out[(typ, m)] = ys
        ax.axhline(1, color=BLACK, lw=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{edges[k]:.1f}-{edges[k+1]:.1f}" for k in range(5)], fontsize=8)
        ax.set_xlabel(f"trend strength at forecast time (|{v['trend_window']}-wk change| in noise units; quintiles)")
        ax.set_title(typ.capitalize(), loc="left", fontweight="bold")
        style(ax)
    axes[0].set_ylabel("error ÷ error of last price")
    axes[0].legend(frameon=False)
    fig.suptitle("Trend strength at forecast time does not predict when averaging loses; trend-following loses at every strength",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_mechanism_by_trend.png", dpi=150)
    plt.close(fig)
    return out


def fig_rule(rows, v):
    """Rule vs best single vs naive on validation and in rolling evaluation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, typ in zip(axes, C.TYPES):
        r = rows[(rows.type == typ) & (rows.market_set == v["market_set"]) & (rows.horizon == v["horizon"])
                 & (rows.trend_window == v["trend_window"]) & (rows.strong == v["strong"]) & (rows.trend_measure == v["trend_measure"])].iloc[0]
        labels = ["last price", "mean of 3", "trend (drift)", "best single\n(hindsight)",
                  "trend-strength rule", "track-record rule"]
        cols = [BLACK, BLUE, ORANGE, "#999999", RED, GREEN]
        groups = [("Validation\n(Aug-Nov 2017)", [1, r.mean3_val, r.drift_val, r.best_single_val, r.rule_exp_val, r.perf13_val]),
                  ("Rolling, all weeks\n(2016-2017, expanding)", [1, r.mean3_roll, r.drift_roll, r.best_single_roll, r.rule_exp_roll, r.perf13_roll])]
        for g, (gl, vals) in enumerate(groups):
            for j, (val, c) in enumerate(zip(vals, cols)):
                ax.bar(g * 7 + j, val, 0.85, color=c, label=labels[j] if g == 0 else None)
                ax.text(g * 7 + j, val + .005, f"{val:.2f}", ha="center", fontsize=8)
        ax.axhline(1, color=BLACK, lw=1)
        ax.set_xticks([2.5, 9.5])
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylim(0.8, 1.7)
        ax.set_title(f"{typ.capitalize()}", loc="left", fontweight="bold")
        style(ax)
    axes[0].set_ylabel("error ÷ error of last price")
    axes[0].legend(ncol=2, frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Switching rules (thresholds from past only). Trend rule: {MEASURE_NAME[v['trend_measure']]},\n"
                 f"{v['trend_window']}-wk window, strong trend -> {v['strong']}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_switching_rules.png", dpi=150)
    plt.close(fig)


def fig_rule_rolling(S, R, v):
    """Rolling 13-wk ratio of the rule vs mean3, drift (default variant)."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    num = np.where(S.valid & np.isfinite(R["exp_err"]), R["exp_err"], 0).sum(1)
    den = np.where(S.valid & np.isfinite(R["exp_err"]), S.E["naive"], 0).sum(1)
    r = (pd.Series(num, S.dates).rolling(13).sum() / pd.Series(den, S.dates).rolling(13).sum())
    r[~np.isfinite(R["exp_err"][:, 0])] = np.nan
    for m, c in [("mean3", BLUE), ("drift", ORANGE)]:
        rr = rolling_ratio(S, m)
        rr[~np.isfinite(R["exp_err"][:, 0])] = np.nan
        ax.plot(rr.index, rr.values, color=c, lw=1.5, alpha=.8,
                label="average of last 3" if m == "mean3" else "last + 4-wk trend")
    ax.plot(r.index, r.values, color=RED, lw=2.4, label="trend-strength rule")
    ax.axhline(1, color=BLACK, lw=1.2)
    shade_val(ax, S)
    ax.set_ylabel("error ÷ error of last price\n(13-wk rolling)")
    ax.set_xlabel("forecast made in week of")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_switching_rule_rolling.png", dpi=150)
    plt.close(fig)


def per_market(Ss, v):
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw=dict(width_ratios=[1, 1.5]))
    ac_rows, mk_rows = [], []
    for typ in C.TYPES:
        S = Ss[typ]
        mk = S.masks()
        d = S.P.diff()[S.dates < S.train_end]
        ac = d.apply(lambda c: c.autocorr(1))
        for m_, a_ in ac.items():
            ac_rows.append((typ, m_, a_))
        for j, m_ in enumerate(S.P.columns):
            tm = mk["all"]
            sel = S.valid[:, j] & tm
            for meth in ["mean3", "drift"]:
                mk_rows.append((typ, m_, meth,
                                S.E[meth][sel, j].sum() / S.E["naive"][sel, j].sum(),
                                S.E[meth][S.valid[:, j] & mk["val"], j].sum() / S.E["naive"][S.valid[:, j] & mk["val"], j].sum()))
    ac = pd.DataFrame(ac_rows, columns=["type", "market", "ac1"])
    mm = pd.DataFrame(mk_rows, columns=["type", "market", "method", "rel_all", "rel_val"])
    ax = axes[0]
    for k, (typ, c) in enumerate(zip(C.TYPES, [BLUE, ORANGE])):
        y = ac[ac.type == typ].ac1.values
        ax.boxplot(y, positions=[k], widths=.5, showfliers=False, medianprops=dict(color=BLACK))
        ax.scatter(k + np.random.default_rng(0).uniform(-.18, .18, len(y)), y, color=c, s=22, alpha=.8, zorder=3)
    ax.axhline(0, color=BLACK, lw=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["conventional", "organic"])
    ax.set_ylabel("lag-1 autocorrelation of weekly price change\n(train period; each dot = one metro)")
    ax.set_title("Weekly moves partly undo themselves\n(below 0 = reversal)", loc="left", fontweight="bold")
    style(ax)
    ax = axes[1]
    sub = mm[(mm.method == "mean3")]
    order = sub[sub.type == "conventional"].sort_values("rel_all").market.tolist()
    ypos = {m_: i for i, m_ in enumerate(order)}
    for typ, c, mk_ in [("conventional", BLUE, "o"), ("organic", ORANGE, "s")]:
        s = sub[sub.type == typ]
        ax.scatter(s.rel_all, [ypos[m_] for m_ in s.market], color=c, marker=mk_, s=26, label=typ)
    ax.axvline(1, color=BLACK, lw=1.2)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=7)
    ax.set_xlabel("mean-of-3 error ÷ last-price error (4 wk ahead, 2015-Nov 2017)")
    ax.set_title("Does averaging help in every metro?\n(left of 1.0 = yes)", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_per_market.png", dpi=150)
    plt.close(fig)
    return ac, mm


def fig_robust(res):
    """One row per (type, market set, horizon); rules summarised over their 18 variants
    (3 trend windows x 3 trend measures x 2 fallbacks), dot = median, bar = min-max."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    groups = res.groupby(["type", "market_set", "horizon"], sort=False)
    keys = list(groups.groups)
    y = np.arange(len(keys))
    panels = [("Validation Aug-Nov 2017 (thresholds fixed on train)", "val"),
              ("Rolling over 2016-2017 (expanding thresholds)", "roll")]
    for ax, (title, per) in zip(axes, panels):
        for k, key in enumerate(keys):
            g = groups.get_group(key)
            cols = [("mean3_" + per, BLUE, "mean of last 3", -.22, False),
                    ("rule_fixed_val" if per == "val" else "rule_exp_roll", RED, "trend-strength rule (18 variants)", 0, True),
                    (f"perf13_{per}", GREEN, "track-record rule (13 wk)", .22, False)]
            for col, c, lab, off, rng in cols:
                vals = g[col]
                if rng:
                    ax.plot([vals.min(), vals.max()], [k + off] * 2, color=c, lw=4, alpha=.35, solid_capstyle="round")
                ax.scatter(vals.median(), k + off, color=c, s=40, zorder=3, label=lab if k == 0 else None)
        ax.axvline(1, color=BLACK, lw=1.2)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("error ÷ error of last price (4 wk-trend 'drift' is 1.3-1.7, off-scale)")
        style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{t[:4]} | {m} | {h}" for t, m, h in keys], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Robustness over {len(res)} variants: type | market set | horizon", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_robustness_summary.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    df = C.load()
    cache = {}
    rows, store = [], {}
    variants = list(C.sweep(GRID))
    for v in variants:
        key = (v["type"], v["market_set"], v["horizon"])
        if key not in cache:
            cache[key] = Setup(df, *key)
        rows.append(run_variant(v, cache[key], store))
        print(C.variant_slug(v), f"mean3 val {rows[-1]['rel_mean3_val']:.3f} rule val {rows[-1]['rule_exp_val']:.3f}"
              f" fixed {rows[-1]['rule_fixed_val']:.3f} roll {rows[-1]['rule_exp_roll']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results.csv", index=False)

    # figures for the default variant (needs both types)
    d = DEFAULT
    needed = {t: cache.get((t, d["market_set"], d["horizon"])) or Setup(df, t, d["market_set"], d["horizon"]) for t in C.TYPES}
    for typ in C.TYPES:
        vv = {**d, "type": typ}
        fig_hero(needed[typ], typ, C.variant_slug(vv))
    fig_halfyear(needed, d)
    mech = fig_mechanism(needed, None, d)
    pd.DataFrame([(k[0], k[1], i, x) for k, ys in mech.items() for i, x in enumerate(ys)],
                 columns=["type", "method", "trend_quintile", "rel_mae"]).to_csv(HERE / "mechanism.csv", index=False)
    full = res
    fig_rule(full, d)
    fig_rule_rolling(needed["conventional"], rule_forecast(needed["conventional"], d["trend_window"], d["strong"], d["trend_measure"]), d)
    ac, mm = per_market(needed, d)
    ac.to_csv(HERE / "autocorr_by_market.csv", index=False)
    mm.to_csv(HERE / "per_market_rel_mae.csv", index=False)
    if len(res) > 1:
        fig_robust(res)
    # half-year table
    hrows = []
    for typ in C.TYPES:
        S = needed[typ]; hy = halfyear(S)
        for p in sorted(set(hy[S.ok])):
            for m in METHODS[1:]:
                hrows.append((typ, p, m, S.rel(m, S.ok & (hy == p))))
    pd.DataFrame(hrows, columns=["type", "half_year", "method", "rel_mae"]).to_csv(HERE / "halfyear.csv", index=False)


if __name__ == "__main__":
    main()
