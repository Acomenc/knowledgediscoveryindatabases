"""Shared building blocks for the plots-erik explorations.

Every exploration script imports from here so that market sets, change
measures, splits and the alignment score mean the same thing everywhere.

Sweep convention
----------------
Each script declares a ``GRID`` dict (parameter -> list of values) at the top
and iterates ``for v in sweep(GRID):``. Any parameter can be narrowed or
extended from the command line without editing code:

    uv run python boxplots/analyze.py --set type=organic --set measure=log,pct

Each variant writes its figures with ``variant_slug(v)`` in the filename and
appends one row of numeric results to the script's ``results.csv``.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "avocado.csv"

# Region hierarchy in the source data. TotalUS is the exact sum of the eight
# macro regions; the macro regions contain the metros. The three state-level
# areas are not aggregates of other series but are not metros either; the
# "metros" set matches the 42-market universe used in ../inventory/.
TOTAL = "TotalUS"
MACRO = ["California", "GreatLakes", "Midsouth", "Northeast", "Plains",
         "SouthCentral", "Southeast", "West"]
STATE_LEVEL = ["NorthernNewEngland", "SouthCarolina", "WestTexNewMexico"]

SIZES = {"4046": "small", "4225": "large", "4770": "xlarge"}
TYPES = ["conventional", "organic"]

# Chronological split identical to forecasting_algorithms_features.ipynb:
# first 80 % of the weekly calendar train, next 10 % validation, rest test.
# Explorations must not use the test period for any choice.
TRAIN_FRAC, VAL_FRAC = 0.8, 0.9


def load(raw: bool = False) -> pd.DataFrame:
    """Return the avocado data in long form with a parsed, sorted Date.

    Columns: Date, region, type, AveragePrice, TotalVolume, small, large,
    xlarge, TotalBags, SmallBags, LargeBags, XLargeBags.
    """
    df = pd.read_csv(DATA, parse_dates=["Date"])
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    if not raw:
        df = df.rename(columns={**SIZES, "Total Volume": "TotalVolume",
                                "Total Bags": "TotalBags", "Small Bags": "SmallBags",
                                "Large Bags": "LargeBags", "XLarge Bags": "XLargeBags"})
    return df.sort_values(["type", "region", "Date"]).reset_index(drop=True)


def calendar(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.date_range(df["Date"].min(), df["Date"].max(), freq="W-SUN")


def split_dates(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(train_end, val_end): first week of validation and of test."""
    cal = calendar(df)
    return cal[int(len(cal) * TRAIN_FRAC)], cal[int(len(cal) * VAL_FRAC)]


def markets(df: pd.DataFrame, market_set: str) -> list[str]:
    """Market universe.

    metros  - 42 metro markets (no aggregates, no state-level areas)
    macro   - the 8 macro regions that sum to TotalUS
    all     - every region except TotalUS (mixes hierarchy levels; the
              setup used in the current forecasting notebook)
    """
    regions = sorted(df["region"].unique())
    if market_set == "metros":
        return [r for r in regions if r not in {TOTAL, *MACRO, *STATE_LEVEL}]
    if market_set == "macro":
        return list(MACRO)
    if market_set == "all":
        return [r for r in regions if r != TOTAL]
    raise ValueError(f"unknown market_set {market_set!r}")


def wide(df: pd.DataFrame, avocado_type: str, value: str = "AveragePrice",
         market_set: str = "metros") -> pd.DataFrame:
    """Date x market matrix on the full weekly calendar (missing weeks = NaN)."""
    sub = df[(df["type"] == avocado_type) & df["region"].isin(markets(df, market_set))]
    return sub.pivot(index="Date", columns="region", values=value).reindex(calendar(df))


def changes(prices: pd.DataFrame, measure: str = "diff", periods: int = 1) -> pd.DataFrame:
    """Week-over-week change of a Date x market matrix.

    diff - absolute change in USD
    pct  - relative change in percent
    log  - log return (x100, so comparable in scale to pct)
    z    - absolute change standardised per market (unit variance)
    """
    if measure == "diff":
        return prices.diff(periods)
    if measure == "pct":
        return prices.pct_change(periods, fill_method=None) * 100
    if measure == "log":
        return np.log(prices).diff(periods) * 100
    if measure == "z":
        d = prices.diff(periods)
        return d / d.std()
    raise ValueError(f"unknown measure {measure!r}")


def reference(chg: pd.DataFrame, kind: str = "loo_mean") -> pd.DataFrame:
    """Cross-market reference movement for each market and week.

    loo_mean   - mean change of all *other* markets (leave-one-out, so a market
                 never contributes to its own reference)
    loo_median - median change of all other markets
    Returns a Date x market matrix aligned with ``chg``.
    """
    if kind == "loo_mean":
        total, count = chg.sum(axis=1, min_count=1), chg.notna().sum(axis=1)
        return chg.apply(lambda col: (total - col.fillna(0)) / (count - col.notna()))
    if kind == "loo_median":
        return pd.DataFrame({m: chg.drop(columns=m).median(axis=1) for m in chg.columns})
    raise ValueError(f"unknown reference {kind!r}")


def alignment(chg: pd.DataFrame, ref: pd.DataFrame, method: str = "pearson",
              lag: int = 0) -> pd.Series:
    """Per-market correlation between its change and the reference change.

    lag > 0 correlates the market at t with the reference at t - lag
    (the market follows the others).
    """
    out = {}
    for m in chg.columns:
        pair = pd.concat([chg[m], ref[m].shift(lag)], axis=1).dropna()
        out[m] = pair.iloc[:, 0].corr(pair.iloc[:, 1], method=method)
    return pd.Series(out).sort_values(ascending=False)


def sweep(grid: dict[str, list], argv: list[str] | None = None):
    """Yield one dict per combination of ``grid``; ``--set k=a,b`` overrides."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", action="append", default=[], metavar="KEY=V1,V2")
    args = parser.parse_args(argv)
    grid = dict(grid)
    for item in args.set:
        key, _, values = item.partition("=")
        if key not in grid:
            raise SystemExit(f"unknown parameter {key!r}; known: {', '.join(grid)}")
        template = grid[key][0]
        grid[key] = [_coerce(v, template) for v in values.split(",")]
    for combo in itertools.product(*grid.values()):
        yield dict(zip(grid.keys(), combo))


def _coerce(value: str, template):
    if isinstance(template, bool):
        return value.lower() in {"1", "true", "yes"}
    if isinstance(template, int):
        return int(value)
    if isinstance(template, float):
        return float(value)
    return value


def variant_slug(v: dict) -> str:
    return "__".join(f"{k}-{val}" for k, val in v.items())


def out_dir(script_file: str) -> Path:
    """Figures directory next to the calling script."""
    d = Path(script_file).resolve().parent / "figures"
    d.mkdir(exist_ok=True)
    return d
