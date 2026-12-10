"""Reproduce the two-year market comparison and its standalone figure."""

import csv
from datetime import date, timedelta
from decimal import Decimal
from itertools import combinations, pairwise
from math import sqrt
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


HERE = Path(__file__).resolve().parent
SOURCE = next(p / "avocado.csv" for p in HERE.parents if (p / "avocado.csv").exists())
START = {2015: date(2015, 1, 4), 2016: date(2016, 1, 3)}
FLORIDA = {"Jacksonville", "MiamiFtLauderdale", "Orlando", "Tampa"}
# Same exclusions as the parent clustering analysis.
AGGREGATES = {
    "California", "GreatLakes", "Midsouth", "Northeast", "NorthernNewEngland",
    "Plains", "SouthCarolina", "SouthCentral", "Southeast", "TotalUS", "West",
    "WestTexNewMexico",
}


def load_prices():
    calendars = {
        year: [start + timedelta(weeks=i) for i in range(52)]
        for year, start in START.items()
    }
    observed = {year: {} for year in calendars}
    with SOURCE.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            market = row["region"]
            if row["type"] != "conventional" or market in AGGREGATES:
                continue
            week = date.fromisoformat(row["Date"])
            if week.year not in calendars:
                continue
            prices = observed[week.year].setdefault(market, {})
            cents = Decimal(row["AveragePrice"]) * 100
            if week in prices or cents != cents.to_integral_value():
                raise ValueError(f"Duplicate row or non-cent price for {market} on {week}")
            prices[week] = int(cents)

    markets = sorted(observed[2015])
    if len(markets) != 42 or set(markets) != set(observed[2016]):
        raise ValueError("Expected the same 42 conventional markets in both years")
    levels = {}
    for year, calendar in calendars.items():
        if any(set(prices) != set(calendar) for prices in observed[year].values()):
            raise ValueError(f"Expected 52 aligned Sundays in {year}")
        levels[year] = {
            market: [observed[year][market][week] for week in calendar]
            for market in markets
        }
    return calendars, levels


def measure(levels):
    changes = {market: [b - a for a, b in pairwise(weeks)] for market, weeks in levels.items()}
    # Integer sums keep ranking and ties exact. All denominators are shared.
    price_sums = {market: sum(weeks) for market, weeks in levels.items()}
    change_distance = {}
    mean_gap = {}
    for a, b in combinations(levels, 2):
        mean_gap[a, b] = abs(price_sums[a] - price_sums[b])
        change_distance[a, b] = sum((x - y) ** 2 for x, y in zip(changes[a], changes[b]))
    return changes, change_distance, mean_gap


def pair_key(a, b):
    return (a, b) if a < b else (b, a)


def rank_peers(distances, anchor):
    return sorted(
        (b if a == anchor else a for a, b in distances if anchor in (a, b)),
        key=lambda market: (distances[pair_key(anchor, market)], market),
    )


def dollars_rms(sum_of_squares):
    return sqrt(sum_of_squares / 51) / 100


def plot(calendars, levels, results, anchor, near, contrast):
    plt.rcParams.update({
        "font.size": 13,
        "svg.fonttype": "none",
        "svg.hashsalt": "avocado-market-similarity",
        "text.color": "#142235",
        "axes.labelcolor": "#142235",
        "xtick.color": "#142235",
        "ytick.color": "#142235",
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=.095, right=.97, top=.79, bottom=.15, wspace=.10, hspace=.20)
    title = "Similar average prices can hide different weekly moves"
    fig.text(.095, .945, title, size=24, weight="bold", va="top")
    fig.text(.095, .884, "Conventional avocados  ·  Weekly observations  ·  2015–2016", va="top")

    for col, peer in enumerate((near, contrast)):
        axes[0, col].set_title(f"{anchor} and {peer}", loc="left", weight="bold")
        for row, ax in enumerate(axes[:, col]):
            ax.grid(axis="y", color="#dce1e7", linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.axvline(date(2015, 12, 31), color="#88929d", lw=.9, zorder=1)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            if row == 1:
                ax.axhline(0, color="#88929d", lw=.9, zorder=1)
            for year, dates in calendars.items():
                series = levels[year] if row == 0 else results[year][0]
                dates = dates if row == 0 else dates[1:]
                ax.plot(dates, [v / 100 for v in series[anchor]], color="#215688",
                        lw=2.1, label=anchor if year == 2015 else None)
                ax.plot(dates, [v / 100 for v in series[peer]], color="#ad4915",
                        lw=1.8, ls=(0, (4, 2.5)), label=peer if year == 2015 else None)
        axes[0, col].legend(loc="upper left", frameon=False, ncol=2, fontsize=11)
        axes[1, col].set_xticks(
            [calendars[2015][0], date(2015, 7, 1), calendars[2016][0], date(2016, 7, 1)],
            ["Jan 2015", "Jul", "Jan 2016", "Jul"],
        )
        pair = pair_key(anchor, peer)
        first, second = [100 * dollars_rms(results[year][1][pair]) for year in START]
        mean_gap = results[2015][2][pair] / 52
        axes[0, col].text(.99, .95, f"2015 averages {mean_gap:.1f}¢ apart",
                         ha="right", va="top", transform=axes[0, col].transAxes, fontsize=11)
        axes[1, col].text(0, -.26, f"RMS gap in weekly changes   {first:.1f}¢ → {second:.1f}¢",
                         transform=axes[1, col].transAxes, fontsize=11)

    axes[0, 0].set_ylabel("Price (USD)")
    # Reserve room for the legend and mean gap above the price traces.
    bottom, top = axes[0, 0].get_ylim()
    axes[0, 0].set_ylim(bottom, top + .14 * (top - bottom))
    axes[1, 0].set_ylabel("Weekly change (USD)")
    axes[1, 0].set_xlim(calendars[2015][0], calendars[2016][-1])
    fig.text(.095, .027, "Source  U.S. avocado data · AveragePrice · 42 city and metro markets",
             fontsize=10, color="#364456")
    desc = (
        f"Four line charts compare {anchor} with {near} on the left and {contrast} on the right, "
        "from January 2015 through December 2016. The top row shows weekly prices in dollars. "
        "The bottom row shows Sunday-to-Sunday changes in dollars within each year. "
        f"{anchor} and {near} make similar weekly moves in both years. "
        f"{contrast} had the closest 2015 average to {anchor} outside the Florida group, "
        f"but its weekly changes regularly diverge from {anchor}’s."
    )
    output = HERE / "comparison.svg"
    fig.savefig(output, metadata={"Date": None, "Creator": "analyze.py"})
    plt.close(fig)
    svg = output.read_text(encoding="utf-8")
    start = svg.index("<svg ")
    end = svg.index(">", start)
    svg = (
        svg[:end] + ' role="img" aria-labelledby="chart-title chart-desc">\n'
        f' <title id="chart-title">{escape(title)}</title>\n'
        f' <desc id="chart-desc">{escape(desc)}</desc>' + svg[end + 1:]
    )
    output.write_text(svg, encoding="utf-8")


def main():
    calendars, levels = load_prices()
    results = {year: measure(prices) for year, prices in levels.items()}
    _, distances_2015, mean_gaps_2015 = results[2015]
    anchor = min(FLORIDA, key=lambda a: (
        sum(dollars_rms(distances_2015[pair_key(a, b)]) for b in sorted(FLORIDA - {a})), a,
    ))
    near = rank_peers(distances_2015, anchor)[0]
    contrast = next(peer for peer in rank_peers(mean_gaps_2015, anchor) if peer not in FLORIDA)
    print(f"2015 selection: anchor {anchor}, weekly-change peer {near}, mean-price peer {contrast}")
    for year, (_, distances, mean_gaps) in results.items():
        ranked_pairs = sorted(distances, key=lambda pair: (distances[pair], pair))
        peer_order = rank_peers(distances, anchor)
        mean_order = rank_peers(mean_gaps, anchor)
        print(f"\n{year}: median RMS change gap across {len(ranked_pairs)} pairs "
              f"${dollars_rms(median(distances.values())):.4f}")
        for peer in (near, contrast):
            pair = pair_key(anchor, peer)
            print(f"{peer}: mean gap ${mean_gaps[pair] / 5200:.4f} "
                  f"({anchor} rank {mean_order.index(peer) + 1}/41), "
                  f"RMS change gap ${dollars_rms(distances[pair]):.4f} "
                  f"({anchor} rank {peer_order.index(peer) + 1}/41, "
                  f"all-pair rank {ranked_pairs.index(pair) + 1}/861)")
    retained = sum(
        rank_peers(distances_2015, market)[0] == rank_peers(results[2016][1], market)[0]
        for market in levels[2015]
    )
    print(f"\nMarkets retaining their closest weekly-change peer: {retained}/42")
    plot(calendars, levels, results, anchor, near, contrast)


if __name__ == "__main__":
    main()
