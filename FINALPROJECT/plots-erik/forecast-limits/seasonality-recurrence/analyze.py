"""Reproduce the 2015–2016 avocado seasonality inventory (standard library only)."""

import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import correlation, linear_regression, mean, median

HERE = Path(__file__).resolve().parent
SOURCE = next(p / "avocado.csv" for p in HERE.parents if (p / "avocado.csv").exists())
YEARS = (2015, 2016)
TYPES = ("conventional", "organic")
PERIOD = 52
WEEK = timedelta(weeks=1)
REGIONAL_LABELS = {
    "California", "GreatLakes", "Midsouth", "Northeast", "NorthernNewEngland",
    "Plains", "SouthCarolina", "SouthCentral", "Southeast", "West",
    "WestTexNewMexico",
}
VARIANTS = (
    ("raw_weekly", False, 1),
    ("raw_four_week", False, 4),
    ("detrended_weekly", True, 1),
    ("detrended_four_week", True, 4),
)
FLAT_US_ORGANIC_BLOCKS = (25, 29)


def weekly_grid(first, last):
    return [first + WEEK * i for i in range((last - first) // WEEK + 1)]


def load_prices():
    coverage = defaultdict(set)
    prices = defaultdict(dict)
    with SOURCE.open(newline="") as file:
        for row in csv.DictReader(file):
            series = (row["region"], row["type"])
            day = date.fromisoformat(row["Date"])
            if day.weekday() != 6 or day in coverage[series]:
                raise ValueError(f"Non-Sunday or duplicate observation: {series}, {day}")
            coverage[series].add(day)
            if day.year in YEARS:
                prices[series][day] = float(row["AveragePrice"])

    all_dates = set.union(*coverage.values())
    grid = weekly_grid(min(all_dates), max(all_dates))
    print(f"Date audit: {len(coverage)} series, {len(grid)} Sundays, {grid[0]} to {grid[-1]}")
    for series, observed in sorted(coverage.items()):
        missing = sorted(set(grid) - observed)
        if missing:
            print(f"Missing for {series}: {', '.join(map(str, missing))}")

    dates = {year: [day for day in grid if day.year == year] for year in YEARS}
    if any(len(days) != PERIOD for days in dates.values()):
        raise ValueError("Both discovery years must contain 52 Sundays")
    if any(later - earlier != PERIOD * WEEK for earlier, later in zip(*dates.values())):
        raise ValueError("Discovery Sundays must align at an exact 52-week lag")
    return dates, prices


def ordered_prices(market, dates, prices):
    return {
        kind: [[prices[market, kind][day] for day in dates[year]] for year in YEARS]
        for kind in TYPES
    }


def profile(values, detrend, blocks):
    indices = [i for block in blocks for i in block]
    if detrend:
        slope, intercept = linear_regression(indices, [values[i] for i in indices])
        values = [value - (intercept + slope * i) for i, value in enumerate(values)]
    return [mean(values[i] for i in block) for block in blocks]


def recurrence_row(market, measure, annual, variant, detrend, block, omit_blocks=()):
    blocks = [
        range(i, i + block) for i in range(0, PERIOD, block)
        if i + 1 not in omit_blocks
    ]
    earlier, later = [profile(values, detrend, blocks) for values in annual]
    peak_2015 = blocks[earlier.index(max(earlier))].start + 1
    peak_2016 = blocks[later.index(max(later))].start + 1
    distance = abs(peak_2016 - peak_2015)
    return {
        "market": market,
        "measure": measure,
        "variant": variant,
        "weeks_per_point": block,
        "paired_points": len(earlier),
        "pearson_r": correlation(earlier, later),
        "peak_start_week_2015": peak_2015,
        "peak_start_week_2016": peak_2016,
        "peak_distance_weeks": min(distance, PERIOD - distance),
        "range_2015_usd": max(earlier) - min(earlier),
        "range_2016_usd": max(later) - min(later),
        "full_year_mean_2015_usd": mean(annual[0]),
        "full_year_mean_2016_usd": mean(annual[1]),
    }


def deviations(annual, reference):
    return [[value - base for value, base in zip(year, base_year)]
            for year, base_year in zip(annual, reference)]


def recurrence_rows(market, prices, national_prices):
    measures = {**prices, "organic_premium": deviations(prices["organic"], prices["conventional"])}
    for measure, annual in measures.items():
        for variant, detrend, block in VARIANTS:
            yield recurrence_row(market, measure, annual, variant, detrend, block)
        if market != "TotalUS" and measure in TYPES:
            relative = deviations(annual, national_prices[measure])
            yield recurrence_row(
                market, measure, relative,
                "detrended_four_week_minus_same_type_us", True, 4,
            )
            if measure == "organic":
                yield recurrence_row(
                    market, measure, relative,
                    "detrended_four_week_minus_same_type_us_omit_flat_blocks",
                    True, 4, FLAT_US_ORGANIC_BLOCKS,
                )
        if measure == "organic":
            yield recurrence_row(
                market, measure, annual, "detrended_four_week_omit_flat_blocks",
                True, 4, FLAT_US_ORGANIC_BLOCKS,
            )


def trend_components(values):
    # In a common linear trend + week-effects fit, differencing the paired
    # weeks cancels the week effects. Divide the mean difference by 52.
    slope = mean(values[i + PERIOD] - values[i] for i in range(PERIOD)) / PERIOD
    level = mean(values)
    midpoint = (len(values) - 1) / 2
    linear = [level + slope * (i - midpoint) for i in range(len(values))]

    # Average two consecutive 52-week means to center the even-length window.
    half = PERIOD // 2
    moving = [None] * len(values)
    for i in range(half, len(values) - half):
        left, right = i - half, i + half
        moving[i] = (mean(values[left:right]) + mean(values[left + 1:right + 1])) / 2
    return {"linear_with_week_effects": linear, "centered_52_week_average": moving}


def decomposition_rows(market, kind, days, values):
    for variant, trends in trend_components(values).items():
        detrended_by_week = defaultdict(list)
        for i, (value, trend) in enumerate(zip(values, trends)):
            if trend is not None:
                detrended_by_week[i % PERIOD].append(value - trend)
        week_means = [mean(detrended_by_week[week]) for week in range(PERIOD)]
        center = mean(week_means)
        for i, (day, value, trend) in enumerate(zip(days, values, trends)):
            samples = detrended_by_week[i % PERIOD]
            seasonal = week_means[i % PERIOD] - center
            yield {
                "market": market,
                "type": kind,
                "variant": variant,
                "date": day,
                "sunday_of_year": i % PERIOD + 1,
                "price_usd": value,
                "trend_usd": trend,
                "seasonal_usd": seasonal,
                "remainder_usd": value - trend - seasonal if trend is not None else None,
                "observations_for_seasonal_phase": len(samples),
            }


def write_table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: f"{value:.8f}" if isinstance(value, float) else value
                for key, value in row.items()
            })


def main():
    dates, prices = load_prices()
    days = dates[2015] + dates[2016]
    local_markets = sorted({market for market, _ in prices} - REGIONAL_LABELS - {"TotalUS"})
    eligible = [
        market for market in local_markets
        if all(set(prices[market, kind]) == set(days) for kind in TYPES)
    ]
    national = ordered_prices("TotalUS", dates, prices)
    flat = [day for day, value in zip(dates[2015], national["organic"][0]) if value == 1]
    print(f"TotalUS organic $1.00 observations in 2015: {', '.join(map(str, flat))}")
    market_prices = {market: ordered_prices(market, dates, prices) for market in eligible}
    recurrence = [
        row for market, annual in {**market_prices, "TotalUS": national}.items()
        for row in recurrence_rows(market, annual, national)
    ]
    print(f"Complete local markets: {len(eligible)} of {len(local_markets)}")

    conventional = [
        row for row in recurrence
        if row["market"] != "TotalUS" and row["measure"] == "conventional"
        and row["variant"] == "detrended_four_week"
    ]
    midpoint = median(row["pearson_r"] for row in conventional)
    representative = min(
        conventional, key=lambda row: (abs(row["pearson_r"] - midpoint), row["market"])
    )["market"]
    print(f"Representative local market (median conventional correlation): {representative}")
    decomposition = [
        row for market in (representative, "TotalUS")
        for kind, (earlier, later) in ordered_prices(market, dates, prices).items()
        for row in decomposition_rows(market, kind, days, earlier + later)
    ]
    write_table(HERE / "recurrence.tsv", recurrence)
    write_table(HERE / "decomposition.tsv", decomposition)


if __name__ == "__main__":
    main()
