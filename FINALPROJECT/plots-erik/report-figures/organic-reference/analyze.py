"""Compare TotalUS with same-date local references using 2015–2016 rows."""

import csv
import runpy
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
PARENT = runpy.run_path(str(HERE.parents[1] / "forecast-limits" / "seasonality-recurrence" / "analyze.py"))
TYPES = PARENT["TYPES"]
YEARS = PARENT["YEARS"]
OMIT_BLOCKS = PARENT["FLAT_US_ORGANIC_BLOCKS"]
NATIONAL = "TotalUS"
FLAT_WEEKS = range(27, 33)


def load_panel():
    dates = []
    for year in YEARS:
        january = date(year, 1, 1)
        first_sunday = january + timedelta(days=(6 - january.weekday()) % 7)
        dates.append(PARENT["weekly_grid"](first_sunday, date(year, 12, 31)))
    required = set(dates[0] + dates[1])
    panel = defaultdict(dict)
    with PARENT["SOURCE"].open(newline="") as file:
        for row in csv.DictReader(file):
            day = date.fromisoformat(row["Date"])
            if day not in required or row["region"] in PARENT["REGIONAL_LABELS"]:
                continue
            records = panel[row["region"]]
            key = day, row["type"]
            if key in records:
                raise ValueError(f"Duplicate row for {row['region']}, {key}")
            records[key] = float(row["AveragePrice"]), float(row["Total Volume"])

    expected = {(day, kind) for day in required for kind in TYPES}
    markets = sorted(market for market in panel if market != NATIONAL)
    if NATIONAL not in panel or len(markets) != 42 or any(
        records.keys() != expected for records in panel.values()
    ):
        raise ValueError("Expected 42 complete local markets and a complete TotalUS")
    flat = [i for i, day in enumerate(dates[0], 1)
            if panel[NATIONAL][day, "organic"][0] == 1]
    if flat != list(FLAT_WEEKS):
        raise ValueError(f"Unexpected weeks at $1.00 for TotalUS organic: {flat}")
    return dates, markets, panel


def local_stats(panel, markets, day, kind):
    observations = [panel[market][day, kind] for market in markets]
    volume = sum(units for _, units in observations)
    weighted = sum(price * units for price, units in observations) / volume
    return median(price for price, _ in observations), weighted, volume


def premium(panel, market, day):
    return panel[market][day, "organic"][0] - panel[market][day, "conventional"][0]


def weekly_rows(dates, markets, panel):
    for days in dates:
        for week, day in enumerate(days, 1):
            organic, weighted, volume = local_stats(panel, markets, day, "organic")
            _, _, conventional_volume = local_stats(panel, markets, day, "conventional")
            national_price, national_volume = panel[NATIONAL][day, "organic"]
            local_prices = [panel[market][day, "organic"][0] for market in markets]
            q1, _, q3 = quantiles(local_prices, n=4, method="inclusive")
            yield {
                "date": day,
                "sunday_of_year": week,
                "totalus_organic_usd": national_price,
                "local_median_organic_usd": organic,
                "local_weighted_organic_usd": weighted,
                "local_organic_q1_usd": q1,
                "local_organic_q3_usd": q3,
                "local_organic_at_one": local_prices.count(1),
                "totalus_premium_usd": premium(panel, NATIONAL, day),
                "local_median_paired_premium_usd": median(
                    premium(panel, market, day) for market in markets
                ),
                "local_to_totalus_organic_volume": volume / national_volume,
                "local_to_totalus_conventional_volume": (
                    conventional_volume / panel[NATIONAL][day, "conventional"][1]
                ),
            }


def recurrence_rows(dates, markets, panel):
    metrics = defaultdict(list)
    for market in markets:
        others = [other for other in markets if other != market]
        weekly = defaultdict(dict)
        for day in dates[0] + dates[1]:
            organic = panel[market][day, "organic"][0]
            local_premium = premium(panel, market, day)
            center, weighted, _ = local_stats(panel, others, day, "organic")
            weekly["organic", "none"][day] = organic
            weekly["organic", "TotalUS organic"][day] = organic - panel[NATIONAL][day, "organic"][0]
            weekly["organic", "other markets median organic"][day] = organic - center
            weekly["organic", "other markets weighted organic"][day] = organic - weighted
            weekly["paired premium", "none"][day] = local_premium
            weekly["paired premium", "TotalUS premium"][day] = local_premium - premium(
                panel, NATIONAL, day
            )
            weekly["paired premium", "other markets median paired premium"][day] = (
                local_premium - median(premium(panel, other, day) for other in others)
            )

        for (measure, reference), values in weekly.items():
            annual = [[values[day] for day in days] for days in dates]
            for window, omitted in (("all", ()), ("omit blocks 25 and 29", OMIT_BLOCKS)):
                metrics[measure, reference, window].append(PARENT["recurrence_row"](
                    market, measure, annual, window, True, 4, omitted
                ))

    for (measure, reference, window), rows in metrics.items():
        peaks = Counter(row["peak_start_week_2015"] for row in rows)
        modal_week = min(peaks, key=lambda week: (-peaks[week], week))
        yield {
            "measure": measure,
            "subtracted_reference": reference,
            "blocks": window,
            "markets": len(rows),
            "paired_points": rows[0]["paired_points"],
            "median_pearson_r": median(row["pearson_r"] for row in rows),
            "peak_within_4_weeks": sum(row["peak_distance_weeks"] <= 4 for row in rows),
            "r_at_least_0_50_and_peak_within_4": sum(
                row["pearson_r"] >= 0.50 and row["peak_distance_weeks"] <= 4 for row in rows
            ),
            "modal_peak_week_2015": modal_week,
            "markets_at_modal_peak_2015": peaks[modal_week],
            "markets_peaking_week_29_2015": peaks[29],
        }


def main():
    dates, markets, panel = load_panel()
    PARENT["write_table"](HERE / "weekly.tsv", list(weekly_rows(dates, markets, panel)))
    PARENT["write_table"](HERE / "variants.tsv", list(recurrence_rows(dates, markets, panel)))


if __name__ == "__main__":
    main()
