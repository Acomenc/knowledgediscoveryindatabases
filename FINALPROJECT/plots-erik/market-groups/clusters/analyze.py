"""Compare average-linkage partitions of avocado markets in 2015 and 2016."""

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score


DIRECTORY = Path(__file__).resolve().parent
SOURCE = next(p / "avocado.csv" for p in DIRECTORY.parents if (p / "avocado.csv").exists())
YEARS = (2015, 2016)
TYPES = ("conventional", "organic")
CUTS = (2, 3, 4, 5, 6)
PROFILE_CUT = 3
AGGREGATES = {
    "California", "GreatLakes", "Midsouth", "Northeast", "NorthernNewEngland",
    "Plains", "SouthCarolina", "SouthCentral", "Southeast", "TotalUS", "West",
    "WestTexNewMexico",
}


def sundays(year):
    start = date(year, 1, 1)
    first = start + timedelta(days=(6 - start.weekday()) % 7)
    stop = date(year + 1, 1, 1)
    return [first + timedelta(days=offset) for offset in range(0, (stop - first).days, 7)]


def read_discovery_prices():
    prices = {}
    regions = set()
    with SOURCE.open(newline="") as source:
        for row in csv.DictReader(source):
            week = date.fromisoformat(row["Date"])
            if week.year not in YEARS:
                continue
            region = row["region"]
            regions.add(region)
            if region in AGGREGATES:
                continue
            key = row["type"], region, week
            if key in prices:
                raise ValueError(f"Duplicate observation for {key}")
            prices[key] = float(row["AveragePrice"])

    unknown_aggregates = AGGREGATES - regions
    if unknown_aggregates:
        raise ValueError(f"Expected aggregate labels missing from the source: {unknown_aggregates}")
    markets = sorted(regions - AGGREGATES)
    calendars = {year: sundays(year) for year in YEARS}
    expected = {(kind, market, week) for kind in TYPES for market in markets
                for calendar in calendars.values() for week in calendar}
    if prices.keys() != expected:
        missing = sorted(expected - prices.keys())
        unexpected = sorted(prices.keys() - expected)
        raise ValueError(f"Incomplete discovery grid. Missing: {missing}. Unexpected: {unexpected}")
    panels = {(kind, year): np.array([[prices[kind, market, week] for week in weeks]
                                      for market in markets])
              for kind in TYPES for year, weeks in calendars.items()}
    if any(not np.isfinite(panel).all() for panel in panels.values()):
        raise ValueError("Discovery panel contains nonfinite prices")
    return markets, calendars, panels


def representations(prices):
    centered = prices - prices.mean(axis=1, keepdims=True)
    scale = prices.std(axis=1, ddof=0, keepdims=True)
    if (scale == 0).any():
        raise ValueError("Cannot standardize a constant market series")
    return {
        "raw": prices,
        "centered": centered,
        "standardized": centered / scale,
        "weekly_change": np.diff(prices, axis=1),
    }


def fit_partitions(values):
    distances = pdist(values, metric="euclidean") / np.sqrt(values.shape[1])
    tree = linkage(distances, method="average")
    labels = cut_tree(tree, n_clusters=CUTS) + 1
    return squareform(distances), tree[:, 2], dict(zip(CUTS, labels.T))


def pair_overlap(first, second):
    upper = np.triu_indices(len(first), k=1)
    pairs_first = (first[:, None] == first)[upper]
    pairs_second = (second[:, None] == second)[upper]
    return (pairs_first & pairs_second).sum() / (pairs_first | pairs_second).sum()


def diagnostics(distances, heights, labels, mean_labels, count):
    sizes = np.unique(labels, return_counts=True)[1]
    split = len(labels) - count
    return {
        "silhouette": silhouette_score(distances, labels, metric="precomputed"),
        "largest_group": sizes.max(),
        "singletons": (sizes == 1).sum(),
        "last_kept_merge_rms": heights[split - 1],
        "next_merge_rms": heights[split],
        "ari_vs_annual_mean_only": adjusted_rand_score(labels, mean_labels),
    }


def describe_groups(markets, year, prices, distances, labels, other_labels):
    for group in np.unique(labels):
        indices = np.flatnonzero(labels == group)
        within = distances[np.ix_(indices, indices)]
        medoid = indices[within.sum(axis=1).argmin()]
        spread = within[np.triu_indices(len(indices), k=1)]
        raw_means = prices[indices].mean(axis=1)

        overlaps = {}
        for other_group in np.unique(other_labels[indices]):
            shared = np.count_nonzero(other_labels[indices] == other_group)
            union = len(indices) + np.count_nonzero(other_labels == other_group) - shared
            overlaps[other_group] = (shared / union, shared)
        other_group = max(overlaps, key=overlaps.get)
        jaccard, shared = overlaps[other_group]

        group_row = {
            "year": year,
            "group": group,
            "size": len(indices),
            "medoid": markets[medoid],
            "mean_pairwise_rms": spread.mean() if len(spread) else "",
            "lowest_member_mean_price": raw_means.min(),
            "highest_member_mean_price": raw_means.max(),
            "best_group_other_year": other_group,
            "shared_members": shared,
            "member_jaccard": jaccard,
            "members": "|".join(markets[index] for index in indices),
        }
        yield group_row, indices, medoid


def representative_profile(group, indices, medoid, dates, values):
    weeks = dates[-values.shape[1]:]
    lower, upper = np.percentile(values[indices], [25, 75], axis=0)
    return [
        {"year": group["year"], "group": group["group"], "medoid": group["medoid"], "date": week,
         "medoid_value": value, "group_p25": low, "group_p75": high}
        for week, value, low, high in zip(weeks, values[medoid], lower, upper, strict=True)
    ]


def write_rows(filename, rows):
    with (DIRECTORY / filename).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6f}" if isinstance(value, (float, np.floating)) else value
                             for key, value in row.items()})


def main():
    markets, calendars, panels = read_discovery_prices()
    variants, groups, profiles = [], [], []
    for kind in TYPES:
        prices = {year: panels[kind, year] for year in YEARS}
        annual_mean_cuts = {year: fit_partitions(panel.mean(axis=1, keepdims=True))[2]
                            for year, panel in prices.items()}
        values = {year: representations(panel) for year, panel in prices.items()}
        for representation in values[YEARS[0]]:
            fits = {year: fit_partitions(values[year][representation]) for year in YEARS}
            for count in CUTS:
                first, second = (fits[year][2][count] for year in YEARS)
                variant = {"type": kind, "representation": representation, "k": count}
                measures = {
                    "markets": len(markets),
                    "weeks_per_year": values[YEARS[0]][representation].shape[1],
                    "ari_2015_2016": adjusted_rand_score(first, second),
                    "co_clustered_pair_jaccard": pair_overlap(first, second),
                }
                for year, other_year in (YEARS, YEARS[::-1]):
                    distances, heights, cuts = fits[year]
                    labels = cuts[count]
                    checks = diagnostics(distances, heights, labels, annual_mean_cuts[year][count], count)
                    measures.update({f"{name}_{year}": value for name, value in checks.items()})
                    for group, indices, medoid in describe_groups(
                        markets, year, prices[year], distances, labels, fits[other_year][2][count],
                    ):
                        groups.append(variant | group)
                        if count == PROFILE_CUT:
                            profile = representative_profile(
                                group, indices, medoid, calendars[year], values[year][representation],
                            )
                            profiles.extend(variant | row for row in profile)
                variants.append(variant | measures)

    write_rows("variants.csv", variants)
    write_rows("groups.csv", groups)
    write_rows("representatives.csv", profiles)
    print(f"Analyzed {len(markets)} city/metro markets for {', '.join(TYPES)} using {YEARS}.")
    print(f"Wrote {len(variants)} variants, {len(groups)} groups and {len(profiles)} representative observations.")


if __name__ == "__main__":
    main()
