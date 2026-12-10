"""Test regional quartet cohesion after dropping shared price-change weeks."""

import csv
from datetime import date
from itertools import combinations
from pathlib import Path
import sys

import numpy as np


DIRECTORY = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(DIRECTORY.parent))
from clusters import analyze as parent


GROUPS = {
    "Florida": ("conventional", ("Jacksonville", "MiamiFtLauderdale", "Orlando", "Tampa")),
    "Northwest": ("organic", ("Boise", "Portland", "Seattle", "Spokane")),
}
VARIANTS = (("none", 0), ("quartet", 1), ("quartet", 3), ("quartet", 5), ("universe", 5))
PAIR_LEFT, PAIR_RIGHT = np.triu_indices(4, k=1)


def read_volume(markets, calendars):
    volume = {}
    with parent.SOURCE.open(newline="") as source:
        for row in csv.DictReader(source):
            week = date.fromisoformat(row["Date"])
            if week.year in calendars and row["region"] in markets:
                volume[row["type"], row["region"], week] = float(row["Total Volume"])

    panels = {
        (kind, year): np.array([[volume[kind, market, week] for week in weeks]
                                for market in markets])
        for kind in parent.TYPES for year, weeks in calendars.items()
    }
    if any(not np.isfinite(panel).all() or (panel <= 0).any() for panel in panels.values()):
        raise ValueError("Log volume requires positive finite observations")
    return panels


def matched_controls(controls, target, changes, volume):
    # Keep matches fixed across trimming variants. Compare the four sorted
    # market values for each feature after scaling by its market-level spread.
    features = np.column_stack((np.log(changes.std(axis=1)), np.log(np.median(volume, axis=1))))
    features /= features.std(axis=0)
    target_profile = np.sort(features[target], axis=0)
    profiles = np.sort(features[controls], axis=1)
    distances = np.sqrt(((profiles - target_profile) ** 2).mean(axis=(1, 2)))
    count = int(np.ceil(0.01 * len(controls)))
    matched = np.argsort(distances, kind="stable")[:count]
    return matched, distances[matched[0]], distances[matched[-1]]


def summarize(matrix, left, right, matched, lower_is_tighter=False):
    scores = matrix[left, right].mean(axis=1)
    target, controls = scores[0], scores[1:]
    results = {"target": target}
    for label, sample in (("all", controls), ("matched", controls[matched])):
        at_least = sample <= target if lower_is_tighter else sample >= target
        results[f"{label}_median"] = np.median(sample)
        results[f"{label}_pct_as_strong"] = 100 * at_least.mean()
    return results


def write_rows(filename, rows):
    with (DIRECTORY / filename).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6f}" if isinstance(value, (float, np.floating)) else value
                             for key, value in row.items()})


def main():
    markets, calendars, prices = parent.read_discovery_prices()
    if len(markets) != 42:
        raise ValueError(f"Expected 42 markets, got {len(markets)}")
    volumes = read_volume(markets, calendars)
    variants, shocks = [], []
    for group, (kind, members) in GROUPS.items():
        target = np.array([markets.index(market) for market in members])
        outside = sorted(set(range(len(markets))) - set(target))
        controls = np.array(list(combinations(outside, 4)))
        quartets = np.vstack((target, controls))
        left, right = quartets[:, PAIR_LEFT], quartets[:, PAIR_RIGHT]
        for year in parent.YEARS:
            dates = np.array(calendars[year][1:])
            changes = np.diff(prices[kind, year], axis=1)
            volume = volumes[kind, year]
            volume_changes = np.diff(np.log(volume), axis=1)
            matched, best_match, match_cutoff = matched_controls(controls, target, changes, volume)
            target_median = np.median(changes[target], axis=0)
            universe_median = np.median(changes, axis=0)
            rankings = {}
            for scope, median in (("quartet", target_median), ("universe", universe_median)):
                # Resolve ties at half-cent precision, the resolution of these medians.
                rankings[scope] = np.argsort(-np.round(np.abs(median), 3), kind="stable")
                for rank, index in enumerate(rankings[scope][:5], start=1):
                    shocks.append({
                        "group": group, "type": kind, "year": year, "scope": scope, "rank": rank,
                        "date": dates[index], "quartet_median_change": target_median[index],
                        "universe_median_change": universe_median[index],
                    })

            for scope, count in VARIANTS:
                dropped = rankings[scope][:count] if count else []
                keep = np.ones(len(dates), dtype=bool)
                keep[dropped] = False
                retained = changes[:, keep]
                distances, _, cuts = parent.fit_partitions(retained)
                exact = [k for k, labels in cuts.items()
                         if set(np.flatnonzero(labels == labels[target[0]])) == set(target)]
                k3_sizes = sorted(np.unique(cuts[3], return_counts=True)[1], reverse=True)
                row = {
                    "group": group, "type": kind, "year": year, "shock_scope": scope,
                    "weeks_removed": count, "weeks_retained": keep.sum(),
                    "disjoint_quartets": len(controls), "matched_quartets": len(matched),
                    "best_match_rms_sd": best_match, "match_cutoff_rms_sd": match_cutoff,
                    "exact_cluster_cuts": "|".join(map(str, exact)),
                    "cluster_sizes_k3": "|".join(map(str, k3_sizes)),
                }
                metrics = (
                    ("price_rms", distances, True),
                    ("price_r", np.corrcoef(retained), False),
                    ("volume_r", np.corrcoef(volume_changes[:, keep]), False),
                )
                for name, matrix, lower_is_tighter in metrics:
                    summary = summarize(matrix, left, right, matched, lower_is_tighter)
                    row.update({f"{name}_{label}": value for label, value in summary.items()})
                variants.append(row)

    write_rows("variants.tsv", variants)
    write_rows("shocks.tsv", shocks)
    print(f"Wrote {len(variants)} comparisons and {len(shocks)} ranked shock weeks.")


if __name__ == "__main__":
    main()
