"""Fit same-type TotalUS exposures on 2015 and evaluate them on 2016."""

from itertools import combinations
from math import isclose, sqrt
from pathlib import Path
from runpy import run_path
from statistics import correlation, mean, median


HERE = Path(__file__).resolve().parent
NEIGHBORS = run_path(str(HERE / "neighbors_lib.py"))
YEARS = ("2015", "2016")
VARIANTS = ("raw", "annual_center", "train_mean", "common_slope", "market_slope")


def cross_product(left, right):
    return sum(a * b for a, b in zip(left, right))


def center(values):
    average = mean(values)
    return [value - average for value in values]


def make_panel(prices, avocado_type, markets, year, representation):
    start, length = NEIGHBORS["PERIODS"][year]
    dates = [start + index * NEIGHBORS["WEEK"] for index in range(length)]
    panel = {}
    for market in (*markets, "TotalUS"):
        cents = [prices[avocado_type, market][week] for week in dates]
        if representation == "weekly_change":
            cents = [current - previous for previous, current in zip(cents, cents[1:])]
        panel[market] = [value / 100 for value in cents]
    return panel


def fit_slopes(panel, markets):
    national = center(panel["TotalUS"])
    denominator = cross_product(national, national)
    return {
        market: cross_product(national, center(panel[market])) / denominator
        for market in markets
    }


def make_residuals(panel, train, slopes, common_slope, markets):
    results = {variant: {} for variant in VARIANTS}
    national_movement = [value - mean(train["TotalUS"]) for value in panel["TotalUS"]]
    for market in markets:
        raw = panel[market]
        train_mean = mean(train[market])
        results["raw"][market] = raw
        results["annual_center"][market] = center(raw)
        results["train_mean"][market] = [value - train_mean for value in raw]
        for variant, slope in (("common_slope", common_slope), ("market_slope", slopes[market])):
            results[variant][market] = [
                value - train_mean - slope * movement
                for value, movement in zip(raw, national_movement)
            ]
    return results


def fit_rows(residuals, markets, details):
    total_sse, centered_sse = {}, {}
    for variant, panel in residuals.items():
        total_sse[variant] = [cross_product(panel[market], panel[market]) for market in markets]
        centered_sse[variant] = [
            cross_product(center(panel[market]), center(panel[market])) for market in markets
        ]
    annual_sst = total_sse["annual_center"]
    count = len(residuals["raw"][markets[0]])
    for variant in VARIANTS[1:]:
        residual_sse = total_sse[variant]
        yield {
            **details,
            "variant": variant,
            "weeks": count,
            "rmse_dollars": f"{sqrt(sum(residual_sse) / (count * len(markets))):.6f}",
            "skill_vs_train_mean": f"{1 - sum(residual_sse) / sum(total_sse['train_mean']):.6f}",
            "within_year_variation_removed": f"{1 - sum(centered_sse[variant]) / sum(annual_sst):.6f}",
            "markets_beating_train_mean": sum(
                a < b - 1e-12 for a, b in zip(residual_sse, total_sse["train_mean"])
            ),
            "markets_beating_common_slope": sum(
                a < b - 1e-12 for a, b in zip(residual_sse, total_sse["common_slope"])
            ),
        }


def rank_variants(residuals):
    rankings = {}
    for variant, panel in residuals.items():
        # Round distances below data precision to resolve floating-point ties consistently.
        rankings[variant] = {
            market: sorted((round(distance, 12), peer, weeks) for distance, peer, weeks in peers)
            for market, peers in NEIGHBORS["rank_neighbors"](
                {market: dict(enumerate(values)) for market, values in panel.items()}
            ).items()
        }
    for market, peers in rankings["train_mean"].items():
        common = rankings["common_slope"][market]
        assert [peer for _, peer, _ in common] == [peer for _, peer, _ in peers]
        assert all(isclose(a[0], b[0], abs_tol=1e-12) for a, b in zip(peers, common))
    return rankings


def main():
    prices = NEIGHBORS["load_prices"]()
    markets = sorted({market for _, market in prices} - NEIGHBORS["AGGREGATES"])
    assert len(markets) == 42
    coefficients, fits, neighbors, stability = [], [], [], []
    for avocado_type in NEIGHBORS["TYPES"]:
        for representation in ("level", "weekly_change"):
            details = {"type": avocado_type, "representation": representation}
            panels = {
                year: make_panel(prices, avocado_type, markets, year, representation)
                for year in YEARS
            }
            train = panels["2015"]
            slopes = fit_slopes(train, markets)
            diagnostic = fit_slopes(panels["2016"], markets)
            # With a shared predictor and balanced city panels, pooled fixed-effects
            # OLS is the mean of the per-city OLS slopes.
            common_slope = mean(slopes.values())
            national_mean = mean(train["TotalUS"])
            for market in markets:
                market_mean = mean(train[market])
                coefficients.append({
                    **details, "market": market,
                    "market_intercept_2015_dollars": f"{market_mean - slopes[market] * national_mean:.9f}",
                    "market_slope_2015": f"{slopes[market]:.9f}",
                    "market_slope_2016_diagnostic": f"{diagnostic[market]:.9f}",
                    "common_intercept_2015_dollars": f"{market_mean - common_slope * national_mean:.9f}",
                    "common_slope_2015": f"{common_slope:.9f}",
                })
            print(
                f"{avocado_type} {representation}: 2015/2016 slope Pearson "
                f"{correlation(slopes.values(), diagnostic.values()):.3f}, median absolute shift "
                f"{median(abs(slopes[m] - diagnostic[m]) for m in markets):.3f}, "
                f"sign flips {sum(slopes[m] * diagnostic[m] < 0 for m in markets)}"
            )
            yearly_ranks = {}
            for year, panel in panels.items():
                year_details = {**details, "year": year}
                residuals = make_residuals(panel, train, slopes, common_slope, markets)
                fits.extend(fit_rows(residuals, markets, year_details))
                ranks = rank_variants(residuals)
                yearly_ranks[year] = ranks
                for variant, by_market in ranks.items():
                    for market, peers in by_market.items():
                        distance, peer, _ = peers[0]
                        neighbors.append({
                            **year_details, "variant": variant, "market": market,
                            "nearest": peer, "rms_distance_dollars": f"{distance:.9f}",
                        })
                for first, second in combinations(VARIANTS, 2):
                    stability.append({
                        **details, "first_year": year, "second_year": year,
                        "first_variant": first, "second_variant": second,
                        **NEIGHBORS["compare_rankings"](ranks[first], ranks[second]),
                    })
            for variant in VARIANTS:
                stability.append({
                    **details, "first_year": "2015", "second_year": "2016",
                    "first_variant": variant, "second_variant": variant,
                    **NEIGHBORS["compare_rankings"](
                        yearly_ranks["2015"][variant], yearly_ranks["2016"][variant]
                    ),
                })

    for name, rows in (
        ("coefficients", coefficients), ("variant-results", fits),
        ("nearest-neighbors", neighbors), ("rank-stability", stability),
    ):
        NEIGHBORS["write_table"](HERE / f"{name}.tsv", rows)


if __name__ == "__main__":
    main()
