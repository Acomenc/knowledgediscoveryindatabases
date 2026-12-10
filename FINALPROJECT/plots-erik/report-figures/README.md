# Report figures: data understanding, preprocessing, evaluation plan

`uv run python report-figures/make_figures.py` (from `plots-erik/`) writes all
figures to `figures/` and prints the numbers quoted in them.

| Figure | Report section | What it shows |
|---|---|---|
| [D0_region_bubble_map.png](figures/D0_region_bubble_map.png) | Data understanding | Map of the 42 metros (state outlines: US Census 2018, `data/cb_2018_us_state_20m.zip`; city coordinates entered by hand). Bubble area = mean weekly sales, colour = sales-weighted average price. Los Angeles sells 3.0 M avocados/week; cheapest Phoenix–Tucson 0.71 USD, Houston 0.81, Dallas 0.84; dearest the North-East (1.37–1.40). |
| [D1_coverage.png](figures/D1_coverage.png) | Data understanding | 54 regions × 2 types = 108 series × 169 weeks (4 Jan 2015 – 25 Mar 2018), grouped by level (national, 8 macro regions, 3 state areas, 42 metros). Complete except 3 missing weeks (organic WestTexNewMexico) and 6 placeholder prices (organic TotalUS). Split boundaries are marked. |
| [D2_distributions.png](figures/D2_distributions.png) | Data understanding | Price by type (median 1.13 conventional, 1.63 organic USD). Weekly volume spans five orders of magnitude across levels and types. |
| [D3_national_over_time.png](figures/D3_national_over_time.png) | Data understanding | TotalUS price and volume for both types, with the validation and test periods shaded. |
| [D5_stack_plu_bags.png](figures/D5_stack_plu_bags.png) | Data understanding | National weekly sales stacked by PLU and bag type (they add up to Total Volume within 0.4 %), plus shares. The bagged share rises from 17 % to 33 % (conventional) and from 28 % to 65 % (organic), first vs last 52 weeks. |
| [D6_organic_share.png](figures/D6_organic_share.png) | Data understanding | Organic share of national weekly sales (line). It grows from 2.0 % to 3.5 % of volume (first vs last 52 weeks). |
| [D7_weighted_price_by_week.png](figures/D7_weighted_price_by_week.png) | Data understanding | Weekly price across the 42 metros, both types pooled (84 series), weighted by that week's sales; the 5, 10, 25, 50, 75, 90, 95 % quantiles connected over time as graded bands. Weighted median 0.73–1.69 USD; typical middle half 33 ¢, middle 90 % 75 ¢ wide. (The unweighted median, not plotted, is about 27 ¢ higher.) |
| [D8_weighted_change_by_week.png](figures/D8_weighted_change_by_week.png) | Data understanding | How uniformly prices change across regions: the same quantiles for the weekly price change, one box per week, weighted by sales averaged over last and this week. In 29 % of weeks the whole middle half of sales moves in one direction; middle half 11 ¢, middle 90 % 36 ¢ wide; weighting moves the median by 1.6 ¢. |
| [D9_price_vs_volume_change.png](figures/D9_price_vs_volume_change.png) | Data understanding | Weekly log price change (black; average over the 84 metro series with fixed weights = train-period mean sales, so the weights contain no current-week sales) and log change of total sales volume (orange), one axis. r = −0.87 (95 % CI −0.90 to −0.83, 8-week block bootstrap); 1 % lower price goes with 1.7 % more sales (CI 1.5–1.9). Per series the slope is negative in 84/84 (median −1.45). Same-week association, not a demand elasticity. |
| [D10_type_prices.png](figures/D10_type_prices.png) | Data understanding | Sales-weighted average price of conventional and organic across the 42 metros (weight = that week's sales of the type), plus the organic premium in %. Premium 53 % (2015) → 37 % (2017); lowest 2 % (26 Mar 2017), highest 90 % (7 Feb 2016). |
| [D11_similarity_matrix.png](figures/D11_similarity_matrix.png) | Data understanding | Shape distance between the 42 metro price series: DTW on z-normalised prices (types combined with fixed train-mean weights, weeks before the test period, warping window ±4 weeks), ordered by average-linkage clustering. Distances 1.7–13.4 (mean 7.2); closest Miami–Orlando 1.70, Florida four 2.3; most unusual Pittsburgh (11.3 mean) and upstate NY. Matrix in `figures/D11_dtw_distance.csv`. |
| [P1_hierarchy_check.png](figures/P1_hierarchy_check.png) | Preprocessing: selection | The 8 macro regions sum to TotalUS exactly (ratio 1.0000 in all 338 type-weeks), so mixing levels counts sales twice. The 42 metros cover about 60 % of national volume. |
| [P2_cleaning.png](figures/P2_cleaning.png) | Preprocessing: cleaning | a) Placeholder: organic TotalUS is exactly 1.00 from 5 Jul to 9 Aug 2015, while the median city is at 1.78. b) The 3 missing weeks. c) Hampel filter (12 weeks, 3·MAD, the team's settings applied to price) flags 4.5 % of metro price-weeks; they are kept as real moves. |
| [P3_levels_vs_changes.png](figures/P3_levels_vs_changes.png) | Preprocessing: transformation | Price levels are not stationary (the ADF test rejects a unit root in 14/42 metros, train weeks). Weekly changes are (42/42), and they reverse the following week (lag-1 autocorrelation −0.28, negative in 42/42). This justifies predicting changes relative to the last price. |
| [P6_split_and_windows.png](figures/P6_split_and_windows.png) | Preprocessing: split and windows | Chronological 80/10/10 split. Window counts match the team notebook's setup (all regions except TotalUS, both types; lookback 24, horizon 4): 11,413 train, 1,470 validation, 1,482 test. One example window for Chicago. |
| [E1_evaluation_scheme.png](figures/E1_evaluation_scheme.png) | Evaluation plan | 4 expanding-window CV folds inside the train period, then validation, then one final test. |

Notes:
- Stationarity statistics (P3) use train weeks only. The other figures describe
  the whole dataset and make no modelling choice.
- The Hampel filter is reimplemented with pandas (centred rolling median and
  MAD) rather than with sktime, which avoids adding sktime as a dependency.

## Related: Organic national reference

The national organic series (TotalUS) was recorded at exactly $1.00 for six Sundays from 5 July to 9 August 2015. Over those weeks the local median ranged from $1.66 to $1.86. No local organic price equaled $1.00 in 252 market-weeks. Details are in [organic-reference](organic-reference/README.md). This uses a different setup: groups and rankings are found on 2015–2016, and forecasts are scored on 45 weekly origins in 2017 before the 3 Dec 2017 test start. Its numbers are not directly comparable with this folder's own.
