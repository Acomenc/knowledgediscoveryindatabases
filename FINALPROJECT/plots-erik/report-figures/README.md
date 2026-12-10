# Report figures: data understanding, preprocessing, evaluation plan

`uv run python report-figures/make_figures.py` (from `plots-erik/`) writes all
figures to `figures/` and prints the numbers quoted in them.

| Figure | Report section | What it shows |
|---|---|---|
| [D1_coverage.png](figures/D1_coverage.png) | Data understanding | 54 regions × 2 types = 108 series × 169 weeks (4 Jan 2015 – 25 Mar 2018), grouped by level (national, 8 macro regions, 3 state areas, 42 metros). Complete except 3 missing weeks (organic WestTexNewMexico) and 6 placeholder prices (organic TotalUS). Split boundaries are marked. |
| [D2_distributions.png](figures/D2_distributions.png) | Data understanding | Price by type (median 1.13 conventional, 1.63 organic USD). Weekly volume spans five orders of magnitude across levels and types. |
| [D3_national_over_time.png](figures/D3_national_over_time.png) | Data understanding | TotalUS price and volume for both types, with the validation and test periods shaded. |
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
