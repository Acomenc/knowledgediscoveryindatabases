# Does the TotalUS organic plateau appear in local markets?

The six $1.00 TotalUS organic observations from July 5 to August 9, 2015 have no counterpart in the 42-market panel. Over those Sundays, the local median ranged from **$1.66 to $1.86** and the local volume-weighted proxy from **$1.61 to $1.77**. Across all 252 local market-weeks, zero organic prices equaled $1.00. The median paired organic premium ranged from **+$0.55 to +$0.69** locally, while the TotalUS premium ranged from **−$0.09 to −$0.04**. [Parent seasonality result](../../forecast-limits/seasonality-recurrence/README.md) · [Weekly evidence](weekly.tsv)

The weighted proxy was within $0.04 of TotalUS on the Sundays immediately before and after the plateau and within $0.04 on all six corresponding 2016 Sundays. During the 2015 plateau it was $0.61–$0.77 higher.

## Seasonal recurrence depends on the reference

The table gives median 2015–2016 Pearson correlations across the 42 markets. Each year's weekly series is detrended separately and averaged in nonoverlapping four-week blocks. The omission check drops blocks starting at Sundays 25 and 29 from **both** years before refitting the trends.

| Weekly series | All 13 blocks | 11 retained blocks | 2015 peaks in week 29 block, all blocks |
|---|---:|---:|---:|
| Local organic price | 0.29 | 0.32 | 11 of 42 |
| Organic minus TotalUS organic | −0.03 | 0.24 | 42 of 42 |
| Organic minus other markets' median | 0.19 | 0.17 | 2 of 42 |
| Organic minus other markets' weighted proxy | 0.22 | 0.26 | 2 of 42 |
| Local paired premium | 0.08 | 0.09 | 2 of 42 |
| Paired premium minus TotalUS premium | 0.01 | 0.19 | 42 of 42 |
| Paired premium minus other markets' median premium | 0.12 | 0.19 | 1 of 42 |

Subtracting TotalUS gives every market a July 19 peak, even after pairing types. Across the two local organic references, the most common peak was the week 17 block, with 9 and 14 markets respectively. At most 4 of 42 markets met both parent recurrence cutoffs (correlation ≥ 0.50 and peak within four weeks) in any full-window variant. For a local comparison, use the median as the equal-market baseline and the weighted proxy as a sensitivity check. [Measured variants](variants.tsv)

## Coverage and reproduction

The panel uses the parent study's 42 complete local labels, excluding the dataset's regional aggregates. For each date and type, the proxy weights each local average price by that market's reported volume. The summed local organic volume was **58–67%** of reported TotalUS volume over the 104 Sundays (**58–62%** during the plateau, rounded to whole percentages), and the conventional ratio was **58–64%** across both years. These ratios describe reported volumes. The file supplies no sampling frame or reconciliation of local and TotalUS observations, so geographic overlap, representativeness and national aggregation are unverified. The local comparison establishes a divergence in the observed panel. Its cause is unresolved.

The weekly premium pairs organic and conventional prices within each market and date before taking the cross-market median. Recurrence uses 41 peers per market for each local reference to avoid direct self-inclusion. The recurrence measures are descriptive, with two aligned years and shared movements across markets.

Run `uv run python report-figures/organic-reference/analyze.py` from `plots-erik/` with Python 3.10 or later. It reads price and volume fields only for 2015–2016, reuses the parent recurrence calculation, and writes [weekly.tsv](weekly.tsv) and [variants.tsv](variants.tsv) here.
