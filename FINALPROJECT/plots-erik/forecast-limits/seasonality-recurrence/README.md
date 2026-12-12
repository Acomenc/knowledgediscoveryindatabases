# Do avocado price patterns recur each year?

**Annual recurrence was weak across local markets in 2015–2016.** After removing a linear trend from each year and averaging in four-week blocks, only **1 of 42 conventional markets** and **4 of 42 organic markets** had both an aligned correlation of at least 0.50 and a peak within four weeks of the prior year's peak. These descriptive cutoffs flag examples for inspection. The data provide one year-to-year comparison, with markets exposed to shared movements.

## What repeated

Each cell gives the median Pearson correlation across 42 local markets, followed by the number whose peaks were within four weeks of each other.

| Comparison | Conventional | Organic | Organic price premium |
|---|---:|---:|---:|
| Weekly prices | −0.09 / 1 | 0.12 / 11 | 0.06 / 9 |
| Four-week means | −0.25 / 1 | 0.24 / 11 | 0.08 / 12 |
| Detrended weekly prices | 0.07 / 7 | 0.11 / 9 | 0.06 / 9 |
| Detrended four-week means | 0.15 / 7 | 0.29 / 11 | 0.08 / 14 |
| Detrended four-week means of local price minus same-type TotalUS | 0.17 / 16 | −0.03 / 12 | |

- **Conventional amplitude grew.** In detrended four-week means, the peak-to-trough range grew in 41 of 42 markets. The median range rose from $0.17 to $0.40 per avocado. Phoenix–Tucson was the only conventional market to meet both repeatability cutoffs, with a correlation of 0.80 and the peak moving from block start week 37 to 41. Its range still grew from $0.27 to $0.46. Harrisburg–Scranton had a correlation of −0.65 and a 20-week peak shift.
- **The national reference changed the organic result.** TotalUS organic was recorded at exactly $1.00 for six Sundays from July 5 to August 9, 2015. Subtracting TotalUS put all 42 local organic peaks in the block starting July 19, 2015. Omitting both affected four-week blocks from both years and refitting the trends raised the median correlation after subtraction from −0.03 to 0.24. The corresponding local-price median went from 0.29 to 0.32. Replacing TotalUS with a median or volume-weighted reference from the other markets left only two peaks in that July block. [Organic reference comparison](../../report-figures/organic-reference/README.md)
- **The organic premium narrowed in most markets.** The median of the 42 market annual means fell from $0.57 to $0.43 per avocado, and 33 markets declined. San Francisco had the largest increase, from $0.64 to $0.95. The median correlation of detrended four-week premiums was 0.08, even as the median peak-to-trough range grew from $0.41 to $0.52. The premium is the matched organic price minus the conventional price in the same market and week.

## What the decomposition can show

Both additive variants express weekly price as trend + 52-week seasonal profile + remainder. We compared a jointly fitted linear trend and week-of-year effects with a classical centered 52-week moving average. Albany was selected for its near-median conventional correlation on detrended four-week means. For Albany conventional, the fitted seasonal range rose from $0.47 with the linear trend to $0.70 with the moving average, while remainder RMSE over their shared 52 interior dates fell from $0.103 to $0.009. The centered average leaves 26 dates uncovered at each end. It has only **one** detrended observation per seasonal week and absorbs its variation into the seasonal estimate. The linear fit has two observations per week. Both fits impose a recurring pattern by construction. The separately constructed year profiles show how similar the two observed years were.

For the final notebook, keep the overlay and describe annual timing as a hypothesis for individual markets. If testing it for forecasting, compare the price 52 weeks before the target with the last price available at the four-week forecast origin. These measurements provide no forecast score.

## Scope and reproduction

Run `uv run python forecast-limits/seasonality-recurrence/analyze.py` from `plots-erik/` with Python 3.10 or later. It reads [avocado.csv](../../../avocado.csv) and writes [recurrence.tsv](recurrence.tsv) and [decomposition.tsv](decomposition.tsv). The recurrence rows give the correlation, peak week, circular peak distance, and price range for each variant. Full-year means refer to the untransformed input series for that row, including national subtraction where applicable.

- Use the 52 Sundays in each calendar year, January 4 to December 27, 2015 and January 3 to December 25, 2016. The weeks align exactly 52 weeks apart. Four-week means are non-overlapping blocks starting with each year's first Sunday. For the flat-price check, omit both blocks starting at Sundays 25 and 29. Measure the shorter peak distance around the annual cycle and choose the first peak in a tie.
- Include all 42 complete local market labels, with the 11 regional labels listed in the script excluded and TotalUS as a reference. The full date audit covered 169 Sundays and found three gaps, all in WestTexNewMexico organic. One fell in discovery on December 6, 2015. The remaining two were June 18 and 25, 2017. Prices outside 2015–2016 were reserved from exploration.
- The year alignment and gap audit follow *Preparing time series data*. The four-week representation is piecewise aggregate approximation, and the sum of trend, seasonal component and remainder follows the additive model in *DM on TS*. Lecture anchors
