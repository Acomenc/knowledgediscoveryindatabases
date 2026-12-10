# Do market-specific TotalUS slopes transfer across years?

For conventional price levels, TotalUS explained substantial 2016 movement, and a single 2015 slope transferred better than 42 market-specific slopes. Organic exposure added little. Fitting weekly changes produced a small conventional gain from market-specific slopes, with nearly unchanged neighbor rankings.

## 2016 fit

Each cell gives pooled RMSE in dollars, followed by the share of within-year variation removed. The latter is one minus pooled residual sum of squares around each market's 2016 residual mean divided by pooled price sum of squares around each market's 2016 price mean. A negative share would indicate more within-year fluctuation after adjustment. Annual centering removes only offsets, so its share is zero by construction.

| Same-type weekly series | Annual centering | Fixed 2015 mean | Fixed common slope | Fixed market slopes |
|---|---:|---:|---:|---:|
| Conventional levels | $0.1904 · 0% | $0.2139 · 0% | $0.1470 · 65.6% | $0.1598 · 55.6% |
| Organic levels | $0.2664 · 0% | $0.3322 · 0% | $0.3295 · 2.2% | $0.3295 · 2.0% |
| Conventional changes | $0.1274 · 0% | $0.1275 · 0% | $0.1164 · 16.7% | $0.1154 · 18.1% |
| Organic changes | $0.2384 · 0% | $0.2385 · 0% | $0.2362 · 1.9% | $0.2363 · 1.9% |

The more flexible conventional level fit removed 25.2% of within-year variation in 2015 versus 19.3% for the common slope. That advantage reversed in 2016, when market slopes beat the common slope in just 16 of 42 markets by squared error. The conventional weekly-change advantage in 2016 was about one tenth of a cent in pooled RMSE and was shared by 22 markets. Organic annual centering reduced 2016 level RMSE much more than either exposure model, indicating that shifts in market means matter for this comparison.

Refitting for diagnostics gives 2015-to-2016 slope correlations of 0.396 for conventional levels and 0.657 for conventional changes. For organic the corresponding correlations were 0.095 and 0.039, with 16 and 14 sign reversals. These two years supply descriptive evidence about transfer. They do not establish that any individual slope or its change differs statistically from zero.

## Neighbors

Subtracting a common slope times the same national price movement leaves every pairwise distance identical to the fixed-2015-mean control. Market-specific slopes can change distances because the adjustment to each pair is proportional to the difference between its two slopes.

| 2016 ranks for market slopes versus | Conventional levels | Organic levels | Conventional changes | Organic changes |
|---|---:|---:|---:|---:|
| Annual centering | 23 · 0.595 | 32 · 0.834 | 36 · 0.982 | 42 · 0.997 |
| Common slope | 25 · 0.847 | 37 · 0.996 | 35 · 0.981 | 42 · 0.997 |

Each cell reports how many of 42 markets retained their closest neighbor and the median Spearman correlation of their full 41-peer rankings. Annual centering uses the 2016 mean, so the first row combines slope effects with a change in how market offsets are removed. The common-slope row isolates the effect of slope differences. For levels, market-slope ranks were less stable from 2015 to 2016 than the raw ranks. Median rank correlation fell from 0.707 to 0.418 for conventional and from 0.621 to 0.406 for organic, with 16 and 18 closest neighbors retained after adjustment versus 17 and 19 on raw levels.

## Method and reproduction

Run `uv run python alignment/national-exposure/analyze.py` with Python 3.10+ and the local [avocado.csv](../../../avocado.csv). The script reuses the neighbors analysis (dropped sensitivity check) calendar, 42 local and metro markets, and rank comparison. It audits dates and labels beyond 2016 and uses only 2015–2016 prices. It fits each type separately. Levels use 52 weeks per year. Changes use 51 consecutive differences within each year, excluding the cross-year difference, to test whether short-run movement transfers when persistent price levels are removed.

Regress each market's price on same-type TotalUS with an intercept in 2015 and apply both coefficients unchanged to 2016. The common-slope control pools 2015 observations with a separate intercept per market. The fixed-mean control sets slopes to zero, and the annual-centering control subtracts each market's observed mean for the year being compared. For rankings, compare aligned series using RMS dollar distance with ties resolved alphabetically at 12 decimal places. For fit, `skill_vs_train_mean` is one minus the ratio of pooled squared error to that of the fixed-mean control, including any residual mean offsets.

TotalUS includes the cities being compared, so local observations can contribute mechanically to their own reference. The fits measure contemporaneous association with that aggregate. A causal exposure estimate would need an independent source of variation, and a forecast would need a TotalUS value available at prediction time.

[Fit by variant](variant-results.tsv) · [Coefficients and diagnostic refits](coefficients.tsv) · [Nearest neighbors](nearest-neighbors.tsv) · [Rank comparisons](rank-stability.tsv)
