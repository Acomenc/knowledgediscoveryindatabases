# Smoothing regimes: when does averaging beat "last price", and can a simple rule tell in advance?

Avocado prices wobble week to week: about a quarter to a third of each weekly move is undone the following week. So you would expect that averaging the last few weeks forecasts the price 4 weeks ahead better than just repeating the last price. It does, but only in calm stretches (2015-16: about 4-8 % smaller errors); in 2016H2 and autumn 2017, when prices drifted up and down, it loses by 5-10 %, and we found no simple signal that warns us in advance. A clean, mostly negative result.

![hero](figures/fig1_hero__type-conventional.png)

*Top: median metro price (conventional); grey = validation (Aug-Nov 2017). Bottom: 4-week-ahead error of two forecasts divided by the error of "last price", 13-week rolling, pooled over 42 metros; below 1.0 beats the last price. The blue line sits under 1.0 in calm 2015-16 and over 1.0 in the rising 2016H2 and in autumn 2017. The trend-follower (orange) never gets close to 1.0.* Organic version: `figures/fig1_hero__type-organic.png`.

## Setup
- Weekly 2015-01-04..2018-03-25, 42 metros (`market_set=metros`; `all` = 53 regions without TotalUS). Split from `common.split_dates`: train < 2017-08-06 <= validation < 2017-12-03. **Only forecasts whose 4-week target is before 2017-12-03 are used; test weeks never enter.** Organic TotalUS (placeholder prices) is not used in either set.
- Forecasts made in week t for week t+4 (or the average error over 1..4 weeks ahead, `horizon=avg1-4`): last price; mean of last k (2, 3, 4, 8); EWMA (0.3, 0.5, 0.7); "last + 4-week trend" (`drift` = last + (price_t - price_t-4)/4 x h); and a damped `drift25` (a quarter of that trend).
- Score: sum of absolute errors divided by the same sum for "last price", pooled over markets and origins (relative MAE; 1.0 = same as naive). First origin is week 26 (needs history); so the first half-year is 2015H2.
- Rules (smoothing = mean of last 3). *Trend-strength rule*: use the mean of 3 when trend strength is below a threshold, otherwise last price (or drift). Strength = |change over w weeks| in units of the market's typical weekly move (`z`), or efficiency ratio (`er`: net change / total wiggle), or market-wide median % change (`nat`). Threshold is the one that would have minimised past error using only forecasts already resolved (expanding window, at least 26 past origins), or fixed once on train only. *Track-record rule* (added after the first rule failed): use the mean of 3 if it beat last price over the last L resolved forecasts (L = 8, 13, 26), else last price.

## Findings
1. **Weekly changes reverse in nearly every metro.** Median lag-1 autocorrelation of weekly changes in train is -0.28 for both types; negative in 42/42 conventional and 40/42 organic metros (fig 6, left).
2. **Averaging only barely beats the last price on average, and the gain flips sign by period (fig 2).** Conventional, mean of 3: 0.96 (2015H2), 0.94, 1.05 (2016H2), 0.97, 1.09 (2017H2 Jul-Nov). Organic: 0.92, 0.94, 0.97, 0.99, 1.11. Train overall 0.99 (conv) / 0.96 (organic); validation 1.095 / 1.104. Smoothing that reacts faster does better (EWMA 0.5 train 0.96, validation 1.06; EWMA 0.7 validation 1.02): the longer the average, the worse (mean of 8: 1.2 in validation).
3. **Trend-following is the wrong fix.** Continuing the last 4-week trend has error 1.3-2.2x the last price in every period (rolling) and every trend-strength bin (fig 1, fig 3); even a quarter-strength version is 1.02-1.13 in every half-year. It never wins, so the planned "smooth when calm, follow trend when trending" has nothing to switch to.
4. **Trend strength at forecast time does not identify the bad periods (fig 3).** Mean-of-3 relative MAE is 1.03 / 1.03 / 0.99 / 1.02 / 0.98 across quintiles of trend strength (conventional) and *best* in the strongest quintile (organic 0.88): a large recent move is often a spike that reverses. So the trend-strength rule fails: the threshold chosen on train is infinity (always smooth) in 65 % of variants and in the default one, so on validation it equals the mean of 3 (conv 1.09 vs 1.00 last price); with the expanding threshold 1.08 (conv) and 1.10 (organic). In rolling evaluation (2016-2017) it is 1.02 / 1.00 versus 0.99 / 0.97 for the best single method in hindsight. Across all 144 variants it never beats last price on validation (0 of 144), and beats mean-of-3 in 36 % (expanding) / 20 % (fixed threshold) of variants only marginally.
5. **A track-record rule protects but does not win.** "Use smoothing only if it won over the last 13 resolved forecasts" gets 1.01 (conv) / 1.00 (organic) on validation instead of 1.09 / 1.10, i.e. it stops the validation loss, and 1.01 / 0.98 rolling (conv worse than last price, organic 2 % better). Across the grid it is at or below 1.02 on validation in all 144 variants and below 1.0 in rolling in 108. The best single method chosen on train (EWMA 0.5) still loses on validation (1.06), so the validation period is a hard one for every smoother.
6. **Markets and types (fig 6, fig 7).** Conventional: mean of 3 beats last price in only 13 of 42 metros over 2015-Nov 2017 (median 1.016; best Albany 0.92, Syracuse 0.93, worst Indianapolis 1.07). Organic: 25 of 42 (median 0.98; range 0.87-1.10). The reversal exists everywhere but the profit from averaging is not uniform and organic benefits more in calm periods and loses more in validation (1.10 vs 1.09 for conventional).

## What broke under variation
- `horizon=avg1-4` (also scoring 1-3 weeks ahead) is worse for smoothing (validation 1.15-1.17) because lag costs more at short horizons; conclusions unchanged.
- `market_set=all` vs `metros`: nearly identical for single methods; the trend-strength rule varies more there (rolling 1.03-1.13).
- Trend window, measure (`z`, `er`, `nat`) and fallback (naive vs drift): `nat` is worst (rolling 1.047 vs 1.02), drift fallback is worse than naive (1.038 vs 1.021); none rescues the rule.
- Track-record lookback: 8 weeks is most protective in validation (1.00), 26 weeks slightly less; rolling gains are small in any setting.

## Caveats
- Relative MAE is pooled in dollars, so expensive or volatile markets weigh more; per-market numbers (fig 6, `per_market_rel_mae.csv`) are the unpooled view.
- Validation is only 14 weeks and one market-wide price spike and crash (Aug-Nov 2017); that period alone drives the "loses to naive" result. The 2016H2 evidence is the independent second episode.
- Rules are chosen and scored on overlapping data (the rolling evaluation reuses train), and the 144 variants are heavily correlated (they share the same forecasts), so counts like "108 of 144" are not independent tests.
- Early forecasts (before 2015H2) were excluded; earlier quick probes that included 2015H1 gave 0.91 for mean-of-3 in that half-year.
- No test data used; no model selection beyond what is described above.

## Files
`analyze.py`, `results.csv` (one row per variant), `halfyear.csv`, `mechanism.csv`, `per_market_rel_mae.csv`, `autocorr_by_market.csv`; figures `fig1`-`fig7` (fig 4/5 = switching rules vs best single vs last price on validation and rolling; fig 7 = robustness over the grid).

## Rerun
```
uv run python smoothing-regimes/analyze.py                                   # 144 variants, ~10 s
uv run python smoothing-regimes/analyze.py --set type=organic --set trend_measure=z --set strong=naive
```
(Figures always show the default variant: conventional/organic, metros, h4, 8-week window, `z`, naive fallback.)

## Related: Baselines and median filter on 2017 origins

Across 42 conventional markets at a 4-week horizon, repeating the last price scored 17.74¢ MAE, against 27.86¢ for the price 52 weeks earlier. A 3-week median and exponential smoothing won within their families in 2015–2016, then lost to the last price in 2017. The median cut one-week error after jumps that reversed and raised it after jumps that persisted. Details are in [baselines](baselines/README.md) and [filter](filter/README.md). This uses a different setup: groups and rankings are found on 2015–2016, and forecasts are scored on 45 weekly origins in 2017 before the 3 Dec 2017 test start. Its numbers are not directly comparable with this folder's own.
