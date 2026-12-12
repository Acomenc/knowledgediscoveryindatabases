# Forecast limits: what can and cannot be predicted 4 weeks ahead

**In plain words.** For conventional avocados, about half of the error of a "no change" forecast comes from the whole market moving together (the national swing), and nothing we tried predicts that swing 4 weeks ahead. The other half is a city drifting away from the national price, and that part is partly predictable because gaps between cities close by about half within 4 weeks. The team's models do not beat "no change" because the predictable part is small next to the national swing, so the full-price gain is only about 2 % (rolling) and vanishes on the short validation window. Organic is different: only 13-20 % of its error is national, but the local rule does not hold up out of sample (see caveats).

![hero](figures/fig1_hero_error_budget.png)

**Definitions.** Price of city i = national price + local gap (city minus national). The default national price is the *mean* of the 42 metro prices, so the local gaps sum to zero each week and the squared error splits exactly into a national part and a local part (no overlap; the earlier 0.51 + 0.59 > 1 came from the overlapping, median-based split). Two-part forecast: national move = 0 (naive); local move = b x (current gap minus the city's normal gap), where b = -0.57 (conventional) / -0.58 (organic) is fitted on train targets only. Split: train targets < 2017-08-06 <= validation targets < 2017-12-03; every origin's 4-week target ends before test, no test week is used.

## Findings
1. **Error budget (fig1, `error_budget.csv`).** Conventional: the national swing is 40 % of the naive forecast's squared error on train, 58 % on validation, 45 % overall (45-56 % across mean / median / volume-weighted national and metros / all markets, fig6). The two-part rule removes 28 % of the local part (train, fitted there) and 22 % out of sample, i.e. 17 % of total squared error on train and 9 % on validation. The national part is untouched by construction. The national share grows with the horizon: 21-40 % at 1 week, 45-56 % at 4, 53-67 % at 8 (fig6), and the national share rises in the spike-and-crash validation period (fig2).
2. **Organic is mostly local, and the rule is not stable (fig1, fig2).** National share only 11 % train, 27 % validation, 13 % overall (13-20 % across variants). The rule cuts squared error by 26 % on train but *adds* 18 % on validation (organic validation slope was already weak in `peer-gap`). So "half the error is national" is a conventional-only statement.
3. **Prices wander locally but are pulled back; the national price much less so (fig3, `variance_ratio.csv`).** Variance of the k-week change relative to k x the 1-week variance (random walk = 1): metros median 0.74 (k=2), 0.54 (4), 0.41 (8), 0.31 (13), 0.20 (26) for conventional; organic 0.73 / 0.49 / 0.33 / 0.27 / 0.18. Over a quarter a metro moves about sqrt(0.31) = 56 % as far as a random walk. Two corrections: (a) a *true* random walk of this sample length also shows ratios below 1 (0.88 at k=13, 0.74 at k=26 in a simulation, dotted line), so the bias-adjusted quarterly value is about sqrt(0.31/0.88) = 59 %; (b) the national *mean* is much closer to a random walk (conventional 0.94 at k=4, 0.63 at k=13; organic 0.65 / 0.55) than the national *median* (0.59 / 0.37), because the median inherits part of the local noise. The pull-back is largely a local effect, which matches finding 1: the part that reverts is the part we can forecast.
4. **Seasonality does not repeat (fig4, `seasonality_corr.csv`).** Same-week correlation of national 4-week moves between years is 0.08 (2015 vs 2016) and 0.09 (2016 vs 2017) for conventional, -0.09 and -0.17 organic. 2016 and 2017 both rise through the summer and fall in November, but 2015 is flat, and the size and timing differ every year. Seasonal national forecasts lose to naive (fig7): "last year's move" 1.01 (train, 2016+) and 1.18 (validation) of naive MAE conventional, 1.39 / 1.37 organic; averaging the last 3 weeks 1.03 / 1.16 conventional; "half of last year's move" 0.97 / 0.98 conventional but its CI (0.72-1.14 on validation) includes 1, and it is 1.14 organic. Nothing beats naive for the national series at 4 weeks.
5. **Pull toward a long-run mean is not exploitable** (from `probes/round2_probe.py`, not rerun here): the 13/26/52-week rolling mean pull gives 0.98-1.13 of naive MAE on train and 0.99-1.09 on validation, since the anchor itself moves.
6. **Evaluation of the two-part forecast (fig5, `results.csv`).** Full-price MAE relative to naive, 4 weeks, 42 metros, block-bootstrap 95 % CI: conventional rolling 0.98 (0.96-1.00), validation 1.02 (0.97-1.10); organic rolling 0.95 (0.91-1.01), validation 1.16 (0.98-1.35). Mean-of-3: conventional 1.02 (0.96-1.08) rolling, 1.09 (1.00-1.19) validation; organic 1.00 / 1.12. So the two-part rule is at best a 2-5 % rolling gain with an interval touching 1, and no gain on validation. Over the whole grid (fig6) the rolling ratio is 0.98-1.00 conventional and 0.95-0.97 organic at 4 weeks, worse than naive at 1 week (up to 1.06) and better at 8 weeks (0.92-0.98).

## Parts dropped or weak
- Seasonality as a forecaster: dropped as a method (finding 4), kept as a negative result.
- Pull toward a rolling mean: not rerun, cited from the probe.
- The 'about half is national' headline is conventional-only; the squared-error gain (finding 1) is larger than the MAE gain (finding 6) because squared error weights the big local moves the rule handles best.

## Caveats
- Validation is 17 origin weeks of one spike-and-crash episode (summer 2017 spike, autumn crash); its national share (58 %) is probably above normal. The rolling evaluation (origins from week 52, 96 weeks, expanding fit using only targets known at the origin) is better evidence but mixes train and validation.
- Overlapping 4-week targets: bootstrap CIs resample 4-week blocks of origin weeks; they remain approximate.
- Local normal gap is the train mean (validation) or an expanding mean (rolling); a city's normal gap can drift.
- Median and volume-weighted national are not exactly orthogonal to the local part; their cross term is in `results.csv` (`*_cross_share`, zero for the mean, up to 26 % of the naive squared error in absolute value for median / volume-weighted variants, so their national and local shares do not add to 100 %). `market_set=all` mixes macro regions, state areas and metros (volume weights double-count); its numbers differ little from metros.
- Variance ratios use overlapping windows on ~130 weeks (up to the last origin whose target ends before test) and are biased low for large k; see the dotted control in fig3.
- Placeholder TotalUS organic is not used; national is derived from the metros.

## Rerun
```
uv run python forecast-limits/analyze.py          # ~5 s, 48 grid variants
uv run python forecast-limits/analyze.py --set type=conventional --set horizon=4   # subset (fig5/fig6 only on full grid)
```
Outputs: `results.csv` (one row per variant: shares, ratios, CIs), `error_budget.csv`, `error_budget_half_year.csv`, `variance_ratio.csv`, `seasonality_corr.csv`, `national_forecasts.csv`, `figures/` (7 PNGs).

## Related: Seasonal recurrence in 2015–2016

Annual recurrence was weak. After detrending and four-week averaging, 1 of 42 conventional and 4 of 42 organic markets had both a year-to-year correlation of at least 0.50 and a peak within four weeks of the prior year's peak. Details are in [seasonality-recurrence](seasonality-recurrence/README.md). This uses a different setup: groups and rankings are found on 2015–2016, and forecasts are scored on 45 weekly origins in 2017 before the 3 Dec 2017 test start. Its numbers are not directly comparable with this folder's own.
