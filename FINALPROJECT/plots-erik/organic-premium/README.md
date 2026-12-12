# Organic premium: why organic avocados got relatively cheaper

**In plain words.** Organic avocados cost more than conventional ones. We call that extra the *premium* (organic price / conventional price - 1, same city, same week). The premium shrank from about 54 % in 2015 to 33 % in 2017, mostly because conventional avocados got more expensive while organic prices rose by less. A simple rule built on the premium does not help to forecast prices 4 weeks ahead, so this direction is a good story but not a good forecasting feature.

![hero](figures/fig1_hero_prices_and_premium.png)

Setup: 42 metro markets, weekly, 2015-01-04 to 2017-11-26 (train + validation only; test weeks never touched). Default variant: ratio premium, 8-week change window, no smoothing. 24 variants in `results.csv`.

## Findings
1. **The shrink is mainly conventional getting dearer, but in two steps** (Jan-Nov of each year, median market, `decomposition_by_year.csv`, fig3). 2015->2016: organic fell 7 log points, conventional +2, premium -8. 2016->2017: organic +13, conventional +15, premium -6. Over 2015->2017: organic +4, conventional +19, premium -15 points. The premium fell in 35 of 42 markets (fig4); median 2015 54 %, 2016 42 %, 2017 33 %.
2. **Organic is only partly "sticky".** Week-to-week it is just as noisy as conventional (std of weekly change 11.7 % vs 11.0 %; fig5), so "flat" is wrong at weekly scale. At weekly lag 0 the correlation of changes is 0.09 (0.15 USD organic per 1 USD conventional), lags 1-4 are about 0 (0.04, -0.02, 0.00, 0.01): no delayed following. Over longer windows pass-through is larger: 8-week changes correlate 0.35 (0.56 USD per USD), 13-week 0.40 (0.67). The national median organic price varies less in relative terms (coefficient of variation 0.10 vs 0.16). Result: corr(8-week conventional change, 8-week premium change) = -0.48 (fig2; slope about -0.8 premium points per USD).
3. **Organic cheaper than conventional** in 6.6 % of market-weeks: 1.7 % (2015), 6.6 % (2016), 11.8 % (2017), peaking at 15 % of markets in 2016Q4, 2017Q1 and 2017Q4 (fig6, up to 43 % of markets in one week). Most affected: Detroit 22 % of weeks, Roanoke 18 %, Denver 17 %, StLouis 16 %. In those weeks conventional is only moderately high (within-market price rank 68 vs 49 otherwise, +11 % vs own 52-week median) while organic is clearly low (rank 15 vs 53, -31 % vs own median). So it is mostly an **organic dip when conventional is already elevated**, not conventional alone.
4. **Markets.** Mean premium ranges from 21 % (Pittsburgh) to 144 % (PhoenixTucson). A higher premium goes with a *lower* organic volume share (Spearman -0.35, p = 0.02) and weakly with bigger markets (+0.28, p = 0.08) (fig7). Weak, 42 points, not causal. The trend (premium points per year) is unrelated to the premium level (rho 0.11).
5. **Forecasting (stop: not useful).** Rule: next-4-week price change = a + b x (premium minus its own 26-week mean), pooled over markets, one slope. MAE vs "no change": organic -9 % on validation (worse), +2.5 % rolling (expanding window, refit every 4 weeks, 2016-07 to 2017-10); conventional +5.2 % validation, +2.1 % rolling. Direction hit-rate 46 % (organic) and 67 % (conventional) on validation. Descriptively, when the premium is in its lowest decile (n = 43) conventional fell 0.09 USD and organic rose 0.09 over 4 weeks, and when highest (n = 39) conventional rose 0.23 (fig8), consistent with mean reversion but a few clustered weeks only. Gains of 0-5 % are not worth a feature; the premium mostly restates the recent conventional move.

## What changed under variation (fig9)
- Direction of every finding is stable across 24 variants (ratio vs USD difference, metros vs all, window 4/8/13, smoothing).
- Premium-absorbs-swings correlation: -0.54 to -0.38 for ratio, only -0.38 to -0.13 for USD difference (the USD gap is partly a mechanical level effect). Window 4 gives the strongest, 13 the weakest.
- Share cheaper: 2017 is 9-12 %, 2015 1-2 % everywhere; smoothing (mean3) lowers shares (6.6 -> 4.6 % overall) because single-week dips vanish.
- Organic-over-conventional pass-through depends strongly on window (0.36 at 4 weeks, 0.80 at 13 weeks with smoothing).
- Forecast: organic rolling +1 to +3 %, conventional 0 to +2 %, validation organic always negative (-8 to -15 %): never useful in any variant.

## Caveats
- AveragePrice is a volume-weighted average; organic volumes are small, so organic prices are noisier and premium is sensitive to mix. Premium < 0 may partly be mix, not a true price inversion.
- Region hierarchy: `all` includes macro regions and state areas that overlap metros; results barely change but they are not independent. TotalUS is excluded (organic placeholder 1.00 in 2015-07/08).
- Years: 2017 stops in November; decomposition uses Jan-Nov for all years. Only 3 years, so "trend" is really two or three regimes.
- Pooled market-weeks are strongly correlated across markets (shared national shocks), so p-values and sample sizes overstate precision; the forecast evaluation has few independent weeks (validation = 17 weeks).
- Validation (Aug-Nov 2017) contains the 2017 conventional spike, which makes the validation forecast result unusually volatile.

## Rerun
```
uv run python organic-premium/analyze.py            # ~5 s, 24 variants
uv run python organic-premium/analyze.py --set window=8 --set smooth=none
```
Outputs: `results.csv` (one row per variant), `decomposition_by_year.csv`, `lag_response.csv`, `volatility_by_market.csv`, `cheaper_*.csv`, `market_table.csv`, `low_premium_rule.csv`, `figures/fig1..fig9`.
