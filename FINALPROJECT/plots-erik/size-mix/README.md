# size-mix: how stable is the avocado size mix, and what changes it?

Question (Ideas.md): how stable is the relation of avocado sizes (PLU 4046 small, 4225 large, 4770 xlarge)? Is it driven by season, average price, or region? Do size series trend differently?

## Data checks
- `TotalVolume = small + large + xlarge + TotalBags` holds exactly (max relative residual 8e-2 in a handful of rows, median ~1e-16). Bags are therefore a separate "bagged/unknown" component, not a fruit size.
- Conventional PLU volumes are never near zero. Organic: small=0 in 242 rows, large=0 in 61, **xlarge=0 in 5,496 rows (median 0)**; Tampa and MiamiFtLauderdale organic have weeks with 2-4 units.
- Minimum-volume rule: a market-week is used only if small+large+xlarge >= 1,000 units (drops organic metros mostly Tampa/Miami; organic metros = 41). Organic xlarge share is mostly structural zero and is not modelled.
- All statistics use weeks before the test period (train + validation, 2015-01 to 2017-11); time plots show everything with the split shaded.

## Grid
`type` (conventional, organic) x `share_base` (plu_sum, total_volume) x `market_set` (metros 42, macro 8) x `price_control` (raw, within_market_demeaned) x `season_unit` (month, weekofyear) = 32 variants, one row each in `results.csv`. Note: `price_control` only changes the price-alone R2 and the headline correlation; the unique ("added last") price contribution is identical by construction because market fixed effects are in the model.

## Headline figures
![time](figures/01_time__type-conventional__share_base-total_volume.png)
![region](figures/02_region__type-conventional__share_base-plu_sum__market_set-metros.png)
![price](figures/04_price__type-conventional__share_base-plu_sum.png)
![decomposition](figures/05_decomposition__type-conventional__share_base-plu_sum.png)
![comovement](figures/06b_size_comovement__type-conventional__market_set-metros.png)

Robustness: `07a_robust_decomposition`, `07b_robust_price_correlation`, `07c_robust_stability`. Others: `03_season__*`, `06a_size_series__*`.

## Findings (conventional, metros, plu_sum unless stated)
- **The mix is a market fingerprint.** Market fixed effects alone explain ~92 % of the variance of the small share (76 % unique) and likewise for large (91 % / 77 %). Between-market sd of the small share is 29 pp vs 7.6 pp over time within a market. Market means in the first vs second half of the window have Spearman rho = 0.95 (0.88-1.00 across variants). Examples: small share is 85 % in NewOrleansMobile, 2 % in Boston.
- **Season explains almost nothing.** Unique R2 of season <= 0.9 % in all 32 variants (month or week-of-year). Seasonal amplitude of the mean small share is ~4 pp (3-7 pp across variants) and the year-to-year correlation of the profile is about zero (-0.2 to 0.4), i.e. not a repeatable pattern. 3 years only.
- **Trend matters only in some variants.** Unique R2 of a linear time trend is ~0 for conventional PLU shares but 8-16 % for organic with total_volume base (driven by rising bagged share). Bagged share of TotalUS rises +7 pp/yr (conventional) and +17 pp/yr (organic), so small and large shares in total_volume fall (-2.3 / -4.2 pp/yr conventional) while in plu_sum conventional small rises +1.8 pp/yr and large falls -1.1 pp/yr.
- **Price: Simpson's paradox for conventional.** Pooled r(small share, price) = -0.31, between-market r = -0.61, but within-market r = +0.16 (81 % of markets positive); large flips the other way (+0.32 / +0.61 vs -0.13). Price alone "explains" ~10 % of the share variance raw but ~0 % uniquely once market is controlled. Within-market sign for macro / volume base shrinks to ~0 (small, conv vol macro: 0.00).
- **Organic does not show it.** Correlations are weaker and signs are inconsistent (small within r = -0.15 metros, +0.02 macro with vol base); the between-market effect is clear only for macro (-0.59).
- **Size series move together but trend differently.** Conventional TotalUS volume trends: small -6 %/yr, large -11 %/yr, xlarge -27 %/yr (organic: small -19 %, large +1 %, xlarge -36 %). Correlation of weekly log volume changes, small vs large: 0.73 nationally but only 0.32 (median metro); rolling 26-week correlations swing between 0.1 and 0.9.
- **Supply vs price timing:** contemporaneous correlation of volume change with price change is strongly negative (conventional metros median -0.49 small, -0.65 large, -0.14 xlarge; TotalUS -0.79 large). Lead/lag correlations (+-1 week) are small (|r| <= 0.3, peak at lag 0 for all sizes), so there is no clear evidence that one size leads price; organic is ~0 at every lag.

## What changes or breaks findings
- Total_volume base + organic: bag share trend takes over (trend R2 8-16 %), market share drops to 50-56 %.
- Macro (8 markets) gives only 1,216 obs and larger between-market r, less reliable within-market signs.
- Week-of-year seasons give the same near-zero season R2 but a noisier profile (each week-year cell is one observation per market).

## Caveats
- TotalUS and macro regions are aggregates of metros, so macro/metro variants are not independent. Markets overlap hierarchically (metro within macro).
- Shares are bounded 0-100 and bimodal across markets; OLS R2 is descriptive, not a model for forecasting. Within-market price effects can be reverse causality (a short supply of one size lifts price).
- Only 3 seasonal cycles; seasonal and trend terms cannot be cleanly separated. Organic xlarge is mostly zero.
- Only plain descriptive statistics on the pre-test window; no test period used.

## Rerun
From `plots-erik/`: `uv run python size-mix/analyze.py` (~40 s, 33 PNGs). Narrow the grid, e.g. `uv run python size-mix/analyze.py --set type=organic --set season_unit=month` (note: this overwrites results.csv with the subset and robustness figures use only the subset).
