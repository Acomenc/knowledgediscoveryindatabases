# trend-feature: does a cross-market trend feature help aligned markets more?

**Question (Ideas.md item 3).** Add a variable describing what the other markets did to a price forecaster. Is the accuracy gain larger for markets that are aligned with the national trend than for non-aligned ones? Is the gain real (feature known at forecast time) or only available with future information?

## Setup
- Pipeline mirrors `forecasting_algorithms_features.ipynb`. Input is the last L prices. Output is the next 4 weekly prices, modelled as changes vs the last price. One global model per variant. Windows with missing weeks, or whose 4-week target crosses a split boundary, are dropped. Split: train < 2017-08-06 <= val < 2017-12-03 <= test. **Test is never used.**
- Models: Ridge (StandardScaler, alpha=10) and RandomForest (200 trees, max_depth 10, min_samples_leaf 5, random_state 0). Both are fixed and not tuned.
- Alignment is computed on the **train weeks only** (`common.alignment`, log changes, loo_mean, Pearson, lag 0, per type and market_set). Markets are ranked and split into terciles: aligned (top third), middle, non-aligned.
- Trend features. All use leave-one-out mean USD change of the other markets (same type), except `totalus_origin`.
  - `none`: prices only.
  - `origin_1`: trend in the origin week (1 value).
  - `origin_4`: trend over the last 4 weeks (4 values).
  - `totalus_origin`: TotalUS change at the origin. TotalUS includes the market itself.
  - `oracle_concurrent`: the actual trend during the 4 target weeks. **This is future information, not a forecast.** It is an upper bound.
- Evaluation: (a) validation, with the model fit on train. (b) 4-fold expanding-window CV inside train. Test chunks cover 60-100 % of the train calendar, and each fold trains only on windows ending before its chunk. Reported as mean ± sd over folds. Alignment terciles come from all train weeks (they only define groups, not model inputs).
- Metrics: MAE in USD, and relative MAE = model MAE / naive last-price MAE. "Improvement" = 100 * (1 - MAE_with_feature / MAE_none) for the same group, in %.

## Grid
`type` {conventional, organic} x `model` {ridge, rf} x `lookback` {8, 24} x `market_set` {metros (42), all (mixed levels)} x `trend_feature` {5} = 80 variants. Nothing was pruned. Runtime is about 3 min.

## Headline figures
![bars](figures/fig1_bars_val__set-metros__lookback-24.png)
![heat](figures/fig4_heatmap_cv.png)
![gap](figures/fig5_gap_aligned_minus_nonaligned.png)
![scatter](figures/fig2_scatter_cv__set-metros__lookback-24.png)

Other figures:
- `fig1_bars_{val,cv}__set-*__lookback-*.png`: relative MAE by tercile and feature.
- `fig2_scatter_*`: per-market alignment vs gain.
- `fig3_horizon__*`: gain by horizon h=1..4 and tercile.
- `fig4_heatmap_{val,cv}.png`: all variants.

Data files: `results.csv` (one row per variant), `per_tercile_eval.csv`, `per_market.csv`.

## Findings (means over the 16 type x model x lookback x set cells)
- **Oracle trend gives large gains, and aligned markets gain much more.** Validation improvement: aligned 28.5 %, middle 19.1 %, non-aligned 9.8 %. CV: 13.2 / 11.1 / 5.3 %. The gap is positive in 16/16 variants on validation and 14/16 in CV. Per-market Spearman correlation between alignment and gain is +0.50 (val) and +0.36 (CV). Conventional ridge is strongest: oracle gain about 40 % aligned vs 12 % non-aligned. Conventional prices are the strongest case. Organic oracle gains are small (9 % val, 2.4 % CV overall).
- **Real (origin-time) features help only a little.** Overall gain is 2.0 % (origin_1), 4.7 % (origin_4) and 3.8 % (totalus_origin) on validation. In CV it falls to 0.8 / 1.6 / 1.4 %. Conventional gains are 3-7 % on validation; organic gains are below 2 %.
- **"Aligned benefit more" does not survive CV for origin features.** On validation the gap (aligned minus non-aligned) is positive for origin_4 in 15/16 variants (mean +6.9 points) and totalus_origin 15/16 (+1.5). In CV the mean gap is -0.8 (origin_1), -1.3 (origin_4) and -0.1 (totalus_origin), with positive-gap rates of only 25 %, 0 % and 25 %. The per-market CV Spearman is slightly negative (-0.1 to -0.16). The validation pattern comes from a single short period of about 14 origins. The CV std is 1-9 points, usually larger than the gap.
- **Oracle vs origin separates the two mechanisms.** Aligned markets do follow the contemporaneous national movement (that is what the alignment score measures). But that movement is not predictable from last week's movement, so the benefit is not realisable. Gain from the oracle is about 6x that from origin_1.
- **Horizon.** The oracle gain grows with h (aligned 17.6 % at h=1 to 31.5 % at h=4 on validation). Origin gains are largest at h=1 and shrink at h=4 (origin_4 aligned 8.1 % to 5.0 %).
- **Holds across model, type and lookback?** The oracle ordering (aligned > non-aligned) holds for ridge and rf, for both lookbacks and both market sets. The strongest evidence is for conventional (CV gap +5 to +20 points). Organic oracle CV gaps are near zero for RF (about -0.2 to +2.8) and noisy for ridge (+0.3 to +4.9, sd up to 7.7). Origin features reverse sign between validation and CV for most cells.
- **Baseline context.** Without any feature, the models barely beat or do not beat the naive last price. Mean relative MAE is 1.04 (rf) and 1.07 (ridge) on validation, and 1.00 / 1.02 in CV. A "2 % gain" is therefore relative to a model that is itself about equal to naive. Aligned organic markets are worse than naive on validation (relative MAE about 1.2).

## Which variants break findings
- `origin_*` and `totalus_origin`: the validation gap does not replicate in CV, as above.
- conv | rf | L8: the origin_1 gain for aligned markets is negative in CV (-3.4 % +- 9.9).
- organic ridge: `origin_4` on validation helps aligned by +5 to +8 % but hurts non-aligned by -6 to -11 %. In CV the effect is about 0 for both.
- Organic ridge oracle: a few markets (Pittsburgh, -60 % in CV scatter) get much worse. These are outliers driven by tiny samples.

## Caveats
- **Oracle is not a forecast.** It uses target-week information from other markets.
- **Self-inclusion:** in `market_set=all` the "others" include macro regions that contain the market itself, which inflates the trend-market link. `totalus_origin` always includes the market. The metros results are the cleaner ones.
- **Small samples.** Validation has about 14 origins per series and about 14-18 markets per tercile. CV folds have about 8-14 origins per series. Terciles are rank-based, so the middle and non-aligned groups can be very close in alignment. The gap statistics have a large sd.
- Alignment terciles are fixed from all train weeks and are therefore mildly informed about CV test periods (the grouping only, not the model).
- **TotalUS data fix:** organic TotalUS AveragePrice is a constant placeholder of 1.00 for 2015-07-05..2015-08-09. I set it to NaN before differencing. Windows whose origin has no valid TotalUS change are dropped. To keep the compared variants on identical windows, this drops them for **all** organic variants, not only `totalus_origin`.
- Trend features are USD changes, but alignment uses log changes (as `common.alignment` defaults).
- Hyperparameters are fixed and not tuned per feature set, so results may favour or penalise the feature-richer variants. With RF, extra features also dilute the splits.

## Rerun
```
cd plots-erik
uv run python trend-feature/analyze.py                 # full grid
uv run python trend-feature/analyze.py --set type=conventional --set model=ridge --set trend_feature=none,origin_1,oracle_concurrent
```
Figures and CSVs are regenerated for the selected grid. `none` must be included to get improvement figures.
