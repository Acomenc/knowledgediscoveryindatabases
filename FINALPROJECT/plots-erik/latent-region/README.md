# Latent representation of the region

**Question.** The forecasting notebook found that a one-hot region encoding (50+ columns) *raised* validation MAE. Does a compact, learned description of each market help where one-hot did not, and what do the dimensions mean?

**Setup (mirrors `forecasting_algorithms_features.ipynb`).** Per-series sliding windows (lookback L prices -> next 4 weekly prices), one global model per type predicting the 4 price *changes* from the last price, windows with gaps or targets crossing a split boundary dropped. Metric: MAE in USD averaged over the 4 horizons, reported as **relative MAE = model MAE / naive (last price) MAE** (below 1 beats naive). Split: train < 2017-08-06 <= validation < 2017-12-03 <= test (test never used). Besides validation there is an expanding-window CV inside train: 4 folds with origins at weeks 75/90/105/120, 15 target weeks each; the encoding is refit on each fold's training weeks only.

## Grid (288 variants, ~4 min)

| parameter | values |
|---|---|
| type | conventional, organic |
| model | ridge (alpha 10, standardised inputs), rf (100 trees, depth 10, min leaf 5, seed 0) |
| lookback | 8, 24 |
| market_set | metros (42), all (mixed levels, as in the notebook) |
| encoding | none, onehot, pca_changes_k, pca_levels_k, seasonal_k (k = 1,2,3,5), stats, cluster_3, cluster_6, target_enc |

Encodings: *pca_changes* = SVD of the standardised weekly log-change matrix, market loadings on first k components; *pca_levels* = same on standardised price levels; *seasonal* = SVD of each market's centred mean log price by calendar month (12 values; week-of-year has too few train observations); *stats* = mean price, volatility, mean log volume, organic share, alignment (`common.alignment`, leave-one-out reference); *cluster* = average-linkage clustering on 1 - corr of changes, one-hot cluster id; *target_enc* = mean train-period 4-week USD change per market.

Pruned: RF 100 instead of 200 trees (runtime); no RF/ridge hyper-parameter search; macro market set not run; per-variant figures only for metros/L24 (fig 4) and metros/L24 plus all/L8 (fig 3a). All 288 variants are in `results.csv`.

## Headline figures

![Latent maps coloured by cluster](figures/fig1_latent_map_by-cluster.png)
![Interpretation](figures/fig2_interpretation.png)
![Relative MAE by encoding](figures/fig3a_rel_mae_by_encoding__market_set-metros__lookback-24.png)
![Robustness vs none, validation](figures/fig5_robustness_heatmap_val_rel.png)

Also: `fig1_latent_map_by-alignment.png`, `fig3b_rel_mae_vs_k.png`, `fig4_per_market__*.png`, `fig5_robustness_heatmap_cv_rel_mean.png`, `fig3a_...market_set-all__lookback-8.png`. Tables: `results.csv` (one row per variant, incl. per-fold CV), `encoding_summary.csv` (deltas vs none/onehot, share of configs better on both validation and CV), `interpretation.csv`, `clusters.csv`, `per_market_val_mae.csv`.

## Findings

- **No latent encoding beats "none" reliably.** Averaged over all 16 configs, every encoding has a *positive* validation delta vs none (worse): pca_changes_1 +1.4 pp of naive MAE, seasonal_1 +0.9, cluster_3 +0.5, target_enc +0.4, up to pca_levels_5 +6.9 and stats +9.7. CV deltas are within +-0.5 pp (e.g. pca_levels_1 -0.2, pca_changes_1 -0.1). Share of configs better than none on both validation and CV is at most 25% (target_enc, cluster_3) and 0-12% for PCA.
- **Latent beats one-hot, but only because one-hot is bad on validation.** Ridge: one-hot is +3.9 pp (conventional) and +10.8 pp (organic, L24 metros) worse than none on validation. Compact encodings (k=1, clusters, target_enc) avoid most of this damage (vs one-hot: pca_changes_1 -2.8 pp, target_enc -3.8 pp averaged over all configs), but they only recover to roughly "none". For RF, one-hot is ~neutral (conventional -0.1 pp) and latent encodings are slightly worse.
- **More dimensions hurt.** Validation delta grows monotonically with k for PCA (RF organic, pca_changes: +5.9, +6.8, +11.8, +13.4 pp for k=1,2,3,5); the best k is 1 (or 0). Components beyond the first mostly let trees memorise market identity (pca_levels_k>=2 is nearly an ID code).
- **CV and validation disagree for organic.** Organic CV relative MAE is ~0.96-0.97 (beats naive) while validation is ~1.07-1.10 (loses to naive), i.e. the validation window (Aug-Nov 2017) is a different regime (organic price rise). Encodings with the best organic CV gain (stats, -1.8 pp RF; -1.2 pp ridge) are among the worst on validation (+10 to +16 pp). Do not select an encoding on one window. CV std across folds (~0.075 relative MAE) is >10x larger than the differences between encodings, so most CV "wins" are noise.
- **What the dimensions mean (fig 1-2).** PCA-of-changes PC1 is the national price-movement factor: correlation 0.99 (conventional) / 0.93 (organic) with the alignment score, 27% of variance (conventional). PC2 contrasts movers: it is -0.56 with volatility and -0.55 with alignment (conventional). PCA-of-levels PC1 (57% of variance) is the common level; PC2 is mean price (-0.72 conventional, +0.73 organic, i.e. sign arbitrary). Seasonal PC1 (77% of variance) is volume/size (0.64 with log volume) and PC3 organic ties to volatility and organic share (0.57, 0.53). So the useful content is largely duplicated by cheap descriptors (alignment, mean price, volume) and carries little future-price signal.
- **Geography is visible.** In the changes map (conventional) the four Florida/Southeast markets (Orlando, Tampa, Jacksonville, Miami) sit together at the bottom of PC2 (about -0.65), the Northeast (Boston, New York, Hartford, Harrisburg, Baltimore, Philadelphia) at the top, upstate NY (Albany, Buffalo/Rochester, Syracuse) forms its own average-linkage cluster at low PC1 (the least aligned markets), Houston and Dallas are neighbours. California cities are loosely grouped (strongest in the levels map), less crisp than Florida and the Northeast. Phoenix/Tucson, Pittsburgh, St Louis are singleton clusters (outliers).
- **Market set / lookback.** Effects are similar for `metros` and `all`; the damage from richer encodings is largest for lookback 8 (more room for the region code to substitute for missing history): organic RF L8, pca_levels_5 +21 pp (metros) vs +10 pp (L24, metros).

## What changes or breaks findings

- Ridge organic: CV slightly *favours* one-hot (-1.5 pp) and stats (-1.2 pp) while validation penalises them +10 to +12 pp (heatmap columns "ridge orga").
- Only a few cells go below zero on validation: pca_changes_1 for RF conventional (-0.2 to -1.7 pp), cluster_3/6 for RF organic L8 (-0.1 to -0.9). These are within noise (see std above) and not replicated in CV across configs.
- Conventional ridge relative MAE (CV 1.14) and RF (1.05) are above naive in most folds; every encoding differs from "none" by less than a fold's noise.

## Caveats

- Encodings are fit on training weeks, but they summarise a short history (~135 weeks train, 75 in the first CV fold), so loadings of 42-50 markets from ~100 weekly changes are noisy.
- Self-inclusion: PCA/alignment/target_enc for a market use that market's own train-period data (clusters use the market's own correlations). In CV the encoding is refit within fold, so no leakage into the evaluated weeks, but it can still encode in-sample behaviour of the training windows (target_enc is the clearest case).
- `all` mixes hierarchy levels (regions contain metros), so those markets are not independent; 4 CV folds overlap in train data and are strongly correlated; PCA signs are fixed by sum of loadings and are arbitrary across fits (components could flip between folds; tree/ridge cannot align them, which is a further cost of a refit latent code).
- Organic WestTexNewMexico misses 3 weeks (windows with gaps dropped). Only one RF seed and fixed (untuned) parameters; relative MAE differences < ~1 pp should be considered ties.
- Fig 4 uses the encoding with best mean CV relative MAE (stats for organic) and shows its validation per-market change; a CV-selected encoding performing worse on validation is itself the finding.

## Rerun

```
uv run python latent-region/analyze.py                      # full grid, ~4-5 min
uv run python latent-region/analyze.py --set type=organic --set model=ridge --set encoding=none,onehot,pca_changes_1,stats
```
(run from `plots-erik/`; the heatmaps/bars adapt to the subset, but a subset overwrites `results.csv` and the figures.)
