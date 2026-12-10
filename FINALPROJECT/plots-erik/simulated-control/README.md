# Simulated control: is the pipeline broken, or is avocado just hard to forecast?

We ran the same Ridge / random-forest pipeline on simulated price series with known structure. Wherever structure exists (mean reversion, seasonality, a shared factor with local reversion) the models beat the naive last-price forecast by 4-20 %. On a pure random walk they cannot, and on real avocado prices they do not either (relative MAE 1.01-1.09). So the pipeline works, and the real result says avocado prices offer little structure that a price-window model can use; real data looks closest to the random walk.

![hero](figures/fig1_hero_val_rel__lookback-24.png)

Relative MAE = model MAE / naive MAE (4-week-ahead, averaged over horizons 1-4, validation weeks; below 1 beats naive). Dots = 5 simulation seeds; real data is one run. Lookback 24.

## Findings (validation, lookback 24, mean over seeds; Ridge / RF)
1. **Random walk (negative control)**: conventional 1.00 / 1.03, organic 1.00 / 1.05. Models do not beat naive; RF is slightly worse (overfits noise).
2. **Mean-reverting AR(1)** (lag-1 change autocorrelation -0.28 as in real data): 0.80 / 0.81. The pipeline finds easy structure.
3. **Seasonal** (AR(1) noise plus annual sine): 0.81-0.94 across amplitudes 0.05 / 0.10 / 0.20 USD. All beat naive. Gains shrink as amplitude grows, because the pipeline sees only prices, not the calendar, so a slow seasonal swing mostly adds unpredictable drift (fig3).
4. **Common national factor + local reversion** (half-life 1.5 weeks): 0.87-0.96, with large seed spread on conventional (some seeds near or above 1). Still beats naive on average.
5. **Real**: conventional 1.04 / 1.02, organic 1.10 / 1.10 at lookback 24 (1.07 / 1.00 and 1.07 / 1.03 at lookback 8) (CV inside train: 0.96-1.07). Mean absolute gap to the real numbers (val and CV, both models, both types): random walk 0.05, common factor 0.11, seasonal 0.12-0.20, AR(1) 0.22. Real data is closest to the random walk, then the common-factor process.
6. Lookback 8 gives the same picture (figures with `lookback-8`; numbers in `results.csv`).

## Caveats
- Simulations are simplified and calibrated only on scale: per-market train mean price, per-market weekly-change sd (random walk: sd of 12-week changes / sqrt(12), otherwise the walk drifts to negative prices), mean pairwise correlation of weekly changes (common factor).
- The AR(1) and seasonal processes revert to a fixed level, which real prices do not (real levels drift), so they are easier than real data by construction. Real avocado has negative change autocorrelation but still no gain; a drifting level plus noise (like the random walk with noise) is the likely reason, which this experiment does not isolate.
- The common-factor series wander more than real ones (fig2); the shared factor is likely too strong.
- Seasonal phase is the same in all markets; no calendar features are given to the models (same as the team pipeline).
- Real-data CV folds (inside train) and validation disagree for organic (CV ~0.96, val ~1.07): few weeks, noisy.
- Only 5 seeds; spreads are shown, not tested. Test weeks are never used.

## Files
`analyze.py` (GRID + `sweep`), `results.csv` (one row per variant), `figures/` (hero val/CV for lookback 24 and 8, examples, amplitude plot).

## Rerun
```
cd FINALPROJECT/plots-erik && uv run python simulated-control/analyze.py   # ~6 min
uv run python simulated-control/analyze.py --set seed=0,1 --set type=conventional   # quick
```
