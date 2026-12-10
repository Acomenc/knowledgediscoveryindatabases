# weekly-changes: distribution of week-over-week price changes across markets

**Question (Ideas.md item 1).** Per week, how are the price changes of all markets distributed, how much do markets move together, and does that depend on avocado type, change measure or market level?

## Grid
`type` {conventional, organic} x `measure` {diff (USD), log (%)} x `market_set` {metros (42), macro (8), all (53, mixed levels)} = 12 variants. Per-variant figures only for `diff` with `metros` and `macro` (4 variants x 5 figures); summary figures cover all 12. Statistics in `results.csv` use train+validation weeks only (< 2017-12-03); thresholds (top quartile of |median|, bottom 15 % agreement) are also fitted there. Test weeks are shown shaded but never used for a choice.

Definitions: *agreement share* = share of markets whose change has the same sign as the cross-market median (zero changes ignored; undefined when the median is exactly 0, which happens in 4-17 weeks per variant because prices are 2-decimal). *Synchronised week* = |median| >= train+val 75th percentile and agreement >= 0.80.

## Headline figures
- One box per week, conventional metros: ![](figures/wide_type-conventional__measure-diff__market_set-metros.png)
- Per-year version (legible boxes), organic macro: ![](figures/years_type-organic__measure-diff__market_set-macro.png)
- Dispersion and synchrony over time, organic metros: ![](figures/sync_type-organic__measure-diff__market_set-metros.png)
- Variant x metric summary: ![](figures/summary_heatmap.png)
- Synchronised weeks per variant: ![](figures/summary_sync_raster.png)

Other figures: `scatter_*` (|median| vs IQR and vs agreement), `season_*` (by month), `summary_agreement.png`, `summary_variant_correlation.png`. Consensus weeks: `consensus_sync_weeks.csv`.

## Findings
- Typical week: conventional metros mean agreement 0.69 (macro 0.76); organic 0.62 (macro 0.70). Random signs would give ~0.5-0.55, so markets move together, but only loosely: median IQR 0.11 USD (conventional) / 0.17 USD (organic) vs a median |national move| of only 0.02-0.025 USD. Dispersion is 4.4x (conventional) and 8.4x (organic) the typical median move (metros).
- **Organic is less synchronised than conventional** in every one of the 6 comparable variants: share of synchronised weeks 3 % vs 12 % (metros), 10 % vs 23 % (macro); mean agreement 0.62 vs 0.69.
- **Most synchronised weeks, conventional** (all 6 variants flag them): 2018-02-04 (median -0.29 USD, largest), 2017-12-31 (-0.235), 2016-12-04 (-0.19), 2017-02-05 (-0.17), 2018-01-21 (-0.155), 2016-02-07 / 2016-02-21. Several are in the test period (Dec 2017 - Feb 2018, a long run of synchronised falls), and the 2017-09 to 2017-12 validation stretch is a sustained synchronised decline. Mostly sharp national drops.
- **Organic** synchronised weeks are few: 2017-03-12 (+0.155), 2016-10-30 (+0.145), 2015-02-01 (-0.11), 2017-08-27 (+0.075), plus 2017-12-31 in the `all`/macro variants.
- Bigger national moves are also more synchronised (Spearman |median| vs agreement 0.84 conventional metros, 0.70 organic metros), and weakly more dispersed (|median| vs IQR rho 0.40 / 0.22): large moves are shared, but the spread widens somewhat too.
- Seasonality: February is the most synchronised month for conventional (mean agreement 0.80 metros, 0.90 macro; Feb pooled changes also have the widest whiskers). Other months sit at 0.65-0.72. Organic shows no clear month (0.57-0.65 metros; weakly higher in autumn/winter).
- Weekly IQR series: within a type, metros vs macro correlate only moderately (Spearman 0.48 conventional, 0.55 organic); across types ~0.0, so dispersion in conventional and organic is driven by different weeks. diff vs log are nearly identical, so the measure hardly matters.

## What changes or breaks findings
- **Macro vs metros:** direction of all conclusions is the same, but macro shows higher agreement and 2x as many synchronised weeks, partly mechanical: 8 aggregate regions average away local noise and agreement is coarse (steps of 1/8). Organic macro shows more synchronised weeks (19 vs 4 over the full sample) and different dates; organic conclusions about *which* weeks are synchronised are not robust to market set, only the count ordering conventional > organic is.
- `all` mixes hierarchy levels (macro regions contain the metros) so its numbers sit between metros and macro and double-count; treat as a robustness check only.
- diff vs log: sync counts differ by 1-3 weeks; no qualitative change.
- Seasonal (monthly) results rest on only 3 years (Dec: 2), so per-month boxes have 3-4 weeks per year; the February effect is driven by a few weeks (2016-02-07, 2017-02-05).

## Caveats
- The median is itself computed from the same markets (self-inclusion); with 8 markets this inflates agreement more than with 42.
- Test weeks are shown but excluded from thresholds, seasonal and summary statistics; `n_sync_all` counts flagged weeks over the full sample.
- Data artefact: organic TotalUS price is a constant 1.00 for 2015-07-05..2015-08-09 (macro regions normal); masked as missing for the TotalUS overlay and `match_totalus_sign`.
- Sign agreement with TotalUS change is only 0.75-0.82 (TotalUS is volume weighted, the median is not).
- Wide plots clip extreme outliers from view (0.5-99.5 percentile range).

## Rerun
`uv run python weekly-changes/analyze.py` (about 10 s) from `plots-erik/`. Narrow the grid, e.g. `--set type=organic --set market_set=metros,macro`. Note per-variant figures are only produced for `diff` with `metros`/`macro`.
