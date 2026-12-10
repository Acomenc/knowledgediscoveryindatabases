# Alignment: which markets move with the national trend?

**Question.** For each market, how strongly does its weekly price change co-move with the change of all *other* markets (leave-one-out reference, so no self-inclusion)? Which markets are consistently non-aligned, is this stable over time, and do some markets lead?

**Alignment score** = `common.alignment(chg, common.reference(chg, ref), method, lag)`. Default variant: conventional, log change, loo_mean, Pearson, lag 0, 42 metros, **train period only** (weeks before 2017-08-06, no leakage). Scores of this variant are in `alignment_scores.csv` (market, type, score, tercile).

## Grid (192 variants, `results.csv`)
type {conventional, organic} x measure {log, diff, z} x reference {loo_mean, loo_median} x method {pearson, spearman} x lag {0, 1} x market_set {metros, all} x period {train, full}. Lead/lag (fig 5) has its own 24-variant sweep (`leadlag.csv`): type x measure x reference x period. Rolling alignment (fig 4) uses the default settings on the full period.

## Headline figures
![bars](figures/fig1_bars__type-conventional__measure-log__reference-loo_mean__method-pearson__lag-0__market_set-metros__period-train.png)
![paths](figures/fig2_price_paths__type-conventional.png)
![robustness](figures/fig3a_rank_heatmap.png)
![drift](figures/fig4_rolling_alignment_heatmap.png)

Others: `fig1_bars__type-organic__...png` (+ 3 more bar variants), `fig3b_tercile_share.png`, `fig3c_variant_rank_correlation.png`, `fig3d_one_factor_at_a_time.png`, `summary_mean_alignment_heatmap.png`, `fig4b_rolling_mean_alignment.png`, `fig5a/b/c_*.png`, `fig6_organic_vs_conventional.png`, `fig7_drivers.png`.

## Findings
- **Quick check verified.** Charlotte, RichmondNorfolk, Detroit lead (0.74/0.72/0.70) on the *full* period; on the train-only default the top is Charlotte 0.70, NewOrleansMobile 0.68, RaleighGreensboro 0.64. Bottom is Albany 0.10, BuffaloRochester 0.06, Syracuse 0.04 (train) in every variant. Mean conventional alignment is 0.45 (train, lag 0).
- **Upstate NY is the one rock-solid non-aligned cluster.** Albany, Syracuse, BuffaloRochester rank 39-42 of 42 in all 24 lag-0 conventional variants. They co-move with each other (mean pairwise r 0.47) but not with the rest (0.03 vs 0.23 average pair): a regional price series of their own, not noise. 10 of 42 conventional metros are in the bottom third in >=90% of variants: those three plus HartfordSpringfield, PhoenixTucson, Boise, Pittsburgh, StLouis, NewYork, Portland. 21 metros are never in the bottom third.
- **Organic aligns about half as much**: mean 0.21 vs 0.46 across lag-0 variants (organic is below conventional in all 48 matched lag-0 variants; Wilcoxon p=2e-10 on the default). Organic non-alignment is more spread out: StLouis (-0.08), NewYork, SanDiego, Sacramento, DallasFtWorth, LosAngeles are bottom third in >=92% of variants. Organic and conventional rankings agree only moderately (Spearman 0.45, fig 6); Albany/Syracuse/Buffalo are not reliably bottom for organic.
- **Ranking is robust to measure, reference, method, market set and period, but not to lag.** Spearman vs default: diff 0.99, z 0.94, median ref 0.97, Spearman method 0.94, market_set all 1.00, full period 0.96 (conventional); organic is less stable (median ref 0.80, z 0.90). Lag 1 flips the picture (rho -0.67 / -0.40) and mean score drops to ~0: weekly price changes do not carry information from the previous week's other markets, and the aligned markets show mean reversion.
- **Alignment is only moderately stable over time.** Conventional per-market scores correlate 0.52-0.81 between calendar years inside the training data and 0.47 train vs validation; organic 0.29-0.66. Average alignment moves little (conventional 0.36-0.49, organic 0.17-0.24 across windows) but individual markets jump: DallasFtWorth and Houston go from about 0 to about 0.7 in 2017, PhoenixTucson rises in late 2017 (fig 4). A forecasting feature should therefore use recent windows, not one global score.
- **Leaders and followers are weak.** The cross-correlation peaks at lag 0 for 37 of 42 conventional and 24 of 42 organic metros (fig 5c); off-zero correlations are about -0.05 (mean reversion). Lead score c(-1)-c(+1) is consistently positive across all 12 variants for NewOrleansMobile (+0.35), Boise (+0.31), Charlotte (+0.26), Portland, RaleighGreensboro (conventional) and DallasFtWorth (+0.32), LosAngeles (+0.29), HartfordSpringfield (organic); Boston (-0.47), Indianapolis, HartfordSpringfield (conv.) are followers. Treat as suggestive only.
- **What explains non-alignment?** For conventional: nothing measurable (market size rho 0.11, price -0.21, volatility 0.08, organic share -0.11; all p>0.09). Albany/Syracuse/Buffalo are not unusually small or volatile; they are simply a distinct regional market. For organic: higher volatility (rho 0.57, p<0.001), lower mean price (-0.35) and larger organic share (0.32) go with higher alignment (`drivers.csv`).

## Which variants change or break a finding
Lag 1 breaks everything (no stable ranking). Organic rankings shift most under loo_median and z. Period full vs train changes the order of the top 3 but not the bottom 3.

## Caveats
- With 42 markets and 130-169 weekly changes, individual scores have a standard error of ~0.07-0.08; only large gaps are meaningful (middle-tercile ranks are not).
- The `all` set mixes hierarchy levels: macro regions (and state areas) share metros with their own reference. Results barely change (rho 1.00), but it is not independent.
- Terciles are rank-based by construction; "non-aligned" is relative, not an absolute low correlation (the bottom tercile still has r of 0.2-0.4 for conventional).
- `period=full` and the rolling heatmap include validation/test weeks descriptively; stability numbers use train+validation only; no modelling choice uses test data.
- Volatility partly mechanically relates to correlation; drivers are correlations across 42 points, not causal.

## Rerun
```
uv run python alignment/analyze.py                     # ~20 s
uv run python alignment/analyze.py --set type=organic --set measure=log,diff --set period=train
```
Other outputs: `robustness_by_market.csv`, `one_factor_at_a_time.csv`, `drift_stats.csv`, `rolling_alignment__*.csv`, `leadlag.csv`, `drivers.csv`, `extras.csv`.

## Related: Market exposure to the national price

Does a market's slope on the national (TotalUS) price transfer across years? For conventional price levels, one common 2015 slope removed 65.6% of the within-year variation in 2016, against 55.6% for 42 city-specific slopes. For organic prices both removed about 2%. Details are in [national-exposure](national-exposure/README.md). This uses a different setup: groups and rankings are found on 2015–2016, and forecasts are scored on 45 weekly origins in 2017 before the 3 Dec 2017 test start. Its numbers are not directly comparable with this folder's own.
