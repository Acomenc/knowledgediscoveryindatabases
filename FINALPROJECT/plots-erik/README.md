# plots-erik — sweep-based exploration of the avocado data

Each folder answers one of the original ideas (listed with their answers in
[report-notes.md](../report-notes.md)). Instead of fixing one
procedure, every script sweeps a grid of choices (avocado type, change measure,
market set, reference, model, features, …) and reports which findings survive
the variations.

| Folder | Idea | Headline finding |
|---|---|---|
| [weekly-changes](weekly-changes/README.md) | Box plot of weekly changes across regions, time on x | Markets move together only loosely (on average 69 % of conventional metros move in the median's direction, 62 % organic). Organic is less synchronised in every variant. February is the most synchronised month for conventional. |
| [alignment](alignment/README.md) | Which regions follow the average trend, which do not | Upstate NY (Albany, BuffaloRochester, Syracuse) ranks last in every lag-0 conventional variant (r ≈ 0.04–0.10 vs 0.70 for Charlotte). They move with each other (r 0.47) but not with the rest. Organic aligns about half as much (0.21 vs 0.46). Rankings are stable across variants (ρ 0.94–1.00) except at lag 1. There are no strong leader markets. |
| [trend-feature](trend-feature/README.md) | Does a cross-region trend feature help aligned vs non-aligned regions? | Knowing the other regions' trend in the forecast weeks (oracle) helps aligned markets far more (MAE −28.5 % vs −9.8 % on validation; the gap is positive in 14/16 CV variants). The real, origin-time features gain only 1–5 %, and the "aligned benefit more" pattern does not survive CV. The trend is followed but not predictable. Without the feature, Ridge and RF are no better than naive (relative MAE 1.07 / 1.04). |
| [latent-region](latent-region/README.md) | Latent region representation instead of one-hot | No region encoding reliably beats having none, on validation or in CV (differences ±0.5 pp in CV vs fold std ≈ 7.5 pp). Compact encodings only look good against one-hot because one-hot is harmful. The latent map is interpretable: changes-PC1 is the national-movement factor (r 0.99 with the alignment score), PC2 is volatility, and Florida, Northeast and upstate NY cluster clearly. |
| [organic-premium](organic-premium/README.md) | Idea loop: organic–conventional pair | Organic costs 54 % more than conventional in 2015 and 33 % in 2017, mainly because conventional got dearer. When conventional spikes, the premium absorbs it, and organic is even cheaper in up to 40 % of markets in some weeks. Not useful for forecasting. |
| [smoothing-regimes](smoothing-regimes/README.md) | Idea loop: why models ≈ naive | Prices wobble: weekly moves partly reverse in every conventional metro. Averaging the last 3 weeks beats the last price only in calm periods (0.94–0.97) and loses in trending ones (1.09 in validation). Nothing simple predicts which period you're in. |
| [peer-gap](peer-gap/README.md) | Idea loop: law of one price | About half of any price gap between a city and its peers closes within 4 weeks, in every year. You can predict which cities get cheaper relative to the rest (MAE 0.91× naive), but not where the whole market goes (0.98–1.02×). |
| [forecast-limits](forecast-limits/README.md) | Idea loop: what is predictable at all | About half of the conventional forecast error is the national swing, which nothing predicts (no repeatable seasonality; the national price is close to a random walk). Cities' gaps to the national level are pulled back and partly predictable, but that is too small to beat naive on full prices. |
| [simulated-control](simulated-control/README.md) | Idea loop: is the pipeline broken? | No: on simulated prices with structure, the same Ridge/RF beat naive by 10–20 %; on a random walk and on real avocado prices they don't. Real prices behave closest to a random walk. |
| [given-others](given-others/README.md) | User idea: latent region representation, other cities' prices known | Given the other cities' target-week prices, a city's 4-week error is 0.56× naive (conventional) and 0.68× (organic) in CV. Plain ridge on all cities beats PCA, Fourier/PAA neighbours and the lecture's trend+seasonal+random decomposition; the decomposition gives a readable city map. |
| [report-figures](report-figures/README.md) | Report: data, preprocessing, evaluation plan | Coverage, hierarchy check, cleaning, levels vs changes, split and windows, CV scheme: one figure per data mining step. |
| [market-groups](market-groups/README.md) | Which city markets move as groups, and do the groups persist? (from the earlier inventory, 2015–2016) | Jacksonville, Miami, Orlando and Tampa (conventional) move together with weekly price-change correlations of about 0.99 in both years; a looser organic group is Boise, Portland, Seattle and Spokane. Most other cities form no stable group. Similar average prices can hide different weekly moves (Orlando vs Seattle). |
| [similarity-spectral](similarity-spectral/README.md) | Price similarity of the 42 regions; spectral decomposition and spectral clustering | The first eigenvector (common movement) carries 27 % of price variation; 3 eigenvalues exceed noise. The eigengap gives 4 clusters: a large inland group (21), Florida/South-East (11), the North-East corridor (6, tightest: +0.64 inside) and upstate NY (+ St. Louis), which moves with no one else. |
| [size-mix](size-mix/README.md) | Stability and drivers of the avocado size mix; size series compared | The size mix is a market fingerprint: market effects explain about 92 % of small-share variance, and season explains at most 0.9 %. Conventional shows Simpson's paradox for price (small share vs price: pooled r −0.31, within-market r +0.16). Volume change and price change are strongly negatively related in the same week (−0.49 small, −0.65 large). |

New questions are generated and triaged in [IDEA-LOOP.md](IDEA-LOOP.md). Findings, figures and open ideas for writing the report: [report-notes.md](../report-notes.md).

## Run

```sh
cd FINALPROJECT/plots-erik
uv sync                                   # once
uv run python alignment/analyze.py        # full grid
uv run python alignment/analyze.py --set type=organic --set measure=log,diff
```

`--set key=v1,v2` replaces one grid dimension without editing code; unknown keys
are rejected with the list of valid ones.

## Shared definitions ([common.py](common.py))

- **Market sets.** `metros` = 42 metro markets (same universe as `../inventory/`),
  `macro` = the 8 macro regions that sum exactly to TotalUS, `all` = every region
  but TotalUS (mixes hierarchy levels, as the forecasting notebook does).
- **Change measures.** `diff` (USD), `pct` (%), `log` (log return ×100), `z`
  (USD change standardised per market).
- **Reference trend.** Leave-one-out mean or median change of the *other*
  markets, so a market never contributes to its own reference.
- **Alignment score.** Correlation of a market's change with its reference
  (Pearson or Spearman, optional lag).
- **Split.** Same chronological 80/10/10 calendar split as
  `forecasting_algorithms_features.ipynb`; nothing here uses the test period.

## Adding a variation

Add a value to a list in the script's `GRID`, or add a new key and branch on
`v["key"]` in the loop. Figures are named by `variant_slug(v)`; numeric results
go to the folder's `results.csv`, one row per variant.
