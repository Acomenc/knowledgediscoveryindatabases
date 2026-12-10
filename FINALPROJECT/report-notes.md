# Report notes: findings, figures and open ideas

Lookup sheet for writing the report and the talk (due by email before the
presentation on **21 Dec 2026, 15:00**). Everything links into `plots-erik/`.
Numbers are for the 42 metro markets: train Jan 2015 – Jul 2017, validation
Aug – Nov 2017; the test period is untouched unless stated. Relative MAE < 1
means better than naive ("next price = last price").

**The story in one sentence:** a city's avocado price is a national swing plus a
local gap; the local gap is pulled back and partly predictable, the national swing
behaves almost like a random walk, so no model beats naive on full prices.

**Agreed for the report:** data and findings do the talking, not our procedure.
The intro keeps the Stage 1 goal as a target (forecast the price about 4 weeks
ahead). Sections follow the course's KDD steps, each shown with figures; not
every section has to serve the storyline. Avocado type stays a split, not a
pooled binary feature.

---

## 1. Domain and goal

- Goal (Stage 1 wording): develop and evaluate a model that forecasts the average
  weekly avocado price about one month (4 weekly steps) ahead.
- The brief allows extra goals, each matched to a data mining task. Not decided
  yet, see [open ideas](#open-and-promising-ideas).

## 2. Data understanding

| Fact | Number | Figure |
|---|---|---|
| Series | 54 regions × 2 types = 108 weekly series, 169 weeks (4 Jan 2015 – 25 Mar 2018), 18,249 rows | [D1 coverage grid](plots-erik/report-figures/figures/D1_coverage.png) |
| Gaps | Only organic WestTexNewMexico: 6 Dec 2015, 18 + 25 Jun 2017 | D1 |
| Placeholder | Organic TotalUS = exactly 1.00 for 6 weeks (5 Jul – 9 Aug 2015) while the median city costs 1.78 | D1, [P2](plots-erik/report-figures/figures/P2_cleaning.png) |
| Prices | Median 1.13 USD conventional, 1.63 USD organic | [D2 distributions](plots-erik/report-figures/figures/D2_distributions.png) |
| Volumes | Span five orders of magnitude across levels; organic is 2.8 % of national volume | D2, [D3 national over time](plots-erik/report-figures/figures/D3_national_over_time.png) |
| Rows per type | 9,126 conventional, 9,123 organic | — |
| Variable distributions | Volumes are heavily skewed (log scale needed); organic extra large is zero in 69 % of metro-weeks | text only (density figure dropped) |
| PLUs and bags | PLUs + bag types add up to Total Volume; bagged share rises 17 % → 33 % (conventional), 28 % → 65 % (organic) | [D5 stack plot](plots-erik/report-figures/figures/D5_stack_plu_bags.png) |
| Sales by type | Organic grows from 2.0 % to 3.5 % of national volume | [D6 organic share](plots-erik/report-figures/figures/D6_organic_share.png) |
| Price by type | Sales-weighted (42 metros): organic premium 53 % (2015) → 37 % (2017), 46 % in early 2018; lowest 2 % (26 Mar 2017), highest 90 % (7 Feb 2016) | [D10](plots-erik/report-figures/figures/D10_type_prices.png) |
| Weekly price across regions | Sales-weighted quantiles per week (5–95 %), both types pooled; weighted median 0.73–1.69 USD; unweighted median about 27 ¢ higher | [D7](plots-erik/report-figures/figures/D7_weighted_price_by_week.png) |
| Weekly change across regions | Same for the weekly change (weight = average sales of last and this week); in 29 % of weeks the middle half of sales moves in one direction | [D8](plots-erik/report-figures/figures/D8_weighted_change_by_week.png) |
| Price similarity of metros | DTW on z-normalised prices (±4 weeks): distances 1.7–13.4, mean 7.2; Florida four 2.3, Charlotte–Raleigh 2.2, LA–San Diego 2.4, NE corridor 3.8; Pittsburgh (11.3) and upstate NY most unusual. Replaced the change-correlation version in the report; that one lives on in finding 8 | [D11](plots-erik/report-figures/figures/D11_similarity_matrix.png) |
| Size mix | A fixed market fingerprint: market explains about 92 % of the small-avocado share, season at most 0.9 % | [size-mix decomposition](plots-erik/size-mix/figures/05_decomposition__type-conventional__share_base-plu_sum.png) |

## 3. Preprocessing

| Step | Why (finding) | Figure |
|---|---|---|
| Selection: one level only (42 metros) | The 8 macro regions sum exactly to TotalUS (ratio 1.0000 in all 338 type-weeks), so mixing levels counts sales twice. Metros cover about 60 % of national volume | [P1](plots-erik/report-figures/figures/P1_hierarchy_check.png) |
| Cleaning: placeholder | TotalUS is dropped from modelling anyway; where shown, the 6 weeks are set to missing. The 42 local organic prices never equal 1.00 in those weeks | [P2a](plots-erik/report-figures/figures/P2_cleaning.png), [organic-reference](plots-erik/report-figures/organic-reference/README.md) |
| Cleaning: gaps | Left missing; windows touching a gap are skipped (as in the team notebook) | P2b |
| Cleaning: outliers | Hampel filter (12 weeks, 3·MAD) flags 4.5 % of metro price-weeks; kept as real moves. **Check with team:** they only filtered volume | P2c |
| Transformation: changes, not levels | Levels are not stationary (ADF rejects a unit root in 14/42 metros); weekly changes are (42/42) and reverse next week (lag-1 autocorrelation −0.28, negative in 42/42) | [P3](plots-erik/report-figures/figures/P3_levels_vs_changes.png) |
| Feature selection | Type and region features add nothing (team notebook: RF 0.1699 → 0.1701 USD with type; region makes both models worse) | team notebook §8 |
| Split and windows | Chronological 80/10/10: 135 / 17 / 17 weeks; 24-week input, 4-week target; 11,413 / 1,470 / 1,482 windows | [P6](plots-erik/report-figures/figures/P6_split_and_windows.png) |

## 4. Data mining techniques

- Benchmarks: naive (last price), mean of the last 3 weeks, seasonal naive / 52-week replay.
- Team models: Ridge, Random Forest (sliding windows, predict change vs last price).
- Feature variants: trend of the other cities, region encodings (one-hot, PCA,
  clusters, target encoding), local-gap correction.
- Descriptive: alignment score, PCA region map, hierarchical clustering of
  cities, error decomposition.
- Lecture-based representations (given-others): trend + seasonal + random
  decomposition, Fourier and PAA neighbours.

## 5. Evaluation plan

- Metric: MAE in USD, and MAE relative to naive.
- Expanding-window CV with 4 folds inside the train period, then validation,
  then the test period used once. **Still open:** final test run (`RUN_TEST = False` in the team notebook).
- Figure: [E1 evaluation scheme](plots-erik/report-figures/figures/E1_evaluation_scheme.png)

## 6. Findings (results and interpretation)

### Main storyline

**1. Markets move together, but only loosely.** In an average week 69 % of
conventional metros move with the median market (organic 62 %). Charlotte follows
the national trend closely (r = 0.70); Albany, Buffalo/Rochester and Syracuse
hardly at all (r ≈ 0.05–0.10). The ranking holds across all variants (rank
correlation 0.94–1.00).
- [alignment price paths](plots-erik/alignment/figures/fig2_price_paths__type-conventional.png) · [weekly sync raster](plots-erik/weekly-changes/figures/summary_sync_raster.png)

**2. Some cities move as a group.** Jacksonville, Miami, Orlando and Tampa
(conventional) have weekly price-change correlations of about 0.99 in 2015 and
2016, even after removing their largest moves. A looser organic group: Boise,
Portland, Seattle and Spokane. Orlando and Seattle had the same 2015 average
price but very different weekly moves (24.7 ¢ RMS vs 2.9 ¢ for Orlando–Jacksonville).
- [similarity example](plots-erik/market-groups/similarity-example/comparison.svg) · [market groups](plots-erik/market-groups/README.md)

**3. A price is a national swing plus a local gap.** The national swing is 45 %
of the conventional naive forecast error (58 % in validation); organic is 87 % local.
- [error budget](plots-erik/forecast-limits/figures/fig1_hero_error_budget.png)

**4. Local gaps close (law of one price).** About half of a city's gap to its
peers closes within 4 weeks, in every year (slope −0.50 / −0.64 / −0.52,
conventional). Easiest example: Chicago, Nov 2016, 63 ¢ above its peers (16 ¢ is
normal), back below them 4 weeks later. Predicts relative price (0.91× naive),
not the full price (0.98–1.02×).
- [Chicago example](plots-erik/peer-gap/figures/fig2_worked_example.png) · [gap vs change](plots-erik/peer-gap/figures/fig1_hero_gap_vs_change.png)

**5. The national swing has no usable pattern.** The same calendar week's move
barely repeats across years (r ≈ 0.1); a seasonal forecast is 1.18× naive. Over a
quarter a city moves about a third as far as a random walk (variance ratio
0.31–0.37), the national price about two thirds (0.63), so the pull-back is local.
Exception worth testing: an early-February dip in all three years (Super Bowl?).
- [years overlaid](plots-erik/forecast-limits/figures/fig4_seasonality_by_year.png) · [variance ratio](plots-erik/forecast-limits/figures/fig3_variance_ratio.png)

**6. No model beats naive, and the cause is the data.** Ridge and RF reach
1.02–1.10× naive on real prices. The same pipeline on simulated prices:
mean-reverting 0.78–0.79, seasonal 0.83–0.91, national trend + local bounce-back
0.85–0.97, random walk 1.00–1.04. Real prices look like the random walk. Simple
baselines agree: repeating last year's price is about twice as bad as the last
price (27.9 ¢ vs 17.7 ¢ at 4 weeks, conventional).
- [simulated control](plots-erik/simulated-control/figures/fig1_hero_val_rel__lookback-24.png) · [simulated examples](plots-erik/simulated-control/figures/fig2_examples__conventional.png)

**7. Knowing the other cities' prices halves the error.** If the other 41 cities'
prices for the target week are known, a city's 4-week error drops to 0.56× naive
(conventional) and 0.68× (organic) in CV. Plain ridge on all cities beats every
compressed representation; 3 neighbours chosen by the lecture's Fourier / PAA
representation come second (0.66×); the trend + seasonal + random decomposition
predicts worst but gives a readable map (Florida amplifies short-term moves
1.7–1.9×; upstate NY barely follows the trend). Contrast: similar cities' *past*
changes barely help (Florida 21.2 ¢ → 20.9 ¢, persistence 16.7 ¢).
- [hero](plots-erik/given-others/figures/fig1_hero__h-4.png) · [decomposition map](plots-erik/given-others/figures/fig4_decomp_loadings.png)

**8. Regions form four price clusters.** Pairwise price similarity of the 42
regions (correlation of weekly log price changes) and its spectral
decomposition: the common movement carries 27 % of price variation and only 3
eigenvalues exceed noise. Spectral clustering (eigengap, k = 4): a large inland
group (21), Florida and the South-East (11), the North-East corridor (6,
tightest, +0.64 inside) and upstate New York (+ St. Louis), which moves with no
one else (+0.06).
- [similarity matrix with clusters](plots-erik/similarity-spectral/figures/fig1_region_price_similarity.png) · [spectrum and eigengap](plots-erik/similarity-spectral/figures/fig2_spectrum.png) · [eigenvector map](plots-erik/similarity-spectral/figures/fig3_eigenvector_map.png)

### Side findings

- **Organic is a shock absorber.** Premium 54 % (2015) → 33 % (2017), mainly
  because conventional rose (+19 vs +4 log points). Organic passes on 0.56 USD
  per 1 USD over 8 weeks; in some weeks organic is cheaper in up to 40 % of
  markets. [figure](plots-erik/organic-premium/figures/fig1_hero_prices_and_premium.png)
- **Simpson's paradox in the size mix.** Across cities, more small avocados →
  cheaper (pooled r = −0.31, between cities −0.61); within a city, weeks with
  more small avocados are slightly dearer (r = +0.16, 81 % of cities).
  [figure](plots-erik/size-mix/figures/04_price__type-conventional__share_base-plu_sum.png)
- **Prices wobble.** Averaging the last 3 weeks beats the last price in calm
  periods (0.94–0.97×) and loses in trending ones (1.09× in validation).
  [figure](plots-erik/smoothing-regimes/figures/fig1_hero__type-conventional.png)
- **Region encoding doesn't help; one-hot hurts.** The learned embedding is still
  readable: component 1 = follows the national trend (r = 0.99 with alignment),
  component 2 = volatility. [figure](plots-erik/latent-region/figures/fig2_interpretation.png)
- **Cities share the national price level more than they share their own slopes.**
  One common 2015 slope on TotalUS explains 65.6 % of 2016 conventional price
  variation, more than 42 city-specific slopes (55.6 %); for organic about 2 %.
  [national exposure](plots-erik/alignment/national-exposure/README.md)
- **Prices are national, volumes are local.** Rebuilding a size's (PLU) sales
  volume from other series barely works: other sizes in the same city 0.99×
  naive, the same size in other cities about 0.75× (small, large), nothing for
  extra large or organic. [probe](plots-erik/probes/round3_plu_given_others.py)

### Tried and dropped (one line each in the report)

| Idea | Result |
|---|---|
| Real-time trend of the other cities as a feature | Gains only 1–5 %; helps only if the future trend is known |
| Predict direction ("rise > 5 % in 4 weeks") | AUC 0.52 |
| Upstate NY as a data error | No stale or repeated prices; Albany is just volatile |
| Pull forecasts toward the long-run mean | 0.98–1.13× naive |
| Seasonal forecast of the national price | 1.18× naive |
| Organic as a pooled binary feature | Within ±0.04 of separate models |
| Median / exponential smoothing filters | Lose to the last price on average in 2017; help only after jumps that reverse |
| Latent factors for PLU volumes | See "prices are national, volumes are local" |

## 7. Limitations and possible improvements

- Three years of weekly data: too short to learn seasonality (2–3 observations
  per calendar month in train).
- Random Forest cannot predict prices above anything seen in training (the 2017 spike).
- Validation is one spike-and-crash period (17 weeks); differences of a few
  hundredths between models are noise (CV sd 0.04–0.18).
- No supply-side data (Mexican harvest, weather, imports), which drives the
  national swing.
- Improvements: classical per-series models (ARIMA/ETS), forecasts that add up
  across the region hierarchy, external supply data.

---

## Open and promising ideas

**To think about for the Data Study (noted 10 Dec 2026):**
- Which real time-series properties and findings to show there (trend /
  season / noise, autocorrelation, stationarity, the early-February dip,
  volatility per region). The "Time-series perspective" subsection was removed
  because the whole data section takes that view; the P3 facts currently sit
  only as a bullet in "Data quality and preprocessing".
- A good visualisation of size composition (PLU 4046 / 4225 / 4770 shares) versus
  price. Starting point: the Simpson's paradox side finding (across cities more
  small avocados → cheaper, within a city slightly dearer).
- "Data quality and preprocessing" in main.tex is bullet points only; to be
  written out as text, with figures D1, P1, P2, P3, P6.


| Idea | Why promising | Effort |
|---|---|---|
| Final test run of all compared models | Required to close the evaluation plan | Small |
| ARIMA / ETS per series as a classical baseline | Fits the course; strengthens "naive wins" | Medium |
| Extra goals: clustering markets (G2), what moves with price (G3) | The brief allows several tasks; results exist in market-groups, latent-region, size-mix, organic-premium | Writing |
| Early-February dip (Super Bowl) as a calendar feature | Visible in all three years; the only repeating pattern | Small |
| Cold-start reconstruction: a city with no price history, embedded from volume / size mix | The open half of the latent-region idea | Medium |
| Same city's other-type price for the target week (given-others) | Untested; premium analysis suggests a weak link | Small |
| Wider grids for latent models (k > 5, fewer neighbours) | Best variants sit at the grid edge; unlikely to beat ridge | Small |

## Original ideas (from Ideas.md) and where they were answered

| Idea | Folder |
|---|---|
| Box plot of weekly changes per region, time on x | [weekly-changes](plots-erik/weekly-changes/README.md) |
| Which regions align with the average trend, which do not | [alignment](plots-erik/alignment/README.md) |
| Prediction accuracy with a trend-of-other-regions variable, aligned vs not | [trend-feature](plots-erik/trend-feature/README.md), [given-others](plots-erik/given-others/README.md) |
| Latent representation of the region for prediction | [latent-region](plots-erik/latent-region/README.md), [given-others](plots-erik/given-others/README.md) |
| Stability of avocado sizes; season, price, region | [size-mix](plots-erik/size-mix/README.md) |
| Compare time series of different sizes | [size-mix](plots-erik/size-mix/README.md), PLU probe |

More detail: each folder's README, `plots-erik/IDEA-LOOP.md` (internal log of
all probes and decisions), backup of the pre-merge state at
`/Users/erik/orca/workspaces/knowledgediscoveryindatabases/explore-backup-2026-12-10.tar.gz`.
