# given-others: predict a city when the other 41 cities are already known

**Question (user idea).** Predict city r's price at week t+h (h = 1..4). r's own prices are known up to t. The other 41 metros are known up to and including t+h. Does a latent representation of the cities help, and do representations built from the course lecture (decomposition, Fourier/PAA) beat a generic one (PCA) or a plain ridge on all others?

## Setup
- Data: weekly AveragePrice, 42 metros (`common.wide`), conventional and organic. No missing weeks in the 42-metro matrix.
- Target: price change of r from t to t+h (USD). Reported: MAE of the resulting price in USD, and relative MAE = model MAE / naive MAE (naive = r's price at t; 1.0 = naive).
- Split: train targets before 2017-08-06, validation targets in [2017-08-06, 2017-12-03) (17 weeks). **Test is never used.**
- CV: 4 expanding-window folds inside train. First test chunk starts at 60 % of the train calendar. Fold k fits on targets before edge k and tests on targets in [edge k, edge k+1). Everything learned (PCA loadings, seasonal profile, DFT/PAA representation, neighbours, coefficients) is refitted per fold on weeks before that fold's edge.
- Best variant per model family is chosen by **CV mean relative MAE**, not by validation.
- First usable origin is week 25 for all models, so every model sees the same windows.

## Models (each is a sweep variant)
- `naive`: r's price at t.
- `ridge_all_change`: RidgeCV (alphas 1e-2..1e4) per city on the 41 others' USD change from t to t+h.
- `ridge_all_level`: same, but on the others' price at t+h minus r's own price at t.
- `pca_latent_k` (k = 1, 2, 3, 5), generic latent model. Weekly log changes are scaled by each city's train sd. SVD gives a 42 x k loading matrix. For a target, each city's h-week log change is divided by the same weekly sd (a sum of h standardised weekly changes is a sum of factor scores, so no sqrt(h) factor). Factor scores come from least squares on the 41 others' loadings. r's change is its loading times the scores, times its sd. Representation: k numbers per city. No fitting of a gain; this is a pure projection.
- `decomp_latent` (W = 8, 13, 26), **lecture: time series decomposition, X = Trend + Seasonal + Random**, applied to log price (the multiplicative model on price). Causal. Trend = trailing mean of log price over W weeks. Seasonal = calendar-month profile of (log price - trend), from train weeks only (12 values per city, centred). Random = remainder. Representation: 3 coefficients per city (beta_trend, beta_seasonal, beta_random). They come from one OLS per city and h: r's h-week log change on the others' mean h-week change of trend, seasonal, random (plus intercept).
- `decomp_latent_ownseason`: same, but the seasonal regressor is r's own seasonal change (the calendar is known in advance).
- `fourier_knn` (n = 4, 8 coefficients; m = 3, 5, 10 neighbours), **lecture: dimensionality reduction with the DFT**. Each city is its first n DFT coefficients (1..n, real and imaginary parts; coefficient 0 is zero after z-normalising) of its z-normalised train log-price series. r's m nearest cities (Euclidean) give a neighbour mean h-week log change. r's prediction is intercept + beta_r x neighbour mean, fitted on train.
- `paa_knn` (8 or 16 segments; m = 3, 5, 10), **lecture: Piecewise Aggregate Approximation**. Same as `fourier_knn` with PAA segments as representation.

## Headline findings (h = 4, best variant per family by CV)
| family | conv val | conv CV mean (sd) | organic val | organic CV mean (sd) |
|---|---|---|---|---|
| ridge others' change | 0.49 | 0.69 (0.11) | 0.70 | 0.89 (0.18) |
| ridge others' level | **0.38** | **0.56** (0.11) | 0.67 | **0.68** (0.11) |
| PCA latent (k=5) | 0.56 | 0.73 (0.11) | 0.82 | 0.87 (0.04) |
| decomposition (W=8 / 26) | 0.66 | 0.79 (0.12) | 0.98 | 1.02 (0.05) |
| decomposition + own season (W=8) | 0.74 | 0.83 (0.14) | 0.99 | 1.08 (0.08) |
| Fourier neighbours (n=8, m=3) | 0.51 | 0.66 (0.07) | 0.72 | 0.82 (0.05) |
| PAA neighbours (s=16, m=3) | 0.51 | 0.66 (0.06) | 0.73 | 0.81 (0.07) |

Values are relative MAE vs naive. Naive MAE at h = 4 on validation: 0.214 USD (conventional), 0.242 USD (organic). Best model MAE: 0.081 USD (conventional, ridge level), 0.161 USD (organic, ridge level).

- **Knowing the others helps a lot, mostly for conventional.** Ridge on the others' level gets the 4-week error to 0.38x naive on validation and 0.56x in CV. This matches the earlier probe (0.36x conventional, 0.46x for the change version, 0.67x organic).
- **Plain ridge on all 41 others is the best model; no latent representation beats it on CV.** The Fourier/PAA neighbour models come next (0.66x conventional, 0.81-0.82x organic CV) using only 3 neighbours and one coefficient.
- **The decomposition representation is the weakest latent model.** It is 0.79x naive in CV for conventional and about 1.0x (no gain) for organic. Giving r its own seasonal profile makes it worse, not better. The decomposition's three beta numbers describe cities well (fig 4) but do not use r's own current state (its level gap to the others), which the level ridge does.
- **Level beats change for longer horizons.** The level ridge improves from 0.84x (h = 1) to 0.56x (h = 4) in conventional CV. The change ridge stays near 0.7x. The gap between r's price and the others' price at t+h is a mean-reversion signal.
- **Cities differ a lot (conventional, h = 4, validation).** Florida: Orlando 0.09x, Jacksonville 0.14x, Tampa 0.13x, Miami 0.18x (ridge level). Upstate NY: Albany 0.49x, Buffalo/Rochester 0.44x, Syracuse 0.36x. Pittsburgh is worse than naive for ridge (1.72x), decomposition (1.50x) and Fourier (1.36x). Ridge beats the decomposition model for 37 of 42 cities.
- **Decomposition map (fig 4).** Florida cities respond to the others' short-term moves with beta_random about 1.7-1.9. Albany, Syracuse and Buffalo have beta_trend 0.14-0.46 and beta_seasonal near or below 0: they barely follow the others' trend or season.
- **Horizon (fig 2).** Most models improve with h, because the naive error grows with h while the others' information at t+h grows with it. Exception: the change ridge and the decomposition models for organic in CV, which do not improve.

## Figures (`figures/`)
- `fig1_hero__h-4.png`: relative MAE by family, validation bars, CV mean +/- sd diamonds, both types.
- `fig2_horizon.png`: relative MAE vs h per family, validation and CV.
- `fig3_per_city.png`: per-city relative MAE, ridge level vs decomposition, conventional, h = 4.
- `fig4_decomp_loadings.png`: each city's (beta_trend, beta_random), colour = beta_seasonal and validation error.
- `fig5_lecture_decomposition_example.png`: Orlando's log price split into trend / seasonal / random next to the others' mean components.
- `fig6_examples.png`: validation, h = 4, actual vs predictions for Orlando and Pittsburgh.

Data files: `results.csv` (one row per type x h x spec, with val MAE USD, val naive MAE, val rel MAE, CV mean rel MAE, CV sd, per-fold rel MAE, parsed params), `per_city.csv` (best variant per family and type and h, val rel MAE per city), `best_by_cv.csv` (the selected variants), `decomp_loadings.csv` (fig 4 numbers). Run: `uv run python given-others/analyze.py [--set spec=...]`. Runtime about 15 s.

## Caveats
- Validation is 17 target weeks and one spike-and-crash period (prices rise to about 2.0 USD, then fall). CV folds sit in 2016-2017 and are only 13-14 weeks each. Differences of a few hundredths are not meaningful; CV sd is 0.04-0.18.
- The seasonal profile has about 2.6 train years (1.6 in the first CV fold), so each calendar-month value rests on 2-3 observations per month. This probably explains why own-season does not help.
- Selection by CV picks grid edges for several families (PCA k = 5, W = 8, n = 8, m = 3, 16 segments). Larger k or smaller m may do better; the grid was fixed as specified.
- Fourier/PAA neighbours use the whole train series to choose neighbours, so they act as a similarity-based peer selection, not as a seasonal model.
- The task information set (others known up to t+h) is not available in real forecasting. These are "given others" numbers, not forecasts.
- Prices are converted from log changes by price_t x exp(change); ridge models work directly in USD.

## Related: Peers chosen by past similarity

Similar peers' past changes barely help. In the four Florida conventional markets, ridge error went from 21.16¢ (own history) to 20.87¢ (with three similar peers' past changes), while persistence scored 16.73¢. The peers' price in the target week (this folder) is a different information set and halves the error: ridge on the others' level reaches 0.38x the naive error on validation and 0.56x in cross-validation at a 4-week horizon (conventional). Details are in [predictive-peers](predictive-peers/README.md). This uses a different setup: groups and rankings are found on 2015–2016, and forecasts are scored on 45 weekly origins in 2017 before the 3 Dec 2017 test start. Its numbers are not directly comparable with this folder's own.
