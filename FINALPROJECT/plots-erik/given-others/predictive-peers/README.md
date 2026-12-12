# Do similar avocado markets improve forecasts?

**Conventional Florida is the presentation example.** Jacksonville, Miami–Fort Lauderdale, Orlando and Tampa each selected the other three by both level and first-difference distance. Their weekly price changes had a mean same-week correlation of **0.988** in 2015–2016 and **0.979** during the 2017 evaluation target weeks. Yet the three neighbors lowered own-history ridge error by only **0.29¢**, and carrying the current price forward beat both ridge forecasts.

| Conventional Florida forecast | MAE across weeks 1–4 | Early gain vs persistence | Late gain vs persistence |
|---|---:|---:|---:|
| Carry the current price forward | 16.73¢ | 0.00¢ | 0.00¢ |
| Ridge with own history | 21.16¢ | −1.86¢ | −7.11¢ |
| Ridge with three nearest peers | 20.87¢ | −1.85¢ | −6.53¢ |
| Ridge with three control peers | 21.06¢ | −1.28¢ | −7.51¢ |

Same-week correlation shows how often prices moved together when both changes were observed. At forecast time, the future peer changes were unavailable. At one week in Florida, the three nearest peers gave **17.85¢ MAE** versus **12.01¢** for persistence.

## Across the 42 markets

MAE in cents per forecast. H1–H4 refer to one through four weeks after the origin. Positive early and late gains mean lower MAE than persistence.

| Type | Forecast | All | H1 | H2 | H3 | H4 | Early gain | Late gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Conventional | Persistence | 14.11 | 10.12 | 13.27 | 15.32 | 17.74 | 0.00 | 0.00 |
| Conventional | Own history | 14.96 | 11.23 | 13.94 | 16.26 | 18.39 | +0.18 | −1.91 |
| Conventional | Levels, 1 peer | 14.97 | 11.29 | 14.01 | 16.23 | 18.34 | +0.08 | −1.84 |
| Conventional | Levels, 3 peers | 14.93 | 11.26 | 13.94 | 16.23 | 18.30 | +0.13 | −1.81 |
| Conventional | Differences, 1 peer | 14.95 | 11.23 | 13.95 | 16.21 | 18.41 | +0.11 | −1.83 |
| Conventional | Differences, 3 peers | 14.98 | 11.23 | 13.97 | 16.26 | 18.45 | +0.06 | −1.84 |
| Conventional | Control, 1 peer | 14.83 | 11.18 | 13.80 | 16.14 | 18.19 | +0.28 | −1.76 |
| Conventional | Control, 3 peers | 14.82 | 11.17 | 13.84 | 16.01 | 18.25 | +0.33 | −1.79 |
| Organic | Persistence | 21.62 | 15.93 | 20.04 | 23.82 | 26.70 | 0.00 | 0.00 |
| Organic | Own history | 22.78 | 17.82 | 22.07 | 24.61 | 26.64 | +0.64 | −3.04 |
| Organic | Levels, 1 peer | 23.14 | 18.19 | 22.53 | 25.00 | 26.84 | +0.24 | −3.35 |
| Organic | Levels, 3 peers | 22.99 | 18.06 | 22.27 | 24.86 | 26.75 | +0.39 | −3.19 |
| Organic | Differences, 1 peer | 23.12 | 18.13 | 22.42 | 25.06 | 26.87 | +0.19 | −3.27 |
| Organic | Differences, 3 peers | 23.20 | 18.27 | 22.60 | 25.06 | 26.87 | +0.32 | −3.57 |
| Organic | Control, 1 peer | 23.04 | 18.14 | 22.44 | 24.90 | 26.67 | +0.22 | −3.12 |
| Organic | Control, 3 peers | 23.13 | 18.06 | 22.45 | 25.05 | 26.97 | +0.14 | −3.24 |

Outside Florida, conventional three-peer difference ridge scored **14.36¢** versus **14.30¢** for own history, **14.16¢** for its control and **13.84¢** for persistence. Across all organic markets, every peer variant raised error relative to own history. Within organic Florida, own-history ridge beat persistence (**28.10¢** vs **29.85¢**) and adding the closest difference peer cut MAE another **0.15¢**. That peer variant still trailed persistence in the late period. [Full error breakdown](errors.tsv) · [Peer identities and correlations](peers.tsv)

## Design and reproduction

- **Calendar.** The 169-week source calendar puts the notebook test boundary at index 152, December 3, 2017. Fit ranks and coefficients through December 25, 2016, using 96 common training origins per fit with all four targets within the cutoff. Score every eligible weekly origin from December 25, 2016 through October 29, 2017. Targets cover January 1 through November 26, 2017. The first 23 origins run through May 28 and the final 22 start June 4. These periods are defined by origin, so their target dates overlap.
- **Counts.** Per model and type, 45 origins × 42 markets × 4 horizons gives 7,560 forecasts (3,864 early and 3,696 late), including 720 Florida and 6,840 other-market forecasts. Each market–origin–horizon has equal weight. The 42 local labels match the neighbor inventory. The script audits pre-test completeness and deduplicates by rejecting duplicate observations. Final test dates supply calendar metadata only. Neighbor inventory (dropped sensitivity check)
- **Ranking.** Rank the other cities of the same type by RMS distance of aligned unscaled prices (104 weeks) or week-to-week changes (103 values), with alphabetical tie breaks. Keep one or three. The deterministic control excludes the ten nearest by either measure and orders eligible cities by the SHA-256 digest of the target and candidate labels. The one-peer control is nested within the three-peer control, as are the nearest variants. The control checks the value of the selection rule against a fixed alternative pool.
- **Forecasts.** Fit a separate direct ridge per market, type and horizon to predict the price difference from the origin. Own-history predictors are the origin price and the four latest weekly changes, including the change ending at the origin. Each peer variant adds the same four lags of equal-weight mean peer changes. The fixed four-lag window, per-fit training standardization and ridge penalty of 10 are shared design choices. Keep all fitted parameters fixed in evaluation and update inputs at each origin. Persistence predicts the origin price at every horizon.
- **Limitations and lecture connection.** The analysis assumes that same-date prices are available by each weekly origin. The overlapping forecasts and related markets make errors dependent. There is one evaluation interval and one fixed control assignment. The findings concern these price-only models and do not establish which mechanisms drive Florida's shared movements. This pairs the aligned distance and first-difference representations of *DM on TS* with the notebook’s full-target window rule and a persistence baseline. Course anchors · [Forecasting notebook](../../../forecasting_algorithms_features.ipynb)

Run from `plots-erik/` with Python 3 and NumPy. Omit the option to regenerate just the two TSVs. The optional CSV contains 120,960 forecasts, with actual and predicted prices in dollars.

```sh
uv run python given-others/predictive-peers/analyze.py --predictions /tmp/avocado-predictions.csv
```
