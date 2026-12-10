# When filtering avocado prices helps and when it lags

The 3-week median and exponential smoothing with the 0.50 weight won within their families in 2015–2016, then both lost to the last observed price on average in the 2017 evaluation. The median reduced one-week error sharply after jumps that reversed and increased it after jumps that persisted. The lighter 0.75 smoother improved overall MAE by just **0.10¢ conventional** and **0.32¢ organic**. Its gains came from the early evaluation period and reversed late.

## Forecast accuracy

Mean absolute error in cents per avocado. Bold marks the parameter choices made using 2015–2016. All seven configurations are in [errors.tsv](errors.tsv).

| Type | Forecast | All | 1 week | 2 weeks | 3 weeks | 4 weeks |
|---|---|---:|---:|---:|---:|---:|
| Conventional | Last price | 14.11 | 10.12 | 13.27 | 15.32 | 17.74 |
| Conventional | **Median, 3 weeks** | 15.29 | 11.72 | 14.30 | 16.61 | 18.51 |
| Conventional | **Exp. smoothing, 0.50** | 14.40 | 10.73 | 13.55 | 15.63 | 17.67 |
| Conventional | Exp. smoothing, 0.75 | 14.01 | 10.09 | 13.13 | 15.28 | 17.53 |
| Organic | Last price | 21.62 | 15.93 | 20.04 | 23.82 | 26.70 |
| Organic | **Median, 3 weeks** | 23.32 | 18.12 | 21.83 | 25.41 | 27.90 |
| Organic | **Exp. smoothing, 0.50** | 21.79 | 16.36 | 20.36 | 23.90 | 26.56 |
| Organic | Exp. smoothing, 0.75 | 21.31 | 15.62 | 19.73 | 23.48 | 26.39 |

Across horizons, gain is persistence MAE minus model MAE in cents. Early and late are splits by forecast origin. Volatility is the mean absolute value of the last eight weekly price changes through that origin. The median training volatility sets the low/high cutoff for each type.

| Type | Forecast | Early gain | Late gain | Low volatility gain | High volatility gain |
|---|---|---:|---:|---:|---:|
| Conventional | Median, 3 weeks | −0.11 | −2.29 | −0.73 | −1.45 |
| Conventional | Exp. smoothing, 0.50 | +0.45 | −1.06 | −0.19 | −0.34 |
| Conventional | Exp. smoothing, 0.75 | +0.45 | −0.26 | +0.03 | +0.15 |
| Organic | Median, 3 weeks | −0.49 | −2.95 | −1.73 | −1.67 |
| Organic | Exp. smoothing, 0.50 | +1.11 | −1.51 | −0.85 | +0.22 |
| Organic | Exp. smoothing, 0.75 | +0.89 | −0.28 | −0.18 | +0.60 |

For high-volatility organic prices, the 0.50 smoother went from **−0.21¢ at one week** to **+0.61¢ at four weeks**. It lost at every horizon in low-volatility organic prices. Conventional evidence for filtering by volatility was weaker. The table file reports gains for each horizon within every period and volatility group.

## What happened after large jumps

At origins with an absolute week-over-week jump at least as large as the training 90th percentile (22¢ conventional and 35¢ organic), classify the move relative to the price just before the jump. A reversal retains at most 25% of the signed jump one week later. A sustained move retains at least half the jump at each of the next three weeks. Other outcomes are omitted from this diagnostic.

| Type | Jump outcome | Market-origins | Last-price 1-week MAE | 3-week median MAE | 0.50 smoothing MAE |
|---|---|---:|---:|---:|---:|
| Conventional | Reversal | 54 | 33.48¢ | 14.65¢ | 19.76¢ |
| Conventional | Sustained | 100 | 9.10¢ | 28.93¢ | 20.02¢ |
| Organic | Reversal | 67 | 52.79¢ | 23.48¢ | 29.29¢ |
| Organic | Sustained | 108 | 14.73¢ | 41.05¢ | 29.67¢ |

![Conventional avocado prices and three flat forecasts from the Albany and Detroit origins](turning-points.png)

The plot uses the lower middle conventional case in each group after sorting by absolute jump size, origin date and market name. The gray line is the forecast origin and shading marks the forecast window. In Albany, the median's one-week error was 9¢ versus 39¢ for persistence. The price rebounded the following week. In Detroit, persistence's one-week error was 28¢ versus 59¢ for the median, which carried the older, higher price forward. The jump labels require future prices and serve only to explain forecast errors after the fact. This illustrates the course connection between contextual outliers and time-series aggregation. A local filter can mute a short-lived observation and also delay a forecast's response to a genuine level change.

## Design and reproduction

- **Models.** The grid uses persistence, trailing medians over 3, 5 and 8 weeks, and simple exponential smoothing with current-price weights 0.25, 0.50 and 0.75. Every forecast is flat over horizons 1–4. Exponential smoothing starts at the first observed price and updates through the origin. Both types selected the same width and weight by minimizing pooled four-horizon training MAE within each family. Training origins ran from 2015-03-01 to 2016-11-27, with all targets through 2016-12-25. This gives 92 origins and 15,456 errors per model and type in training. In evaluation the weights stay fixed and the level updates as each new price arrives.
- **Calendar.** The neighbor inventory's 42 local markets (dropped sensitivity check) are complete in both types. All models use every origin from 2016-12-25 through 2017-10-29, covering targets from 2017-01-01 through 2017-11-26. The [notebook](../../../forecasting_algorithms_features.ipynb) boundary is calendar index 152, 2017-12-03. Prices on and after it are excluded before processing. There are 45 origins, 1,890 errors per horizon and 7,560 across horizons per type and model. Early ends 2017-05-28 (966 market-origins per type) and late starts 2017-06-04 (924). At cutoffs of 7.50¢ conventional and 11.25¢ organic, low/high volatility counts are 716/1,174 and 688/1,202 market-origins respectively.
- **Limits.** One evaluation window, overlapping targets and related local markets limit generalization. Scores weight each market, origin and horizon equally. The period and volatility splits are descriptive and can overlap. The grid comparisons establish neither statistical reliability nor performance on the reserved test.

Run from `plots-erik/`. The table and optional dollar panel require only Python 3.10+. The plot flag requires Matplotlib 3.7+.

```sh
uv run python smoothing-regimes/filter/analyze.py
uv run python smoothing-regimes/filter/analyze.py --plot --predictions /tmp/avocado-predictions.csv
```

The panel has 105,840 rows with `origin,target_date,market,type,horizon,actual,model,prediction`. The compact error table is included here.
