# Forecasting local avocado prices one to four weeks ahead

**Use persistence and the 52-week repeat for the presentation contrast.** Always predicting the last observed price averaged **14.11¢** error for conventional and **21.62¢** for organic. Replaying the price from 52 weeks before each target averaged **27.83¢** and **39.88¢**. Persistence beat the annual repeat at every horizon for both types. Its advantage narrowed with forecast distance, from 17.64¢ to 10.12¢ for conventional and from 23.62¢ to 13.53¢ for organic.

## Mean absolute error in cents per avocado

| Type | Forecast | All | Week 1 | Week 2 | Week 3 | Week 4 |
|---|---|---:|---:|---:|---:|---:|
| Conventional | Persistence | **14.11** | **10.12** | **13.27** | **15.32** | **17.74** |
| Conventional | 52-week repeat | 27.83 | 27.76 | 27.80 | 27.88 | 27.86 |
| Conventional | Trailing 4-week mean | 15.47 | 12.09 | 14.62 | 16.68 | 18.49 |
| Conventional | Trailing 8-week mean | 17.32 | 14.49 | 16.47 | 18.33 | 19.99 |
| Conventional | Pooled direct ridge | 14.53 | 10.93 | 13.54 | 15.89 | 17.78 |
| Organic | Persistence | **21.62** | **15.93** | **20.04** | **23.82** | 26.70 |
| Organic | 52-week repeat | 39.88 | 39.55 | 39.76 | 39.98 | 40.23 |
| Organic | Trailing 4-week mean | 23.67 | 18.59 | 22.37 | 25.57 | 28.14 |
| Organic | Trailing 8-week mean | 26.68 | 23.06 | 25.63 | 28.02 | 30.01 |
| Organic | Pooled direct ridge | 22.05 | 16.83 | 21.30 | 24.02 | **26.03** |

## When the ranking reverses

Gain is persistence MAE minus the model's MAE, in cents averaged over all four horizons. Split the origin calendar at its midpoint. Persistence itself moved from 13.47¢ to 14.73¢ for conventional and from 22.75¢ to 20.55¢ for organic.

| Forecast | Conventional early | Conventional late | Organic early | Organic late |
|---|---:|---:|---:|---:|
| 52-week repeat | −13.93 | −13.51 | −11.67 | −24.56 |
| Trailing 4-week mean | −0.22 | −2.45 | −0.16 | −3.85 |
| Trailing 8-week mean | −2.24 | −4.14 | −2.74 | −7.27 |
| Pooled direct ridge | −0.11 | −0.72 | +0.60 | −1.40 |

- **Annual repeat occasionally wins.** Averaging all markets and horizons within an origin, it beat persistence on 6 of 45 conventional and 3 of 45 organic origins. On October 15, conventional error was 21.64¢ for the repeat and 28.47¢ for persistence. The organic repeat's largest win was July 9, at 34.64¢ versus 38.34¢.
- **Ridge's aggregate win was confined to early organic.** Across both periods, ridge gained 0.67¢ on organic week 4, with gains of 1.35¢ early and 0.02¢ late. At shorter organic horizons its full-calendar MAE was higher. The trailing 4-week mean also won selected early horizons, including week 4 in both types (+0.28¢ conventional and +0.41¢ organic), then lost those horizons late.
- **The seasonal result agrees with the discovery experiment.** Only 1 conventional and 4 organic local markets had both a year-aligned correlation of at least 0.50 and detrended four-week peaks within four weeks in 2015–2016. An annual repeat assumes a recurring price level as well as recurring timing. The 2017 forecast errors show the cost of that stronger assumption for these horizons. [Seasonal recurrence](../../forecast-limits/seasonality-recurrence/README.md)

## One forecast to show on a slide

For each conventional market and origin, compute the four-week MAE of the annual repeat minus that of persistence. Sort the 1,890 cases by that gap, then by market and origin date. Take the lower median case, which is **Sacramento on September 24, 2017**. The resulting 10.50¢ gap is typical by the selection rule. This example was selected from scored cases. Prices are dollars.

| Target | Observed | Persistence | 52-week repeat |
|---|---:|---:|---:|
| Oct 1 | 1.74 | 1.70 | 1.35 |
| Oct 8 | 1.66 | 1.70 | 1.49 |
| Oct 15 | 1.68 | 1.70 | 1.61 |
| Oct 22 | 1.58 | 1.70 | 1.59 |
| **MAE in cents** | | **5.50** | **16.00** |

Persistence was closer for the first three targets. The annual repeat was closer in week 4. In this same example the 4- and 8-week means had MAEs of 4.625¢ and 4.50¢, respectively.

## Calendar, models and reproduction

- The 42 complete local markets match the neighbor experiment (dropped sensitivity check). Every model uses the same 45 Sunday origins from 2016-12-25 through 2017-10-29. Early includes 22 origins through 2017-05-21 and late includes 23 from 2017-05-28. All four targets per origin fall between 2017-01-01 and 2017-11-26. With 169 Sundays, the notebook's test boundary is zero-based index 152, **2017-12-03**. Test prices are excluded. Each type contributes 1,890 errors per horizon and 7,560 across horizons per model, split into 3,696 early and 3,864 late.
- Model specifications use the 2015–2016 discovery scope. Persistence uses the origin price. Trailing means include the origin and use the same mean for all horizons. The annual repeat uses the observed price 52 weeks before each target. Ridge pools the 42 markets within each type and fits a separate regression for each horizon on the change from the origin to that horizon. It uses five features, the current price and its changes relative to 1, 2, 4 and 8 weeks earlier. Fit feature means and population standard deviations on training windows. Minimize mean squared change error plus 0.01 times the squared norm of the standardized-feature coefficients, with an unpenalized intercept. The penalty and lags are fixed choices. The training sample has 92 origins per market (3,864 windows per type), all with four targets through 2016-12-25. Freeze the fit through evaluation and add the predicted change to the origin price.
- Rolling origins share target weeks, markets can move together, and the calendar covers part of one evaluation year. MAE weights the matched market–origin–horizon forecasts equally. The rankings are descriptive, with publication timing approximated by taking all origin-week observations as available at that origin. The calendar alignment follows *Preparing time series data*. The recurrence check follows *DM on TS* and the forecast comparison asks whether that pattern improves predictions on later dates. Lecture anchors
- Run `uv run python smoothing-regimes/baselines/analyze.py` with NumPy to regenerate [errors.csv](errors.csv). The table includes per-horizon period gains and counts of origins beating or losing to persistence. Add `--predictions /tmp/avocado-predictions.csv` to write the 75,600-row panel in dollars. Verified the market labels against the neighbor inventory, reconciled forecast dates, counts and summary errors from the exported panel, and independently reproduced all five forecasts, including ridge via an augmented least-squares fit.
