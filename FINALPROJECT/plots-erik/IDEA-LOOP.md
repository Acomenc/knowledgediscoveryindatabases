# Idea loop — generating questions by varying the question

The topic folders vary the *analysis* of a fixed question (a multiverse /
specification-curve analysis). This file varies the *question*: take a finding,
apply one operator from the table below, probe the resulting idea cheaply, and
either keep it (it becomes a topic folder, and its findings become new rows) or
cut it with the reason recorded.

Selection rule: keep only ideas whose result can be said in one plain sentence
and shown in one plot, using a model a classmate can explain.

## Operators

| Operator | Mutation |
|---|---|
| Role swap | target ↔ feature ↔ grouping ↔ filter (price, volume, region, time, size) |
| Unit | market-week → market → week → market pair → shock → organic–conventional pair |
| Invert | "who/what" → "when/why not"; best model → when the baseline wins |
| Lens | economics (law of one price, elasticity), finance (mean reversion, beta), networks, signal processing |
| Stakeholder → metric | retailer (direction), importer (where it's cheap), consumer (when to buy), grader (course concepts) |
| Representation | levels → changes → symbols (SAX) → patterns → network |
| Control | real vs simulated data with known structure vs shuffled data |
| Provenance | is it the avocado market or the way the data was collected? |
| Combine | feed one finding into another analysis |

## Round 1

Inputs: findings of `weekly-changes`, `alignment`, `trend-feature`,
`latent-region`, `size-mix`. Probes: [probes/round1_probe_a.py](probes/round1_probe_a.py),
[probes/round1_probe_b.py](probes/round1_probe_b.py). Metros, train period
unless stated; validation = Aug–Nov 2017.

| # | Source finding → operator | Candidate | Probe result | Verdict |
|---|---|---|---|---|
| 1 | "Models ≈ naive" → lens: finance | Weekly changes mean-revert, so smoothing beats last price | Lag-1 autocorrelation of weekly changes −0.28 (negative in 42/42 conventional metros). Mean of last 3 weeks beats naive by 4–10 % in calm half-years but loses 5–9 % in trending ones; validation is the strongest trend | **Keep** → [smoothing-regimes](smoothing-regimes/README.md). Result: mostly negative. Reversal is universal (42/42 conventional, 40/42 organic), but averaging wins overall in only 13/42 conventional metros. Drift never wins (1.3–2.2× naive). No trend-strength switching rule beat naive on validation in any of 144 variants, because strong recent moves are often spikes that reverse. Stopped |
| 2 | "Upstate NY is its own market" → lens: economics | Price gaps to peers close (law of one price) | About half of a market's gap to its peers closes within 4 weeks (slope −0.57 train, −0.45 validation, conventional); half-life 1–2 weeks | **Keep** → [peer-gap](peer-gap/README.md). Result: holds every year for conventional (−0.50 / −0.64 / −0.52), and premiums and discounts close equally fast. It predicts *relative* price: MAE 0.91× naive rolling (CI 0.87–0.94). It does not predict the full price (0.98 rolling, 1.02 validation). Organic breaks on validation (slope −0.21) |
| 3 | "Trend not predictable" → stakeholder: retailer | Classify "rise > 5 % in 4 weeks" | Validation AUC 0.52 conventional, 0.61 organic | **Cut**: near chance; the magnitude problem doesn't become easier as a direction problem |
| 4 | "Upstate NY is its own market" → provenance | Data artefact (stale or repeated prices)? | Repeated-price weeks 2–7 %, same as Charlotte; Albany is simply volatile (weekly sd 0.20 vs 0.12 USD) | **Cut**: no artefact found |
| 5 | "Organic aligns less" → unit: organic–conventional pair | Organic premium as a shock absorber | Premium 54 % → 42 % → 33 % (2015–17). Organic moves 0.15 USD per 1 USD conventional move; 8-week conventional change vs premium change r = −0.48. Organic cheaper in 12 % of market-weeks in 2017 | **Keep** → [organic-premium](organic-premium/README.md) ([probe](probes/round1_probe_c.py)). Result: the premium fell mainly because conventional rose (+19 vs +4 log points, 2015→2017; it fell in 35/42 markets). Organic isn't sticky week to week but passes through only 0.56 USD per 1 USD over 8 weeks. The forecast rule wasn't useful (−9 % to +5 % vs naive), so that direction stopped early |

Open candidates not yet probed: predict the national series and each market as
its share of that move (role swap); find when naive is beaten (invert); motifs of
up/down symbols before big moves (representation); simulated-data control run
(control); size mix as region descriptor (combine).

### Round 1 conclusion

Two short, plain findings survive, and both are easy to tell:

1. **You can predict which cities get cheaper relative to the rest, but not
   where the whole market goes.** Relative gaps close by about half within 4
   weeks, every year. The national move is what defeats every forecast.
2. **The validation period is a single spike and crash.** Weekly wobble makes
   averaging win in calm periods, but late 2017 is the strongest trend in the
   data. Every smoothing model, and the team's Ridge and RF, lose to naive
   there.

Interesting but not useful for forecasting: the organic premium shrank from 54 %
to 33 % because conventional rose, and it absorbs conventional spikes.

Seeds for round 2: forecast the national series alone (the part that defeats
everything; is anything predictable at 4 weeks, e.g. seasonality?). Combine
national naive with a relative-gap model as a two-part forecast and present the
error split "national vs relative". Run a simulated-data control to show that the
pipeline can beat naive when structure exists.

## Round 2

Inputs: round 1 conclusion. Probe: [probes/round2_probe.py](probes/round2_probe.py).
National = median of the 42 metro prices.

| # | Source finding → operator | Candidate | Probe result | Verdict |
|---|---|---|---|---|
| 6 | "National move defeats every forecast" → role swap | Forecast the national series alone (naive, mean-3, last year's move) | Nothing beats naive at 4 weeks. The same calendar week's move barely repeats across years (r 0.10 / 0.17 conventional, ≈ 0 organic); seasonal forecast 1.18× naive on validation | **Cut** as a model; kept as one figure in forecast-limits |
| 7 | "Weekly wobble reverses" → change scale | Are prices a random walk at all? Variance ratio | 13-week variance ratio 0.31 (random walk = 1): prices are pulled back over months, not only weeks | **Keep** as description → [forecast-limits](forecast-limits/README.md). Result: a metro moves about 56 % as far as a random walk over a quarter, but the national mean is close to a random walk (0.63), so the pull-back is local |
| 8 | #7 → stakeholder: forecaster | Pull the forecast toward the rolling 13/26/52-week mean | 0.98–1.13× naive on train, 0.99–1.09× on validation: the anchor itself moves | **Cut**: not exploitable |
| 9 | "Local part predictable, national not" → combine | Two-part forecast (national naive + local gap rule) with an error budget | National ≈ half of conventional 4-week change variance, local dominates for organic | **Keep** → [forecast-limits](forecast-limits/README.md). Result: the national swing is 45 % of conventional naive squared error (58 % on validation), robust across definitions (45–56 %). The local rule removes 17 % (train) / 9 % (validation) of squared error, but MAE stays 0.98 rolling / 1.02 validation: it fixes the big gaps and adds small errors. Organic is 87 % local, and the rule fails out of sample (118 %) |
| 10 | "Models ≈ naive" → control | Same pipeline on simulated panels (random walk, reverting, seasonal, common factor) | Same pipeline, same split, 5 seeds | **Keep** → [simulated-control](simulated-control/README.md). Result: the pipeline beats naive whenever structure exists (reverting 0.78–0.79, seasonal 0.83–0.91, common factor 0.85–0.97) and not on a random walk (1.00–1.04) or on real prices (1.02–1.10). Real data is closest to the random walk |

### Round 2 conclusion

The "no better than naive" result is a property of the data, not a broken
pipeline: the same models beat naive by 10–20 % on any simulated series with
structure, and real avocado prices behave closest to a random walk. About half of
the conventional forecast error is the national swing, which has no repeatable
seasonality; the local part is pulled back and partly predictable, but too small
to move full-price MAE.

Report storyline: *(1)* cities' prices = national swing + local gap;
*(2)* local gaps close (law of one price), the national swing is a near random
walk; *(3)* hence no model beats naive on full prices — shown to be a data
property by the simulated control; *(4)* side findings: organic premium as shock
absorber, size mix as market fingerprint (Simpson's paradox), upstate NY as its
own market.

## Round 3

Inputs: the user's ideas from the review session (10 Dec 2026). Probes:
[probes/round3_nowcast_levels.py](probes/round3_nowcast_levels.py),
[probes/round3_given_others.py](probes/round3_given_others.py),
[probes/round3_organic_flag.py](probes/round3_organic_flag.py),
[probes/round3_plu_given_others.py](probes/round3_plu_given_others.py).
Metros, train fit, validation = Aug–Nov 2017.

| # | Source finding → operator | Candidate | Probe result | Verdict |
|---|---|---|---|---|
| 11 | "Latent region representation" → role swap (other regions as input) | Reconstruct a city's price in a week from the other 41 cities' same-week prices; low-rank latent model vs ridge | Log levels: ridge on the others 8.7 ¢ vs own last week 10.2 ¢ (conventional); low-rank k=3 worse (12.7 ¢). Organic: own last week wins (11.5 ¢ vs 17.3 ¢). Florida 0.35–0.55× naive, upstate NY / Pittsburgh / San Francisco 2–3× | Superseded by #12 (levels suffer from the 2017 level shift) |
| 12 | #11 → setting fixed by the user: the other cities' prices for the target week are **already known** | Predict a city at t+h from its own price up to t and the others up to t+h | h=4 conventional: 0.36× naive (others' level), 0.46× (others' change); organic 0.68× / 0.67×. Beats naive in 41/42 conventional cities | **Keep** → [given-others](given-others/README.md). Ridge on all others wins in CV (0.56× conv, 0.68× org). Lecture representations: Fourier / PAA neighbours (3 cities) 0.66× conv; trend+seasonal+random decomposition latent 0.79× conv, ≈1.0× organic (seasonal profile from 2–3 obs per month). Decomposition betas give an interpretable map: Florida amplifies short-term moves (1.7–1.9), upstate NY barely follows the trend |
| 13 | "Organic as a binary variable" → representation | Pool both types with an organic flag (± interactions), or add same city's other-type prices | All variants within ±0.04 of separate models, none beats naive (Ridge 1.04–1.08 conv / 1.14–1.21 org; RF 1.01–1.04 / 1.15–1.16). Team notebook: type one-hot 0.1699 → 0.1701 USD | **Cut**. Decision: keep type as a split, not a flag (the flag only shifts the mean change; differing dynamics need a separate model anyway) |
| 14 | #12 → unit: PLU instead of region | Rebuild a PLU's volume series from other PLUs / other cities / latent factors (no per-PLU price exists; TotalVolume excluded because it sums the PLUs) | Same city other PLUs: 0.99× naive. Same PLU other cities: 0.92× (small 0.78×, large 0.75×, xlarge none). Latent over all 126 cells 0.95–0.97×. Own price change adds 2–8 %. Organic: nothing helps | **Cut** as a folder; kept as a finding: prices are a national signal, volumes a local one |

### Round 3 conclusion

Given the other cities' prices for the target weeks, a city's 4-week price error
falls to about half of naive (conventional 0.56×, organic 0.68× in CV), because
the national swing is then known. Compressing cities into latent factors does not
beat using all cities directly; the lecture decomposition predicts worst but gives
the most readable city map. Volumes do not share this structure.

## Decisions from the review session (10 Dec 2026)

- **Report is written around data and findings, not procedure.** This loop is an internal working file; the report does not describe rounds or operators.
- **Goal framing: Stage 1 goal kept as a target** ("forecast the average weekly price about 4 weeks ahead"), option A. Not reframed as a question.
- **Report sections follow the course's KDD steps** (domain/goal → data understanding → preprocessing → data mining → evaluation → interpretation → limitations), each step shown with figures ([report-figures](report-figures/README.md)). Sections need not all serve the storyline.
- **Avocado type stays a split** (separate series), not a pooled binary feature (#13).
- **Deadline correction:** report emailed before the presentation on 21 Dec 2026, 15:00 (project description), not 14 Dec.
- **Open, not decided:** extra goals beyond forecasting (clustering markets; what moves with price); whether to build cold-start reconstruction (a city with no price history, embedded from volume / size mix).
- **Open checks for the team:** price outliers are kept (P2 states this; the team only filtered volume); final test run (`RUN_TEST = False` in the team notebook).
