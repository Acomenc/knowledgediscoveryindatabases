# Peer gap: do price gaps between a market and its peers close?

**In plain words.** Avocado prices in different cities are tied together by trade, so a city that is suddenly much dearer than the rest tends to drift back. About half of any such gap disappears within four weeks. This lets us predict which cities will get cheaper *relative to the others* a bit better than "no change", but it barely helps to predict the actual price, because most of the error comes from the whole market moving together.

![hero](figures/fig1_hero_gap_vs_change.png)

**Definitions.** `gap = price(market) - mean price of its peers`; `normal gap` = the market's typical premium; `dev = gap - normal`. Slope = regression of the gap change over the next h weeks on `dev` (-0.5 means half closes; -1 means all). Half-life = weeks until half of a gap is gone, `h*ln(0.5)/ln(1+slope)`. Default variant: conventional, train-mean normal, peers = other 41 metros, h = 4. Split: train targets < 2017-08-06 <= validation targets < 2017-12-03; no test week is used (no target reaches it).

## Findings
1. **Gaps close, roughly half in 4 weeks.** Conventional slope -0.57 (train, corr -0.53) and -0.47 (validation, corr -0.48). One-week half-life 1.2 weeks (train), but 2.7 on validation; 4-week slope is the steadier number. By year (h=4): -0.50 (2015), -0.64 (2016), -0.52 (2017): holds every year (`by_year.csv`, fig5). Organic: -0.58 on train but only -0.21 on validation (half-life about 11.7 weeks) -- the effect mostly vanishes for organic in the validation window.
2. **Markets differ** (fig3, fig4, `half_life_by_market.csv`). Median one-week half-life 1.7 weeks conventional (Orlando, Miami, Jacksonville, Tampa under 0.5; BuffaloRochester 3.8, Chicago 3.7), 2.1 organic (NewYork 1.0 to Boston 5.1). Non-aligned markets (upstate NY, etc.) close slower: organic medians 1.7 / 2.1 / 3.9 weeks for aligned / middle / non-aligned terciles; conventional 1.3 / 1.6 / 1.8. Very fast "closing" in Florida cities partly means their gaps are short-lived noise.
3. **Normal gap: a rolling normal does not help** (fig7). Conventional validation slope -0.47 with the train mean vs -0.40 to -0.42 with roll26/roll52/roll13 (all peers); train slopes -0.56 to -0.62 either way. Rolling normals do not make validation closer to train.
4. **Peers: closer peers are slightly better on validation, not on train** (fig8). Train slope is about -0.58 to -0.63 for all peer sets. Validation (conventional, mean over normals): all -0.42, macro region -0.47, 5 most correlated -0.51; organic -0.16 / -0.19 / -0.26. So no faster closing on train, but a more stable relationship out of sample with correlated peers.
5. **Premiums and discounts close at the same speed** (fig6, `symmetry.csv`). Conventional premium -0.54 vs discount -0.55 (difference 0.01, 95% bootstrap -0.02 to 0.05); organic -0.49 vs -0.47. With a roll26 normal the discount closes slightly faster (diff 0.06, CI 0.01 to 0.10), a weak effect.
6. **Useful for relative price, marginal for full price** (fig9-fig12, `results.csv`). MAE ratio rule/naive, 4-week horizon, conventional default: relative price 0.91 rolling (CI 0.87-0.94; 0.88-0.91 across all conventional variants) and 0.93 on validation (CI 0.81-1.08, n = 17 origin weeks). Full price (naive national move + predicted gap): 0.98 rolling (CI 0.96-1.00), 1.02 on validation (CI 0.98-1.07): no reliable gain. Gains shrink with shorter horizons (h=1: about 0.99 relative, 1.03 full).

## What broke under variation
- Organic validation: slope -0.06 to -0.26, rule ratio 1.0 to 1.25 for relative price (worse than naive) in every variant; only the rolling evaluation (which mixes train and validation weeks) shows 0.90-0.95.
- Horizon 1 gives no gain; the closing is a 2-4 week effect.
- Validation is noisy: bootstrap intervals for validation ratios are wide and straddle 1.0 for most variants.

## Caveats
- The peer mean includes markets of the same hierarchy (e.g. several California cities), and a market's own noise shows up in the gap; much of the one-week closing is transient price noise.
- Macro-region mapping is derived, not given: non-negative least squares of macro-region volume on metro volumes, largest weight wins; Syracuse hand-corrected to Northeast. Plains has only one metro (StLouis), so it falls back to all peers. `top5_corr` uses correlations of weekly changes on train only.
- Small validation sample (17 weeks, overlapping 4-week targets); the rolling evaluation (origins from week 52, expanding fit using only targets known at the origin, train-mean replaced by an expanding mean) is the better evidence but mixes train and validation weeks.
- The forecast rule is gap(t) + b*dev(t) with b fitted without intercept; the peer-mean move is forecast as zero.
- Organic TotalUS is not used (metros only), so the 1.00 placeholder is irrelevant.

## Rerun
```
uv run python peer-gap/analyze.py            # ~10 s, 72 variants
uv run python peer-gap/analyze.py --set type=conventional --set horizon=4
```
Outputs: `results.csv`, `by_year.csv`, `half_life_by_market.csv`, `symmetry.csv`, `figures/` (12 PNGs; the robustness and per-variant figures only render on the full grid).
