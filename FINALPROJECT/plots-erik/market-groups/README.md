# Market groups: which city markets move as groups, and do the groups persist?

Weekly price changes pick out two stable quartets. Both held in 2015 and in 2016.

## Findings

- **Florida conventional quartet: Jacksonville, Miami–Fort Lauderdale, Orlando, Tampa.** The four form the same group in both years at every hierarchy cut. Mean pairwise RMS difference in weekly changes is $0.037 (2015) and $0.043 (2016). The 37-market group at three clusters has $0.130 and $0.139. On 2016-12-04 the Orlando price fell $0.49.
- **Northwest organic quartet: Boise, Portland, Seattle, Spokane.** The four form the same group at cuts three to six. Their group spreads ($0.197 and $0.270) are close to those of the large groups ($0.209 and $0.277). What stands out is price correlation, not dollar spread.
- **The groups survive their largest moves.** Both quartets stay intact at cuts three to six after removing their five largest shared price moves. Florida keeps mean price-change correlations of 0.990 and 0.980 in the two years.
- **Equal yearly means can hide different timing.** Orlando and Seattle both averaged about $1.13 (conventional, 2015). Their weekly changes differ by 24.7¢ RMS in 2015 and 22.6¢ in 2016. Orlando and Jacksonville differ by only 2.9¢ and 3.6¢.

![Orlando compared with Jacksonville and Seattle: weekly prices and changes](similarity-example/comparison.svg)

## Subfolders

- [clusters](clusters/README.md): average-linkage groups in 2015 and 2016, four price representations.
- [regional-groups](regional-groups/README.md): do the two quartets survive shock-week removal, and how do they compare with other quartets.
- [similarity-example](similarity-example/README.md): the Orlando–Jacksonville–Seattle example and its SVG figure.

Run each with `uv run python market-groups/<subfolder>/analyze.py` from `plots-erik/`.

## Caveat

These analyses describe 2015–2016, the discovery years. They do not use the train/validation split used elsewhere in `plots-erik`. They show that markets move together. They do not show a forecasting benefit.
