# Do avocado market clusters persist across years?

**Standardized price trajectories showed little year-to-year agreement at any cut.** Raw conventional prices retained a low-price group, and weekly changes retained a four-market Florida group for conventional avocados and a four-market Northwest group for organic. The weekly-change partitions still put most markets in one group, so the repeatable result is a few small groups with shared movements.

## Scope and method

- [avocado.csv](../../../avocado.csv) supplies 52 Sunday prices in each of 2015 and 2016 for each of 42 city or metro markets per type. The scope excludes `California`, `GreatLakes`, `Midsouth`, `Northeast`, `NorthernNewEngland`, `Plains`, `SouthCarolina`, `SouthCentral`, `Southeast`, `TotalUS`, `West` and `WestTexNewMexico` as geographic aggregates. The included grids had no gaps or duplicate market–type–date keys. The full Sunday date audit found three missing observations, all in organic `WestTexNewMexico` (2015-12-06, 2017-06-18 and 2017-06-25). All price calculations use 2015–2016 only.
- Fit average-linkage hierarchical clustering independently for each year and type. Each market is a vector of prices on a common weekly calendar within that year. Use raw price, price minus that market's annual mean, price standardized by its annual mean and population standard deviation, or sequential price changes within the year (51). Distance is Euclidean divided by the square root of the number of weeks, giving root mean square (RMS) differences. Average linkage merges the two groups with the smallest mean pairwise distance. Cut each tree into two through six groups.
- Compare the two years' memberships on the same markets using the adjusted Rand index (ARI). An ARI of 1 means identical memberships, and 0 is the expected agreement under random reassignment with fixed group sizes. Within each year, silhouette measures cohesion against the nearest other group. Both are descriptive checks across two historical years.

## Year-to-year agreement

| Type | Representation | 2 groups | 3 groups | 4 groups | 5 groups | 6 groups |
|---|---|---:|---:|---:|---:|---:|
| Conventional | Raw | −0.041 | 0.389 | 0.421 | 0.430 | 0.489 |
| Conventional | Centered | −0.032 | 0.358 | 0.524 | 0.713 | 0.536 |
| Conventional | Standardized | −0.035 | 0.019 | −0.010 | 0.025 | 0.024 |
| Conventional | Weekly change | 1.000 | 0.756 | 0.789 | 0.813 | 0.830 |
| Organic | Raw | 0.493 | 0.096 | 0.168 | 0.365 | 0.265 |
| Organic | Centered | −0.024 | 0.347 | 0.702 | 0.635 | 0.405 |
| Organic | Standardized | 0.142 | 0.084 | 0.152 | 0.140 | 0.118 |
| Organic | Weekly change | −0.036 | 0.756 | 0.687 | 0.703 | 0.495 |

- **Levels explain much of the raw conventional cut.** At three groups, clustering on annual means alone agrees with the raw weekly partition at ARI 0.919 in 2015 and 0.750 in 2016. Dallas–Fort Worth, Houston and Phoenix–Tucson form the same low-price group both years, with market-year means of \$0.66–0.79 and \$0.72–0.83, respectively. Their medoids are Dallas–Fort Worth and Houston. Organic raw membership drops from ARI 0.493 at two groups to 0.096 at three.
- **Centering retains amplitude.** Conventional centered prices reach ARI 0.713 at five groups, but both years have a 38-market group and four singletons, three of which recur. Silhouettes are 0.179 and 0.153. Scaling the centered trajectories by their own volatility gives ARI near zero for conventional and at most 0.152 for organic. Across both years and all standardized cuts, silhouette ranges from 0.125 to 0.329.
- **Weekly changes identify repeatable local groups.** Jacksonville, Miami–Fort Lauderdale, Orlando and Tampa form the same conventional group in both years at every cut. Orlando is the medoid in both years. Their mean pairwise RMS differences are \$0.037 and \$0.043, versus \$0.130 and \$0.139 in the 37-market groups at three clusters. On 2016-12-04 the Orlando price fell \$0.49, with the middle half of the four market changes between −\$0.495 and −\$0.485. Boise, Portland, Seattle and Spokane form the same organic group at cuts three through six. Spokane and Portland are the medoids, and their group spreads of \$0.197 and \$0.270 are close to \$0.209 and \$0.277 in the corresponding large groups. A follow-up removed shock weeks and compared both quartets with disjoint four-market groups. [Regional group robustness](../regional-groups/README.md) These results cover observed price movements in two years and establish no forecasting benefit.

The lecture connections are calendar alignment and normalization in time-series mining, and distance choice, average linkage, and interpretation at several cuts in hierarchical clustering. [DM on TS](https://docs.eriks0.com/organizations/org_xpqtx43648qc00irdhsy6zr0/documents/doc_wlwkylwy1jhdo2uxbmtxz5dx) · [KDD Clustering](https://docs.eriks0.com/organizations/org_xpqtx43648qc00irdhsy6zr0/documents/doc_x0xobp3fn39gbft9nsxc3tfg)

## Reproduce from the repository root

```sh
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 --with scikit-learn==1.9.1 python market-groups/clusters/analyze.py
```

- [variants.csv](variants.csv) has 40 comparisons with ARI, overlap of co-clustered pairs, silhouettes, cluster sizes, adjacent merge distances and agreement with annual-mean-only clustering. Pair overlap is the fraction of pairs grouped together in either year that are grouped together in both.
- [groups.csv](groups.csv) has memberships, mean pairwise RMS spread, the min/max of members' annual average prices and the other year's group with greatest membership overlap (intersection divided by union). Group numbering is local to each fit. The medoid is the observed member with smallest total distance to its peers. A singleton has no pairwise spread.
- [representatives.csv](representatives.csv) has each medoid's observed series for the three-group cuts and the group's weekly 25th and 75th percentiles in the fitted representation. Changes carry the later Sunday's date.
