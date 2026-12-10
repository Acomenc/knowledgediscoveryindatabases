# Do the Florida and Northwest price groups survive their biggest moves?

**Both quartets stayed intact at cuts of three through six in both years**, including after removing their five largest shared price moves or the five largest moves across all 42 markets. Florida stayed exceptionally close in dollar terms. The Northwest stood out for price correlation, while its dollar spread was fairly common among randomly composed quartets. [Parent clustering result](../clusters/README.md)

Florida conventional comprises Jacksonville, Miami–Fort Lauderdale, Orlando and Tampa. Northwest organic comprises Boise, Portland, Seattle and Spokane.

| Quartet | Year | Price correlation, full → drop five | Price RMS after drop five | Unrestricted controls as tight by RMS | Volume correlation, full → drop five |
|---|---:|---:|---:|---:|---:|
| Florida | 2015 | .991 → .990 | $0.037 | 0% | .986 → .986 |
| Florida | 2016 | .986 → .980 | $0.040 | 0% | .980 → .973 |
| Northwest | 2015 | .820 → .739 | $0.190 | 24.6% | .852 → .812 |
| Northwest | 2016 | .728 → .696 | $0.250 | 28.0% | .807 → .782 |

“Drop five” refers to the quartet’s largest shared moves. In every variant, both quartets’ price and volume correlations exceeded those of every disjoint control, including every matched control. After dropping five quartet weeks, **0–0.14% of matched controls** were as close in dollars as the Northwest. This comparison accounts approximately for its unusually volatile member prices. Dropping December 4, 2016, when Florida’s median price change was −$0.49, removed Florida’s exact four-member cluster at the two-group cut that year. The three-group cut retained sizes 37, 4 and 1 throughout, so the results concern two local groups within otherwise coarse partitions. [Measured variants](variants.tsv) · [Ranked shock weeks](shocks.tsv)

## What this measures

- Use the parent’s 42 local and metro markets and calculate 51 first differences within each of 2015 and 2016. Rank weeks by the absolute median of the **signed** price changes across the quartet or the same-type universe. Break ties by earliest date. Remove the selected changes from all markets on the same dates, then rerun the parent’s RMS distance and average-linkage clustering. Changes retain their original Sunday-to-Sunday endpoints.
- Average RMS distances or Pearson correlations over the six pairs in each quartet. Use dollar price changes and changes in log reported Total Volume. Compare with all 73,815 disjoint quartets, the exact reference distribution for a uniform draw from the other 38 markets. The 739 matched controls are the closest 1% by RMS distance across sorted log price-change standard deviations and sorted log median volumes, each scaled by its cross-market standard deviation. Match on the full year and keep the controls fixed when weeks are removed. Even the nearest matches differ by 0.39–0.78 standard deviations on this profile distance.
- Shared pricing, promotions, supply, or overlapping retailer and reporting coverage could produce these patterns. Reported volume also depends on which sellers are measured. These data cannot distinguish those mechanisms or estimate the effect of price on volume. The quartets were chosen from these same two years and comparison groups share markets, so the ranks are descriptive. All price and volume calculations use 2015–2016.

## Reproduce from the repository root

```sh
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 --with scikit-learn==1.9.1 python market-groups/regional-groups/analyze.py
```
