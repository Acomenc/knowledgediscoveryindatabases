# Similar average prices can hide different weekly moves

Orlando and Seattle both averaged about **$1.13** for conventional avocados in 2015, yet their weekly changes differed by **24.7¢ RMS**. Orlando and Jacksonville moved much more closely, with **2.9¢ RMS** in 2015 and **3.6¢** in 2016.

![Four panels compare Orlando with Jacksonville and Seattle using weekly prices and changes in dollars. Orlando and Jacksonville's changes nearly overlap in both years. Seattle has almost the same 2015 average as Orlando and its weekly changes diverge in both years.](comparison.svg)

## Selection and 2016 comparison

Start with the Florida conventional quartet documented in the [cluster](../clusters/README.md) and [regional-group](../regional-groups/README.md) analyses. Using **2015 only**, take the quartet medoid, the member with the lowest average RMS change distance to the other three. This gives **Orlando**. Among its 41 peers, choose the closest by RMS change distance (**Jacksonville**). Among peers outside the quartet, choose the closest by absolute annual mean price gap (**Seattle**). Break ties alphabetically by source market name. Carry these same pairs and distance definitions into 2016.

| Orlando compared with | Year | Annual mean gap | RMS weekly-change gap | Change rank among Orlando’s 41 peers | Change rank among all 861 pairs |
|---|---:|---:|---:|---:|---:|
| Jacksonville | 2015 | 1.15¢ | 2.91¢ | 1 | 1 |
| Jacksonville | 2016 | 4.96¢ | 3.59¢ | 2 | 2 |
| Seattle | 2015 | 0.19¢ | 24.70¢ | 34 | 828 |
| Seattle | 2016 | 8.23¢ | 22.59¢ | 28 | 774 |

Ranks run from smallest to largest gap. Across the 42 markets, the median pair differed by **13.51¢** in 2015 and **14.72¢** in 2016. Only **19 of 42** markets kept their closest weekly-change peer. The Florida pair is unusually close by this measure, and Seattle’s near-equal average is specific to the selection year. The Florida quartet was already identified using both years, so 2016 is a descriptive recheck after exploratory selection. These distances establish no forecasting benefit.

## What the representations preserve

- **Raw levels** retain price, timing and dollar amplitude. An annual mean summarizes the level and discards the timing and size of individual moves.
- **Z-normalization** of each market’s levels preserves timing and shape up to a shift and positive rescaling. It removes each market’s mean and overall spread, so the distance is unitless and can treat series with different dollar swings as close.
- **First differences** preserve the sign, timing and dollar size of consecutive weekly moves and remove any constant price offset. Absolute prices require a starting level. The change distance is the root mean square of the 51 same-week dollar differences between the markets’ changes. It reflects the size of disagreements and weights large ones more heavily.

The comparison uses 52 aligned Sundays per year for each local or metro series, with each change dated by its ending Sunday. The first Sunday of each year has a price and no within-year change. This applies the lecture’s calendar alignment, transformations and Euclidean distance on aligned time series. RMS is Euclidean distance divided by the square root of the number of dates. Lecture anchors

## Reproduce

Run from `plots-erik/` with Python 3.10+, Matplotlib 3.10.8 and the local [avocado.csv](../../../avocado.csv). Matplotlib draws the same-scale panels and exports the slide-ready SVG.

```sh
uv run python market-groups/similarity-example/analyze.py
```

The script checks calendar coverage, prints the selections and rank comparisons, and regenerates [comparison.svg](comparison.svg).
