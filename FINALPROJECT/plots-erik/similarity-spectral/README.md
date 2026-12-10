# Price similarity of regions and spectral clustering

**Question.** Which of the 42 metro regions have similar price movements, and
which groups does a spectral decomposition of that similarity matrix find?

**Setup.** One series per region: the weekly log price change of its
conventional and organic avocados, combined with fixed weights (each type's
mean sales over the training weeks, as in report figure D9), so it is mostly
the conventional price. Similarity = Pearson correlation of these weekly
changes, Jan 2015 – Nov 2017 (train + validation, no test weeks).
Spectral decomposition: eigenvalues of the correlation matrix (= PCA), compared
with the Marchenko–Pastur edge (largest eigenvalue of pure noise for 42 series
and 151 weeks: 2.33). Spectral clustering: normalised graph Laplacian of the
positive similarities; the number of clusters is the largest eigengap among
k = 2–8 (here k = 4); k-means on the row-normalised eigenvectors.

## Findings

- **One common movement plus regional structure.** The first eigenvector (all
  regions load positively) carries 27 % of price variation, the second 12 %,
  the third 9 %. Only these 3 lie above the noise edge.
- **Four clusters:**

| Cluster | Regions | Mean similarity inside / to others |
|---|---|---|
| 1 (21) | Most of the Midwest, West and South-East inland: Detroit, Los Angeles, Roanoke, Richmond, Seattle, Raleigh, Columbus, Denver, Portland, San Diego, Louisville, Las Vegas, Spokane, Boise, Dallas, Sacramento, Indianapolis, Grand Rapids, Houston, Cincinnati, Chicago | +0.34 / +0.18 |
| 2 (11) | Florida and the South-East: Jacksonville, Tampa, Orlando, Miami, Atlanta, Charlotte, New Orleans, Nashville; looser members San Francisco, Pittsburgh, Phoenix | +0.47 / +0.17 |
| 3 (6) | North-East corridor: Hartford, New York, Harrisburg, Philadelphia, Baltimore–Washington, Boston | +0.64 / +0.13 |
| 4 (4) | Upstate New York: Syracuse, Albany, Buffalo–Rochester; plus St. Louis | +0.29 / +0.06 |

- **The second eigenvector is a North-East vs South-East axis**: the North-East
  corridor and upstate NY at one end, Florida and Atlanta at the other.
- **The tightest group is the North-East corridor** (+0.64 inside); Florida's
  four cities are almost identical to each other (see the dark block).
- **Upstate NY moves with no one else** (+0.06 to other regions), consistent
  with the alignment analysis. St. Louis joins it only because it is weakly
  linked to every group.

## Figures

- `fig1_region_price_similarity.png`: 42 x 42 similarity matrix ordered by
  cluster; boxes and label colours mark the clusters.
- `fig2_spectrum.png`: eigenvalues vs the noise edge, and the Laplacian
  eigenvalues with the eigengap that sets k = 4.
- `fig3_eigenvector_map.png`: regions placed by eigenvectors 1 and 2, coloured
  by cluster.

Files: `similarity_matrix.csv`, `clusters.csv`, `embedding.csv`, `results.csv`.

Caveats: 151 weekly changes per region, so correlations of about ±0.16 are
within noise. The eigengap is a heuristic; looser members (San Francisco,
Pittsburgh, Phoenix, St. Louis) can switch cluster under small changes.
