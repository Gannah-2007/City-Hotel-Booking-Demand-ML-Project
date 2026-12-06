## GMM baseline and tuning

I fitted a Gaussian Mixture Model to 53,042 bookings using the team's
clustering features and preprocessing. The baseline used two components
with diagonal covariance. It assigned 49,429 bookings (93.2%) to Cluster 0
and 3,613 (6.8%) to Cluster 1.

I tested 2, 3, 4, 5, 6, and 8 components, each with diagonal and tied
covariance. All 12 configurations converged. I selected the configuration
with the highest Silhouette score and used the Davies–Bouldin index as
a secondary measure.

| Configuration | Silhouette (higher is better) | Davies–Bouldin (lower is better) |
|---|---:|---:|
| 2 components, diagonal covariance | 0.481 | 1.777 |
| 4 components, tied covariance | 0.433 | 0.902 |

The two-component baseline also achieved the highest Silhouette score in
the search, so I retained it. The four-component model with tied covariance
achieved the lowest Davies–Bouldin index. The two criteria therefore
favored different configurations.

[Full tuning results](../outputs/tables/gmm_tuning_results.csv)

## Visualization and interpretation

![GMM booking segments projected onto two PCA components](../outputs/figures/gmm_clusters_pca.png)

The GMM assigned clusters using all prepared features. For visualization,
I projected a sample of bookings onto the first two principal components,
which together explained 49.7% of the variance. The groups overlap in part
of this view, while a subset of Cluster 1 extends farther along PC1.

### What distinguishes the two booking segments?

Cluster 0 contained 49,429 bookings. Guests booked an average of 82.17 days
before arrival and stayed for 3.24 nights, with an average daily rate of
114.30. Online TA was the most common market segment.

Cluster 1 contained 3,613 bookings. Guests booked closer to arrival
(21.58 days in advance), stayed for fewer nights (2.04 on average), and
had a lower average daily rate (75.52). Corporate was the most common
market segment.