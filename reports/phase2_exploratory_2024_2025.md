# Phase 2 exploratory run: 2024–2025

**Run status:** completed successfully in GitHub Actions.  
**Workflow run:** [Phase 2 exploratory clustering](https://github.com/ArnavDuraiistheGOAT/nbapredict/actions/runs/52219270743)  
**Interpretation:** exploratory only; not draft-outcome validated.

## Input validation

| Check | Result |
|---|---:|
| 2024 Phase 1 rows | 5,002 |
| 2025 Phase 1 rows | 5,038 |
| Combined input rows | 10,040 |
| Shared schema | 27 matching columns |
| Duplicate player-season keys | 0 |
| Approved draft-year labels | 0 |

Phase 1's default sample filters (at least 300 minutes and 10 games) retained **5,997 player-seasons** from **4,257 unique players**. The resulting table had 15 available features, including height as context. Phase 2 used 14 skill/statistical features; height was excluded from clustering.

True possession-normalized per-100 features were unavailable in these two source datasets and were not fabricated.

## Phase 2 configuration and results

- UMAP: 30 neighbors, 5 dimensions, Euclidean metric, min_dist 0.0.
- Clustering: Gaussian Mixture Model with full covariance.
- Component selection: BIC in scaled feature space, with a 5% minimum cluster-share floor.
- Selected components: **5**.
- Training rows: 5,997 (exploratory fit on all available rows).

| Candidate clusters | BIC | Silhouette | Smallest hard-cluster share |
|---:|---:|---:|---:|
| 2 | 58,070.0 | 0.186 | 42.9% |
| 3 | 56,292.5 | 0.092 | 30.2% |
| 4 | 55,488.1 | 0.067 | 19.3% |
| 5 | 54,533.4 | 0.055 | 11.1% |
| 6 | 54,769.8 | 0.051 | 10.0% |
| 7 | 54,918.3 | 0.036 | 8.1% |
| 8 | 55,207.8 | 0.030 | 7.9% |

Additional diagnostics:
- Mean pairwise seed stability ARI: **0.984** in the current committed audit (high repeatability across the tested seeds; this does not imply that the groups are valid basketball archetypes).
- Agreement between labels from UMAP-space and scaled-space GMMs: **0.271** (low; the embedding materially changes assignments).
- Height confounding: all 5 of 5 soft archetype memberships had absolute Spearman correlation with height above 0.4 (rho values: -0.485, +0.698, -0.759, +0.546, -0.488). Height was not a clustering input, but the learned skill profiles still track size strongly.

## What this means

The pipeline runs end-to-end and produces memberships, cluster profiles, GMM selection scores, a size-confounding report, a serialized model, and an audit. However, the diagnostics do **not** justify naming these five groups as definitive basketball archetypes yet. The low silhouette, moderate seed stability, low embedding/scaled agreement, and strong height relationships mean the result needs further analysis and sensitivity testing.

Most importantly, all 10,040 input rows have missing `draft_year`. Therefore this run cannot enforce the intended 2014–2021 training / 2022–2025 holdout split and cannot measure draft-outcome prediction performance. It is not evidence of predictive accuracy.

## Next research steps

1. Obtain and manually verify player-to-draft-year matches; never infer draft year from college season alone.
2. Add reliable possession denominators before claiming per-100-possession features.
3. Compare skill-only clustering with alternative UMAP dimensions/neighborhood sizes and a scaled-space GMM baseline.
4. Inspect player examples and cluster profiles before assigning basketball role names.
5. Repeat stability and size-confounding checks on verified training draft classes, then evaluate later classes without refitting transformations.
