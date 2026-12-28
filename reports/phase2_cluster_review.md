# Phase 2 cluster review: 2024–2025 exploratory cohort

**Status:** statistical inspection complete; archetypes remain exploratory and are not approved as definitive NBA roles.

## Dataset and model snapshot

- 5,997 player-seasons from 4,257 unique players (2024–2025).
- 14 available skill/impact features; height is not directly included in clustering.
- Five-component Gaussian mixture selected by BIC in scaled feature space.
- Silhouette at five components: 0.055.
- Seed stability ARI in the current `phase2_audit.json`: 0.984.
- UMAP-space versus scaled-space GMM label agreement ARI: 0.271.
- All 5 of 5 memberships exceed the absolute height-correlation review threshold of 0.4.

The seed-stability value in the current audit differs from the older exploratory report. This review treats the committed `phase2_audit.json` and `size_confounding.csv` as the current run's source of truth. The earlier report should not be used for the current stability or height-count figures.

## Raw weighted cluster profiles

The following are membership-weighted means in the original feature units, calculated by joining the committed membership and Phase 1 feature tables. These are descriptive cohort averages, not standardized scores.

| Cluster | Usage | Assist% | 3PA/FGA | Rim/FGA | FT/FGA | BPM | DBPM | Height (in) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 15.9% | 8.3% | 64.7% | 19.7% | 19.0% | -1.91 | -1.41 | 76.5 |
| 1 | 18.4% | 8.1% | 8.5% | 70.9% | 49.3% | 0.79 | 1.57 | 80.7 |
| 2 | 21.7% | 21.0% | 42.6% | 32.2% | 29.5% | -1.00 | -0.93 | 74.0 |
| 3 | 20.5% | 10.9% | 33.8% | 44.6% | 35.9% | 0.87 | 0.58 | 79.0 |
| 4 | 19.4% | 13.5% | 44.7% | 35.2% | 32.8% | 1.75 | 0.61 | 76.3 |

## Provisional basketball interpretation

- **Cluster 0 — low-impact perimeter shooters:** very high 3PA/FGA, low rim pressure and low average BPM/DBPM. This is not necessarily a positive NBA shooting archetype; the low impact values matter.
- **Cluster 1 — interior finishers / rim defenders:** very high rim-attempt share, blocks and rebounding, low 3-point volume, and the tallest average height.
- **Cluster 2 — smaller high-touch guards:** highest usage and assist rates, high 3-point share, low rebounding/block rates, and shortest average height. Turnover rate is also elevated.
- **Cluster 3 — larger two-way forwards:** mixed rim/perimeter scoring, above-average rebounding and positive impact metrics, with the second-tallest average height.
- **Cluster 4 — productive perimeter creators / wings:** above-average 3-point volume, positive BPM/OBPM/DBPM, and more assists than clusters 0, 1, and 3.

These names are descriptive shorthand only. They must not be presented as validated NBA role predictions.

## Representative high-membership examples

Examples with the strongest membership in each group include:

- Cluster 0: Sebastian Hartmann, Kase Wynott, Alex Kovatchev, Justin Page.
- Cluster 1: Nate Ferguson, Patrick Suemnick, Nick Pringle, Eric Mulder.
- Cluster 2: Anthony Benard, Kevin McGaskey, Jawarie Hamelin, Allen Strothers.
- Cluster 3: Dischon Thomas, Nathan Johnson, Joe Bamisile, Johnny O'Neil.
- Cluster 4: Trae Hannibal, Harlond Beverly, De'Shayne Montgomery, Baraka Okojie.

The source role labels were inspected only as a descriptive cross-check; they were not clustering inputs. Examples are not NBA player comparisons.

## Main issue: size/role confounding

Current Spearman correlations between soft membership and height:

| Cluster | Spearman rho | Review |
|---|---:|---|
| 0 | -0.485 | Flagged |
| 1 | +0.698 | Flagged |
| 2 | -0.759 | Flagged |
| 3 | +0.546 | Flagged |
| 4 | -0.488 | Flagged |

All five clusters track height materially. The strongest relationship is cluster 2, whose members are generally shorter guards, while cluster 1 tracks taller interior players. Although height was excluded as a direct feature, rim frequency, rebounding and block rates can encode size and position indirectly.

## Interpretation and decision

The model has found recognizable statistical groupings, but much of the structure appears to be guard/wing/big separation rather than five clean, independent skill archetypes. The low silhouette and low UMAP/scaled agreement also argue against treating these as stable, natural basketball categories.

**Decision:** do not freeze these five names or use them as final prospect archetypes. Keep the soft probabilities and use the current output as a baseline for sensitivity experiments.

## Phase 2 exit criteria still outstanding

1. Compare the current UMAP + GMM against a scaled-space GMM without UMAP.
2. Compare a reduced skill-only feature set against the current feature set.
3. Run a height-residualized sensitivity analysis, fitted without using NBA outcomes, and report how much skill signal it removes.
4. Compare membership stability and height correlations across those variants.
5. Preserve the simplest interpretable model; do not optimize silhouette alone or remove genuine size-dependent skills without documenting the tradeoff.

## Phase 3 dependency

The committed 2024–2025 dataset has no approved draft-year labels. Phase 3's intended 2014–2021 training / 2022–2025 holdout evaluation cannot be run until historical Torvik player-seasons are joined to official NBA draft records and every accepted player-season match is manually verified. The existing historical builder creates a review file and deliberately approves no matches automatically. Do not report NBA outcome accuracy before that validation exists.
