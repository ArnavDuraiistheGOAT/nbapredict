# Draft Prospect Archetype & Role Projector

A basketball scouting research project designed to group college prospects by playing style, connect those profiles to historical NBA outcomes, and estimate plausible NBA role distributions—not simplistic "bust/star" labels.

**Current scope: Phases 1–2 exploratory implementation completed; Phase 2 cluster review documented; Phase 3 data matching and time-based validation are in progress.** The project includes data preparation, UMAP dimensionality reduction, Gaussian Mixture archetype clustering, soft memberships, cluster diagnostics, and a command-line runner. Results remain exploratory until verified draft-year labels support time-based evaluation.



## 2024–2025 demo training (current demo path)

The repository now includes a self-contained demo that does not wait for 2010–2023 college data or NBA career-outcome endpoints. It matches NCAA players from the 2024 and 2025 NBA draft classes to the same-year Torvik player-season files using a unique normalized player-name + school match, with the official NBA.com draft results retained as the source for each pick. The curated source list covers 89 NCAA picks represented in the two college seasons.

Run it with:

~~~bash
python scripts/train_demo_model.py
~~~

The demo trains on the 2024 draft class and evaluates on the 2025 class. Its target is **overall draft pick number**, not NBA career minutes or future NBA role. It compares Ridge, Random Forest, and Extra Trees using 5-fold cross-validation on 2024, then reports a chronological 2025 holdout and median-pick baseline. Outputs include verified matches, match audit, 2025 predictions, model artifact, and metrics under data/processed/, models/, and reports/.

This is a small portfolio demonstration, not a robust claim of NBA scouting accuracy. The separate Phase 3 career-minutes model remains blocked until reliable NBA person IDs and complete NBA outcome data are available.

## Five-phase roadmap

1. **Data acquisition & feature engineering (current):** source college player-season stats, validate definitions, create possession-normalized features, audit missingness, and prepare preprocessing.
2. **Dimensionality reduction & clustering:** UMAP plus GMM/HDBSCAN; assess stability and basketball interpretability.
3. **Time-based validation & role mapping:** fit on 2014–2021 draft classes; evaluate 2022–2025 without fitting transformations on test classes; map training prospects to NBA years 1–3.
4. **Historical similarity engine:** nearest-neighbor comps with transparent similarity scores and cohort-aware caveats.
5. **Scout-facing deliverable:** Streamlit + Plotly app and front-office presentation.

## Phase 1 features

Creation: usage%, assist%, turnover%, assists/turnovers per 100 possessions. Shooting: 3PA/FGA, FT/FGA, FT%, optional source-defined attempt rates. Rim pressure: rim attempts/FGA (requires shot-location data) and free-throw rate. Defense: steal%, block%, DBPM, steals/blocks per 100. Rebounding: OREB%, DREB%, rebounds per 100. Impact: BPM, OBPM, DBPM. Physical context: age on draft day, height, wingspan. Competition context: adjusted strength-of-schedule/net rating.

See [data/SCHEMA.md](data/SCHEMA.md) for the exact input schema and column definitions.

## Data acquisition

Candidate providers include BartTorvik, Sports-Reference, and official school/conference statistics. NBA outcomes can later be sourced from NBA Stats endpoints / nba_api or other properly licensed sources. Check each provider's terms, rate limits, attribution, and redistribution rules before downloading or committing data. Do not bypass access controls. Keep a provenance manifest recording source, URL, retrieval date, season coverage, and metric definitions.

Use one row per player-season, preferably the final pre-draft season. For transfers, aggregate stints by summing totals and recomputing rates from denominators; do not average percentages naïvely.

### Bart Torvik headerless export

Bart Torvik's `getadvstats.php?year=YYYY&csv=1` download is headerless. The first 67 positional columns are mapped using the published hoopR implementation; this repository's 2025 export has 13 additional trailing fields, which are preserved as `extra_01`–`extra_13` and intentionally left unnamed until verified. See the [hoopR field mapping](https://rdrr.io/cran/hoopR/src/R/torvik_player_stats.R).

After uploading the original file to `data/raw/college_2025.csv`, label it with:

~~~bash
python scripts/label_torvik_csv.py
~~~

This creates `data/raw/college_2025_labeled.csv`. Map it into the standardized Phase 1 format with:

~~~bash
python scripts/map_torvik_to_phase1.py
~~~

This creates `data/processed/college_2025_phase1.csv`. The mapper uses only documented fields, converts percentage-point rates to proportions, derives attempt rates from attempts, converts height to inches, and estimates total minutes as minutes per game × games (with an explicit flag). It leaves draft_year and unavailable age, wingspan, SOS, and possession fields missing. It does not use the 13 unverified extra columns or treat the provider's role label as a model feature.

Run the Phase 1 audit on this standardized file with:

~~~bash
python scripts/run_phase1.py --input data/processed/college_2025_phase1.csv
~~~

The 2025 file is still a one-season player dataset, not a verified draft-prospect cohort. Draft-year matching and identifying each player's final pre-draft season require a separate verified NBA draft data join. Do not assume every player's draft year is season + 1.

### Historical seasons and NBA draft matching

The historical ingestion pipeline downloads the documented Bart Torvik player CSV for each season (default 2010–2025) and the NBA Stats DraftHistory endpoint. Torvik's published `getadvstats.php` layout has 67 documented positional fields from 2010 onward; any trailing fields are retained as `extra_NN` and ignored by the mapper. Sources: [hoopR Torvik field mapping](https://rdrr.io/cran/hoopR/src/R/torvik_player_stats.R) and [NBA Stats DraftHistory endpoint schema](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/drafthistory.md).

Run from the repository root:

~~~bash
python scripts/build_historical_dataset.py --start-year 2010 --end-year 2025
~~~

The script writes:
- `data/raw/torvik/torvik_YYYY_labeled.csv`: one cached raw season export per year.
- `data/raw/nba_draft_history.csv`: NBA draft picks and their NBA person IDs.
- `data/processed/college_player_seasons.csv`: standardized player-season rows across all downloaded years.
- `data/processed/draft_match_review.csv`: exact-name match candidates for each draft pick.
- `data/processed/college_player_seasons_draft_matched.csv`: same college data with draft_year populated only for manually approved matches.
- `data/draft_match_overrides.csv`: manual approval file.

**Matching is deliberately conservative.** Names are normalized for accents, punctuation, and common suffixes, then matched exactly. The candidate generator looks for the latest Torvik season from draft year back through the prior four seasons. Every candidate still requires human review against the college/school and player identity; the script never auto-assigns draft_year. To approve a match, fill in `nba_person_id`, `draft_year`, `torvik_player_id`, and `season` in `data/draft_match_overrides.csv`, set `approved` to `yes`, and rerun the pipeline. Approved person IDs and draft years are checked against the NBA draft-history download.

The NBA Stats endpoint can occasionally rate-limit or block automated requests. If it fails, rerun later; do not replace the source with unverified scraped data. The downloader caches successful Torvik seasons locally, so subsequent runs skip already-downloaded years. Check provider terms and attribution requirements before redistributing raw downloads.

## Sample thresholds and missingness

Defaults are **300 minutes and 10 games**. These are starting noise filters, not universal truths. Run sensitivity checks (e.g., 200/300/500 minutes) and report which prospects are excluded.

- Never invent missing wingspans, ages, rim rates, or advanced metrics.
- Features missing for more than 45% of the training sample are excluded by the preprocessor; partial missingness is median-imputed with missingness indicators.
- Audit missingness by draft year and source. Reconcile metric definitions before combining providers.
- For sparse players, later iterations should include reliability flags or shrinkage rather than treating tiny samples as precise.

## Per-100 possession rates

Prefer player possessions while on court. Otherwise estimate player possessions as team possessions × player minutes / team game minutes. Divide counting totals by player possessions and multiply by 100. Do not use per-game totals to compare players from different tempos.

## Age, strength of schedule, and position bias

Keep age and SOS as explicit context features in Phase 1. Do not blindly subtract a fixed amount from every statistic. Any age/SOS adjustment should be fit only on training draft classes with a transparent model, then applied unchanged to later classes. Preserve raw and adjusted values. Never use NBA outcomes to "correct" college features.

Do not feed categorical position labels into clustering: labels vary by source and can force clusters to reproduce conventional position buckets. Retain height/wingspan as physical context, then inspect whether clusters merely separate by size. Later compare skill-only clustering and skill features residualized against height/age, with coefficients fit on training classes only. Do not erase genuine size-dependent skills such as rim protection and rebounding.

## Install and run

Python 3.10+ recommended.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_phase1.py --input data/processed/college_2025_phase1.csv
pytest
~~~

Outputs:
- artifacts/phase1/college_features_unscaled.csv
- artifacts/phase1/phase1_audit.json

The feature CSV is intentionally unscaled. The reusable FeaturePreprocessor in src/draft_archetypes/phase1.py supports RobustScaler (default) and StandardScaler. Fit it only on training classes (2014–2021 in Phase 3), never on all years before the time split.

## Phase 2: UMAP + soft archetype clustering

Phase 2 is implemented in `src/draft_archetypes/phase2.py` and `scripts/run_phase2.py`. It uses preprocessing fitted only on training rows, a five-dimensional UMAP embedding, Gaussian Mixture Models for soft memberships, BIC-based component selection in scaled feature space, and stability/size-confounding diagnostics.

Run an explicitly exploratory model on the available 2024–2025 datasets together (the repository also contains a GitHub Actions workflow that validates and combines them before fitting):

~~~bash
python scripts/run_phase1.py --input data/processed/college_2025_phase1.csv
python scripts/run_phase2.py --input artifacts/phase1/college_features_unscaled.csv --exploratory
~~~

The runner writes memberships, GMM selection scores, cluster profiles, a size-confounding report, the fitted model, and a JSON audit to `artifacts/phase2/`.

**Important:** `--exploratory` is for inspecting patterns only. It is not draft-outcome validation or evidence of predictive performance. The default runner requires approved draft-year labels and fits only the specified 2014–2021 draft classes. Use that mode after the historical draft matches have been manually verified.

The latest automated 2024–2025 exploratory run is documented in [reports/phase2_exploratory_2024_2025.md](reports/phase2_exploratory_2024_2025.md). The player-level cluster interpretation, raw weighted profiles, and current size-confounding diagnostics are documented in [reports/phase2_cluster_review.md](reports/phase2_cluster_review.md). The workflow uploads the fitted model and CSV/JSON diagnostics as a downloadable GitHub Actions artifact; see [the completed run](https://github.com/ArnavDuraiistheGOAT/nbapredict/actions/runs/52219270743).

## Research red flags

1. **Leakage:** no NBA outcomes, post-draft stats, or future college seasons in prospect features. Fit imputers/scalers/adjustments on training classes only.
2. **Survivorship bias:** include drafted players with short/zero NBA careers and undrafted players where feasible. If outcomes only cover drafted players, label the cohort limitation.
3. **Definition drift:** reconcile BartTorvik, Sports-Reference, and NBA definitions before combining.
4. **Small-sample noise:** minutes/games floors and reliability flags matter, especially for steals, blocks, and shooting rates.
5. **Selection bias:** missing combine measurements are not random; audit missingness by year and source.
6. **Role labels:** define NBA roles from observed responsibilities, not reputation or one box-score statistic.

## Repository structure

~~~text
data/SCHEMA.md
data/draft_match_overrides.csv
scripts/label_torvik_csv.py
scripts/map_torvik_to_phase1.py
scripts/build_historical_dataset.py
scripts/run_phase1.py
src/draft_archetypes/phase1.py
src/draft_archetypes/__init__.py
tests/test_phase1.py
tests/test_historical_pipeline.py
.github/workflows/tests.yml
requirements.txt
README.md
~~~

This is an independent educational research project, not an NBA-affiliated scouting product.

Generated model outputs are committed under `artifacts/phase1_combined/` and `artifacts/phase2_exploratory/` by the exploratory workflow.

## Phase 3: historical draft matching and NBA role outcomes

Phase 3 now has separate historical-college, NBA-outcome, and model-training jobs in the Phase 3 workflow.

### Data and identity rules

- Reuses the standardized 2024 and 2025 Phase 1 exports already in data/processed/.
- Attempts to retrieve missing historical Torvik seasons. If the provider denies or blocks the request, it tries the documented toRvik/CBBStat player-season API; unavailable seasons are recorded in historical_data_audit.json, never imputed.
- Draft-history matching is based on official NBA person IDs plus candidate name/college evidence. Exact name matches are suggestions only.
- data/draft_match_overrides.csv is the only place where a human-approved college-to-NBA identity is recorded. An approved match must identify the player's final pre-draft season and include a review note.
- The workflow preserves partial college outputs if the NBA draft-history endpoint is unavailable. It does not manufacture empty draft labels or pretend missing seasons were collected.

### NBA outcomes and model definition

The NBA outcome pipeline requests regular-season player statistics by NBA season and joins them to draft picks by official NBA person ID. Its supervised target is **cumulative NBA regular-season minutes across the first three completed seasons after the draft**. Minutes are a role-opportunity proxy, not a direct measure of player quality.

- Training classes: 2014–2021.
- Chronological holdout: 2022–2023, the latest classes with three completed NBA seasons in the current data window.
- 2024–2025: retained as incomplete monitoring cohorts, not used as three-year labels.
- Candidate models are compared using grouped cross-validation by draft year. The selected model is evaluated once on the chronological holdout and compared with a median baseline.
- The model script refuses to train if verified identity matches, sufficient sample sizes, or complete NBA outcomes are missing.

### Current limitations

The last completed historical-data attempt reused 2024 and 2025 only (10,062 player-season rows) and could not retrieve 2010–2023 from the automated runner. The direct Torvik request returned HTTP 403, and the CBBStat fallback could not resolve from that runner. NBA Stats DraftHistory also timed out. Therefore **Phase 3 has not produced a verified training cohort or a trained model yet**. The new workflow is designed to report these blockers instead of silently training on incomplete data.

See reports/phase3_plan.md for the complete checklist and data/SCHEMA.md for field definitions.
