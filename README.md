# Draft Prospect Archetype & Role Projector

A basketball scouting research project designed to group college prospects by playing style, connect those profiles to historical NBA outcomes, and estimate plausible NBA role distributions—not simplistic "bust/star" labels.

**Current scope: Phase 1 only.** The previous NBA points-prediction website has been removed and replaced by a Python data-preparation project. Clustering, NBA outcome mapping, comps, and Streamlit will be built in later phases.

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
scripts/label_torvik_csv.py
scripts/map_torvik_to_phase1.py
scripts/run_phase1.py
src/draft_archetypes/phase1.py
src/draft_archetypes/__init__.py
tests/test_phase1.py
requirements.txt
README.md
~~~

This is an independent educational research project, not an NBA-affiliated scouting product.