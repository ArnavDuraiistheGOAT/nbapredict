# Phase 3: historical draft matching and NBA role outcomes

## Current implementation

Phase 3 now contains three independent stages:

1. Historical college season assembly and draft-match review.
2. NBA draft history and first-three-season player outcome assembly.
3. Leakage-safe supervised training and chronological evaluation.

The workflow is .github/workflows/phase3-historical-data.yml. The scripts are:
- scripts/build_historical_dataset.py
- scripts/build_nba_outcomes.py
- scripts/train_outcome_model.py

## Data acquisition status

The repository already has standardized Phase 1 files for 2024 and 2025. The historical builder reuses these and attempts to obtain 2010–2023 from Bart Torvik. If direct Torvik requests are blocked, it tries the documented toRvik/CBBStat player-season API. Every unavailable season is recorded in data/processed/historical_data_audit.json; missing seasons are never filled with fabricated values.

Automated access has been unreliable:
- Bart Torvik returned HTTP 403 to the GitHub Actions runner.
- The CBBStat fallback could not resolve its host from the runner.
- The NBA Stats DraftHistory request timed out in a previous attempt.
- The NBA outcomes job is separate so its status can be diagnosed independently.

The builder preserves the available college data and audit even if NBA draft history cannot be retrieved. A successful partial build is not equivalent to complete historical coverage.

## Verified identity matching

The draft review file is a candidate list, not ground truth. Review player name, official NBA person ID, college organization, Torvik player ID, team, and season. Do not approve on name alone.

Only explicitly approved rows in data/draft_match_overrides.csv assign draft_year and nba_person_id. The code checks:
- the NBA person ID and draft year against draft history when available;
- the Torvik player-season exists;
- the selected season is the player's final available season on or before the draft year;
- the approved row contains a review note;
- duplicate NBA IDs and duplicate Torvik IDs are rejected.

No matches are auto-approved.

## NBA outcome definition

The NBA outcome builder retrieves regular-season player statistics for seasons 2014-15 through 2025-26 and joins players to draft picks using official NBA person IDs.

Primary target:
- cumulative NBA regular-season minutes across the first three completed seasons after draft.

Additional descriptive outcomes:
- games, starts, points, rebounds, assists, turnovers, steals, blocks;
- minutes-weighted advanced rates where available.

A player with no NBA appearance receives zero minutes only when all three seasons in the outcome window are fully covered. Incomplete windows are not treated as zeros.

## Training and evaluation split

- Training: draft classes 2014–2021.
- Chronological holdout: 2022–2023, which have three completed NBA seasons in the current data window.
- Incomplete monitoring cohorts: 2024–2025. These are excluded from supervised labels until their three-season windows finish.

The training script compares Ridge, Random Forest, and histogram gradient boosting models. It uses grouped cross-validation by draft year, selects the model using training-only CV MAE, then evaluates once on the chronological holdout. It also reports a median baseline. Preprocessing is fitted within each cross-validation fold by the scikit-learn pipeline.

Minimum data safeguards:
- at least 50 verified training prospects;
- at least 10 holdout prospects;
- at least three training draft classes for grouped CV;
- at least five usable numeric college features.

If these checks fail, the script writes a blocked status report and does not train.

## Current blocker and next required inputs

The last completed historical-data attempt contained 10,062 standardized player-seasons from 2024 and 2025 only. The 2010–2023 seasons were unavailable from the automated runner. NBA draft history and NBA player season stats also remain uncollected because the NBA Stats endpoint timed out.

To complete a valid Phase 3 run, the repository still needs:
1. historical college player-season exports for 2010–2023, preferably the same Torvik schema/provider as 2024–2025;
2. a verified NBA draft-history export containing official NBA person IDs, draft years, and college organizations;
3. NBA regular-season player statistics for 2014-15 through 2025-26, with official NBA player IDs;
4. human-reviewed college-to-NBA matches in data/draft_match_overrides.csv.

Until these inputs are present, no Phase 3 accuracy claim or trained model should be reported.
