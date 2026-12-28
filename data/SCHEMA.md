# Phase 1 input schema

One row per **player-season**, preferably the final pre-draft season. Multi-team stints must be aggregated upstream by summing totals and recomputing rates from denominators.

Not every college player-season can be assigned to an NBA draft class at ingestion time. Keep draft_year nullable rather than assuming season + 1; later join verified draft records and identify each player's final pre-draft season. The current Torvik 2025 mapper estimates total minutes as minutes per game × games and flags the estimate.

## Required identity and sample fields

| Column | Type | Definition |
|---|---|---|
| player_id | string | Stable source ID; not player name |
| player_name | string | Display name |
| season | integer | College season ending year |
| draft_year | nullable integer | NBA draft year; may be blank until matched to a verified draft/outcome source |
| minutes | numeric | Total minutes. If estimated from minutes per game × games, document that estimate and retain the source minutes-per-game field. |
| games | integer | Games played |

## Core skill features

| Column | Definition |
|---|---|
| usg_pct | Usage percentage |
| ast_pct | Assist percentage |
| tov_pct | Turnover percentage |
| three_pa_rate | 3-point attempts / field-goal attempts |
| rim_att_rate | Rim attempts / field-goal attempts; requires shot-location data |
| ft_rate | Free-throw attempts / field-goal attempts |
| ft_pct | Free-throw percentage |
| stl_pct, blk_pct | Steal and block percentages |
| oreb_pct, dreb_pct | Offensive and defensive rebound percentages |
| bpm, obpm, dbpm | Box Plus/Minus, offensive BPM, defensive BPM |
| per_100_fga, per_100_fta | Optional provider-defined attempt rates; document formula |

## Physical and context fields

| Column | Definition |
|---|---|
| age_on_draft_day | Age in years on a consistent date |
| height_in | Height in inches; record with/without-shoes convention |
| wingspan_in | Wingspan in inches; often unavailable |
| sos_adj_net | Adjusted schedule-strength/net-rating measure |
| team, conference, position | Metadata for audits only; position is not a model feature |

## Raw totals for derived per-100 features

Required when deriving the matching feature: points, assists, turnovers, rebounds, steals, blocks, fga, fta, three_pa, rim_fga.

Preferred exposure field: player_possessions. If unavailable, provide team_possessions and team_minutes; estimated player possessions = team possessions × player minutes / team game minutes. Do not divide by minutes alone and call it per-100 possessions.

## Data consistency

- Record source name, URL, retrieval date, license/terms, and metric definitions in a provenance manifest.
- Convert percentage metrics to one convention (0–1) before combining sources.
- Values outside 0–1 for percentage/proportion features are marked missing, not clipped; inspect the raw source before attempting a correction.
- FTA/FGA can legitimately exceed 1 and must not be capped. 3PA/FGA and rim attempts/FGA are subset ratios and should remain between 0 and 1.
- A 0-0 height is treated as missing. Plausible tall heights (for example, 7-5) are retained; do not impose an arbitrary height ceiling.
- Use one consistent provider/definition across draft classes.
- Preserve raw columns; never overwrite source data with adjusted values.

## Current Bart Torvik 2025 mapping

The season-agnostic mapper in scripts/map_torvik_to_phase1.py creates a standardized file from any labeled season export. Pass explicit --input and --output paths.

- Converts Torvik percentage-point rates to 0–1 proportions; FT% is already represented as a 0–1 value in this export.
- Derives 3PA/FGA, rim attempts/FGA, and FTA/FGA from documented attempt counts.
- Converts height strings such as 6-4 to inches; 0-0 becomes missing, while plausible tall heights are retained.
- Estimates total minutes as minutes per game × games and sets minutes_estimated=true.
- Leaves draft_year, age, wingspan, SOS, and possession-normalized counting rates missing when they are not provided.
- Retains source class and role labels as metadata only; neither is a clustering feature.
- Marks impossible percentage values outside 0–1 as missing without deleting the player row or clipping the value. FTA/FGA is not capped because it can legitimately exceed 1.
- Does not use unverified extra columns or infer their definitions.
- This export is one season only and includes general player rows, not a verified list of draft prospects. Draft-year and final-pre-draft-season matching is a separate data-join task.

## Historical draft matching

The historical pipeline downloads Torvik player-season rows and NBA Stats DraftHistory picks. A player's NBA draft year is not inferred from the college season. The draft year is assigned only to a manually verified final pre-draft season through `data/draft_match_overrides.csv`.

The candidate file uses exact normalized player-name matches (accent/punctuation/suffix normalization) and looks back up to four college seasons from the draft year. Every candidate requires review of player identity and school. Ambiguous rows and missing candidates remain unassigned. Never use an unreviewed candidate as a confirmed label.

Outputs:
- `data/processed/college_player_seasons.csv`: all historical Torvik player-seasons, with draft_year blank.
- `data/processed/draft_match_review.csv`: candidate matches for manual review.
- `data/processed/college_player_seasons_draft_matched.csv`: same rows with draft_year only on approved final pre-draft seasons.

The NBA draft-history source supplies official NBA person IDs, draft years, and organization fields. It does not itself prove that a similarly named Torvik player is the same person; that is why manual review is required.


## Phase 3 NBA outcome fields

The historical matching pipeline adds:
- nba_person_id: official NBA person ID, populated only for a manually approved college-to-NBA match.
- draft_year: NBA draft year, populated only on the final pre-draft college season.

The NBA outcomes pipeline writes data/processed/nba_draft_outcomes_3yr.csv:
- outcome_complete_3yr: true only when all three NBA regular seasons after the draft are complete and present in the season coverage.
- nba_3yr_total_min, nba_3yr_total_gp, and other nba_3yr_total_* fields: three-year totals, null for incomplete recent cohorts.
- nba_observed_* fields: partial observed totals/rates for monitoring only; never use them as complete three-year labels.

The model target is cumulative NBA regular-season minutes across the first three completed seasons after the draft. This is an opportunity/role proxy, not a direct player-quality score. Draft classes 2014–2021 are used for training; 2022–2023 are the complete chronological holdout; 2024–2025 are incomplete and excluded from supervised evaluation.

## Provenance and failure handling

The college builder records available/missing seasons and source names in data/processed/historical_data_audit.json. It reuses the repository's validated 2024/2025 Phase 1 files, tries the original Torvik CSV source for missing years, and then attempts the documented toRvik/CBBStat player-season API as a fallback. If neither source is reachable, the season remains missing.

The NBA outcome builder uses NBA Stats DraftHistory and LeagueDashPlayerStats endpoints. Automated endpoint failures are surfaced; no player identity, draft year, or NBA outcome is inferred from a name alone.
