# Phase 1 input schema

One row per **player-season**, preferably the final pre-draft season. Multi-team stints must be aggregated upstream by summing totals and recomputing rates from denominators.

## Required identity and sample fields

| Column | Type | Definition |
|---|---|---|
| player_id | string | Stable source ID; not player name |
| player_name | string | Display name |
| season | integer | College season ending year |
| draft_year | integer | NBA draft year |
| minutes | numeric | Total minutes |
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
- Convert all percentage metrics to one convention (preferably 0–1) before combining sources. Derived attempt rates are 0–1.
- Use one consistent provider/definition across draft classes.
- Preserve raw columns; never overwrite source data with adjusted values.
