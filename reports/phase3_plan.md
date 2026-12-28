# Phase 3: time-based validation and NBA role mapping

## Current status

Phase 3 has started with historical data acquisition and conservative draft matching. The GitHub Actions workflow `.github/workflows/phase3-historical-data.yml` downloads Bart Torvik player-season data for 2010–2025, downloads official NBA draft-history records, creates exact-name match candidates, and uploads the review/source files as a workflow artifact.

No player match is auto-approved. The output is a candidate list for human verification, not a validated college-to-NBA join.

## Required sequence

1. Run the **Phase 3 historical draft-match data** workflow in GitHub Actions.
2. Download its `nba-predict-phase3-historical-review` artifact.
3. Inspect `draft_match_review.csv` against the NBA draft pick name, college organization, Torvik player name, team, and season. Resolve ambiguous identities with authoritative sources.
4. Add only verified rows to `data/draft_match_overrides.csv`. Preserve the NBA person ID, draft year, Torvik player ID, season, approval flag, and a short verification note.
5. Rerun the historical builder and confirm approved rows are present in `college_player_seasons_draft_matched.csv`.
6. Build the Phase 1 feature table from the matched historical dataset.
7. Fit preprocessing and the archetype model on draft classes 2014–2021 only. Apply the fitted transformations to 2022–2025 without refitting.
8. Join NBA regular-season outcomes for years 1–3 by official NBA person ID, define minimum games/minutes and role categories before inspecting test results, and evaluate the held-out classes.
9. Report coverage, missingness, cohort limitations, confidence intervals, and simple baselines alongside all model metrics.

## Evaluation safeguards

- A college season is not automatically the draft year minus one. The final pre-draft season must be verified.
- Never infer player identity from a name alone where multiple players or teams could match.
- Include undrafted players in the college cohort where feasible; otherwise disclose the drafted-only selection bias.
- Keep all preprocessing, feature selection, cluster fitting, and any age/size adjustment inside the 2014–2021 training split.
- Use NBA person IDs for outcome joins. Do not use player names as the sole NBA join key.
- Define NBA role labels from observable year 1–3 responsibilities before training/evaluation. Do not label players from reputation or draft position.
- Do not claim prediction accuracy until the held-out 2022–2025 outcomes are joined and evaluated.
- If outcome data coverage is incomplete, report the actual evaluated sample and missingness rather than silently dropping players.

## Current blocker

The 2024–2025 exploratory files contain zero approved `draft_year` values. The historical workflow must run, and candidate matches must be manually verified, before the time-based Phase 3 model can be evaluated. NBA outcome data and role definitions are a separate required input; draft history alone does not provide years 1–3 NBA performance.
