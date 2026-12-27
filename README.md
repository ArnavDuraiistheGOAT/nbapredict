# NBA Predict — Team Behavior Shift Detector

A static browser prototype comparing manually tagged game behavior with each NBA team's historical game-level baseline.

## Capabilities
- Selector for all 30 NBA franchises.
- Loads up to five seasons of team-game CSV data from BoxScore Lab.
- Team-specific baselines for 3-point attempt rate (3PA/FGA), turnover rate (TOV/estimated possessions), free-throw rate (FTA/FGA), and offensive rebound share (when opponent defensive rebound fields are available).
- Local video preview; video files are not sent to a server.
- Human-assisted possession tagging synchronized to the video clock.
- Points per completed tagged possession and before/after comparison around the first qualifying behavior shift.
- Historical CSV import fallback.

## Important video limitation
This version does NOT automatically understand video pixels. It does not identify players, uniforms, shots, possessions, or read the scoreboard. A person watches the recording and tags possessions; the calculations run automatically from those tags. Automatic video understanding requires a separate trained computer-vision pipeline, labeled footage, and processing infrastructure. Do not describe this prototype as fully automated video analysis.

## Data
CSV files are fetched from BoxScore Lab's public downloads (2022-23 through 2026-27): https://www.boxscorelab.com/downloads/
Source is NBA Stats-derived and published under CC BY 4.0. Attribution: BoxScore Lab, https://www.boxscorelab.com/downloads/. BoxScore Lab is not affiliated with the NBA or any team.

The parser recognizes common column-name variants. If a source field is missing, its metric is shown as N/A rather than estimated from invented values.

## Methodology
For a team's behavior metric, calculate the historical mean and sample standard deviation across team-game rows:
z = (observed_rate - historical_mean) / historical_standard_deviation
Flag when absolute z reaches the selected threshold.

Scoring efficiency:
PPP = tagged_points / completed_tagged_possessions

The before/after comparison is descriptive, not causal. Small samples, opponent strength, score state, lineup changes, game context, and tagging error can affect results.

## Deploy
Enable GitHub Pages in repository Settings → Pages → Deploy from branch → main → /(root). This is a static site with no build step or API key.

## Next phase
1. Validate actual CSV headers and refine field mapping.
2. Add historical possession-level play-by-play baselines.
3. Build and evaluate player/court detection, tracking, possession segmentation, shot recognition, and scoreboard extraction.
4. Add confidence intervals and controls for quarter, score margin, opponent, and lineup context.
5. Test on held-out games and report false-positive rates.
