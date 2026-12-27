# HoopForecast — NBA Player Performance Predictor

HoopForecast is a browser-based machine-learning project that predicts a player's points in a future game using historical game logs. It replaces the previous video-tagging prototype.

**Live site:** https://arnavduraiisthegoat.github.io/nbapredict/

## What it does

1. Imports historical player game logs from a CSV file.
2. Builds pre-game features using only games that happened before the target game.
3. Trains a Ridge Regression model in JavaScript.
4. Evaluates it on the final 20% of examples in chronological order.
5. Compares its Mean Absolute Error (MAE) with a last-five-games-average baseline.
6. Produces a next-game points projection for a selected player.

All processing happens in your browser. Uploaded files are not sent to a server.

## Run it

Open the GitHub Pages website, upload a CSV, and click **Train machine-learning model**. You can first click **Load demo data** to test the interface. Demo data is synthetic and must not be presented as real NBA data or used as evidence of model accuracy.

## CSV format

Required columns:

| Column | Meaning |
|---|---|
| `player` | Player name |
| `game_date` | Game date, preferably YYYY-MM-DD |
| `points` | Points scored in that game |

Optional columns:

| Column | Meaning |
|---|---|
| `minutes` | Minutes played |
| `rebounds` | Total rebounds |
| `assists` | Assists |
| `opponent_def_rating` | Opponent defensive rating for that game |
| `is_home` | 1 for home, 0 for away |

Use one row per player per game. Include at least 20 valid rows; substantially more historical data is recommended. The model creates a training example only after a player has at least five earlier games.

## Model details

The features for each target game are:
- Player's average points over the previous 5 games
- Player's average points over the previous 10 games
- Average minutes, rebounds, and assists over the previous 5 games
- Player's season-to-date scoring average before that game
- Target game's opponent defensive rating
- Home/away indicator
- Days of rest since the player's previous game

The model is **Ridge Regression** with standardized features and L2 regularization. The implementation solves the regularized least-squares system directly in JavaScript.

### Evaluation and leakage prevention

Examples are sorted by game date. The earliest 80% are used for training and the latest 20% are held out for testing. The feature vector for a game uses prior games only; the target game's points are never used as an input. The dashboard reports:
- **Model MAE:** average absolute prediction error on held-out games.
- **Baseline MAE:** error from predicting the previous five-game scoring average.
- **RMSE and R²:** additional evaluation metrics.

A model that does not beat the baseline is not necessarily useful. Report the result honestly. This chronological split is a basic evaluation; the prototype does not yet implement season-aware tuning, player-specific models, injury/lineup data, minutes forecasts, or uncertainty intervals.

## Important limitations

- The site does not automatically download official NBA data. You must provide a CSV with the required columns.
- The demo dataset is synthetic, not actual player or NBA data.
- Opponent defensive rating should be supplied as it was known before the game; avoid using information calculated after the target game.
- Missing optional statistics are treated as zero in rolling averages, so real datasets should ideally include those columns consistently.
- The model predicts points only and is an experimental learning project, not an official NBA analytics system or betting tool.

## Suggested next steps

1. Import a real, properly sourced multi-season player game-log dataset.
2. Validate the CSV schema and check for duplicate or missing games.
3. Evaluate by season and by player, not only with one overall score.
4. Compare against stronger baselines and add calibrated prediction intervals.
5. Add team-specific reports after the player model is validated.

## Attribution

This repository contains an independent educational analytics project. It is not affiliated with or endorsed by the NBA or any NBA team.
