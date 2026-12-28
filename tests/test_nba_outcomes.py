import pandas as pd

from scripts.build_nba_outcomes import (
    build_three_year_outcomes,
    collapse_team_rows,
    season_label,
)


def test_season_label():
    assert season_label(2014) == "2014-15"
    assert season_label(2025) == "2025-26"


def test_collapse_team_rows_prefers_provider_total_row():
    frame = pd.DataFrame(
        [
            {"PLAYER_ID": 7, "PLAYER_NAME": "Player A", "TEAM_ABBREVIATION": "AAA", "GP": 10, "MIN": 200},
            {"PLAYER_ID": 7, "PLAYER_NAME": "Player A", "TEAM_ABBREVIATION": "TOT", "GP": 20, "MIN": 400},
        ]
    )
    result = collapse_team_rows(frame, advanced=False)
    assert len(result) == 1
    assert result.iloc[0]["GP"] == 20
    assert result.iloc[0]["TEAM_ABBREVIATION"] == "TOT"


def test_collapse_team_rows_sums_multi_team_totals_when_tot_missing():
    frame = pd.DataFrame(
        [
            {"PLAYER_ID": 7, "PLAYER_NAME": "Player A", "TEAM_ABBREVIATION": "AAA", "GP": 10, "MIN": 200, "PTS": 100},
            {"PLAYER_ID": 7, "PLAYER_NAME": "Player A", "TEAM_ABBREVIATION": "BBB", "GP": 12, "MIN": 240, "PTS": 120},
        ]
    )
    result = collapse_team_rows(frame, advanced=False)
    assert len(result) == 1
    assert result.iloc[0]["GP"] == 22
    assert result.iloc[0]["MIN"] == 440
    assert result.iloc[0]["PTS"] == 220
    assert result.iloc[0]["TEAM_ABBREVIATION"] == "MULTI"


def test_three_year_outcomes_separate_complete_and_incomplete_cohorts():
    draft = pd.DataFrame(
        [
            {
                "PERSON_ID": 10,
                "PLAYER_NAME": "Drafted Player",
                "SEASON": 2014,
                "draft_year": 2014,
                "OVERALL_PICK": 1,
                "ROUND_NUMBER": 1,
                "ORGANIZATION": "College A",
            },
            {
                "PERSON_ID": 20,
                "PLAYER_NAME": "Recent Player",
                "SEASON": 2024,
                "draft_year": 2024,
                "OVERALL_PICK": 2,
                "ROUND_NUMBER": 1,
                "ORGANIZATION": "College B",
            },
        ]
    )
    seasons = pd.DataFrame(
        [
            {"PLAYER_ID": 10, "season": "2014-15", "GP": 80, "GS": 80, "MIN": 2000, "PTS": 1000, "REB": 400, "AST": 300, "TOV": 100, "STL": 50, "BLK": 20},
            {"PLAYER_ID": 10, "season": "2015-16", "GP": 80, "GS": 80, "MIN": 2000, "PTS": 1000, "REB": 400, "AST": 300, "TOV": 100, "STL": 50, "BLK": 20},
            {"PLAYER_ID": 10, "season": "2016-17", "GP": 80, "GS": 80, "MIN": 2000, "PTS": 1000, "REB": 400, "AST": 300, "TOV": 100, "STL": 50, "BLK": 20},
            {"PLAYER_ID": 20, "season": "2024-25", "GP": 60, "GS": 10, "MIN": 900, "PTS": 400, "REB": 200, "AST": 100, "TOV": 60, "STL": 30, "BLK": 10},
            {"PLAYER_ID": 20, "season": "2025-26", "GP": 70, "GS": 20, "MIN": 1100, "PTS": 500, "REB": 250, "AST": 120, "TOV": 70, "STL": 35, "BLK": 12},
        ]
    )
    outcomes = build_three_year_outcomes(draft, seasons, 2014, 2024, 2025)
    veteran = outcomes.loc[outcomes["nba_person_id"] == 10].iloc[0]
    recent = outcomes.loc[outcomes["nba_person_id"] == 20].iloc[0]

    assert bool(veteran["outcome_complete_3yr"]) is True
    assert veteran["nba_3yr_total_min"] == 6000
    assert veteran["nba_3yr_total_pts"] == 3000
    assert bool(recent["outcome_complete_3yr"]) is False
    assert pd.isna(recent["nba_3yr_total_min"])
    assert recent["nba_observed_minutes"] == 2000
