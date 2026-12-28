"""Build NBA first-three-season outcomes from NBA Stats season-level records.

The draft pick's official NBA person ID is the join key. A three-season outcome
is considered complete only when all three regular seasons have finished.
Incomplete recent classes are retained for monitoring, never used as labels.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from curl_cffi import requests as curl_requests

ROOT = Path(__file__).resolve().parents[1]
NBA_STATS_BASE = "https://stats.nba.com/stats"
COMPLETE_THROUGH_START_YEAR = 2025
COUNT_FIELDS = [
    "GP", "GS", "MIN", "PTS", "REB", "AST", "TOV", "STL", "BLK",
    "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB",
]
RATE_FIELDS = [
    "OFF_RATING", "DEF_RATING", "NET_RATING", "AST_PCT", "AST_TO",
    "AST_RATIO", "OREB_PCT", "DREB_PCT", "REB_PCT", "TM_TOV_PCT",
    "EFG_PCT", "TS_PCT", "USG_PCT", "PACE", "PIE",
]
HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}


def season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def result_set_frame(payload: dict, wanted: str) -> pd.DataFrame:
    result_sets = payload.get("resultSets") or payload.get("resultSet")
    if isinstance(result_sets, dict):
        result_sets = [result_sets]
    if not result_sets:
        raise ValueError("NBA Stats response has no resultSets/resultSet.")
    target = next(
        (item for item in result_sets if item.get("name", "").lower() == wanted.lower()),
        result_sets[0],
    )
    return pd.DataFrame(target["rowSet"], columns=target["headers"])


def request_json(session, endpoint: str, params: dict, retries: int = 3) -> dict:
    last_error = None
    for attempt in range(retries):
        try:
            response = session.get(
                f"{NBA_STATS_BASE}/{endpoint}",
                params=params,
                headers=HEADERS,
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Unexpected NBA Stats payload type for {endpoint}.")
            return payload
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"NBA Stats request failed for {endpoint}: {last_error}") from last_error


def fetch_draft_history(session) -> pd.DataFrame:
    params = {
        "College": "",
        "LeagueID": "00",
        "OverallPick": "",
        "RoundNum": "",
        "RoundPick": "",
        "Season": "",
        "TeamID": "",
        "TopX": "",
    }
    frame = result_set_frame(
        request_json(session, "drafthistory", params), "DraftHistory"
    )
    required = {"PERSON_ID", "PLAYER_NAME", "SEASON", "OVERALL_PICK", "ORGANIZATION"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"NBA draft history missing fields: {sorted(missing)}")
    frame["draft_year"] = pd.to_numeric(frame["SEASON"], errors="coerce").astype("Int64")
    return frame


def player_stats_params(season: str, measure_type: str) -> dict:
    return {
        "College": "",
        "Conference": "",
        "Country": "",
        "DateFrom": "",
        "DateTo": "",
        "Division": "",
        "DraftPick": "",
        "DraftYear": "",
        "GameScope": "",
        "GameSegment": "",
        "Height": "",
        "LastNGames": 0,
        "LeagueID": "00",
        "Location": "",
        "MeasureType": measure_type,
        "Month": 0,
        "OpponentTeamID": 0,
        "Outcome": "",
        "PORound": 0,
        "PaceAdjust": "N",
        "PerMode": "Totals",
        "Period": 0,
        "PlayerExperience": "",
        "PlayerPosition": "",
        "PlusMinus": "N",
        "Rank": "N",
        "Season": season,
        "SeasonSegment": "",
        "SeasonType": "Regular Season",
        "ShotClockRange": "",
        "StarterBench": "",
        "TeamID": 0,
        "VsConference": "",
        "VsDivision": "",
    }


def collapse_team_rows(frame: pd.DataFrame, advanced: bool) -> pd.DataFrame:
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["PLAYER_ID"] = pd.to_numeric(frame["PLAYER_ID"], errors="coerce").astype("Int64")
    rows = []
    for player_id, group in frame.groupby("PLAYER_ID", dropna=True, sort=False):
        team_col = group.get("TEAM_ABBREVIATION", pd.Series("", index=group.index)).astype(str)
        total = group[team_col.str.upper().isin({"TOT", "2TM", "3TM", "4TM"})]
        if not total.empty:
            rows.append(total.iloc[0].to_dict())
            continue
        if len(group) == 1:
            rows.append(group.iloc[0].to_dict())
            continue

        first = group.iloc[0].to_dict()
        minutes = pd.to_numeric(group.get("MIN"), errors="coerce")
        weights = minutes.fillna(0).clip(lower=0)
        first["TEAM_ABBREVIATION"] = "MULTI"
        for col in group.columns:
            if col in {"PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION"}:
                continue
            values = pd.to_numeric(group[col], errors="coerce")
            valid = values.notna()
            if not valid.any():
                continue
            if advanced:
                w = weights[valid]
                first[col] = (
                    float((values[valid] * w).sum() / w.sum())
                    if w.sum() > 0 else float(values[valid].mean())
                )
            elif col in COUNT_FIELDS:
                first[col] = float(values.sum())
            elif col.endswith("_PCT") and col not in {"USG_PCT"}:
                first[col] = float(values[valid].mean())
        rows.append(first)
    return pd.DataFrame(rows)


def fetch_player_seasons(session, start_year: int, end_year: int) -> pd.DataFrame:
    frames = []
    for year in range(start_year, end_year + 1):
        season = season_label(year)
        print(f"Downloading NBA {season} traditional stats")
        base = result_set_frame(
            request_json(session, "leaguedashplayerstats", player_stats_params(season, "Base")),
            "LeagueDashPlayerStats",
        )
        time.sleep(1.0)
        print(f"Downloading NBA {season} advanced stats")
        advanced = result_set_frame(
            request_json(session, "leaguedashplayerstats", player_stats_params(season, "Advanced")),
            "LeagueDashPlayerStats",
        )
        base = collapse_team_rows(base, advanced=False)
        advanced = collapse_team_rows(advanced, advanced=True)
        if base.empty:
            raise ValueError(f"NBA Stats returned no traditional rows for {season}.")
        keep_advanced = [
            col for col in advanced.columns
            if col not in {"PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GP", "GS", "MIN"}
        ]
        combined = base.merge(
            advanced[["PLAYER_ID"] + [c for c in keep_advanced if c != "PLAYER_ID"]],
            on="PLAYER_ID",
            how="left",
            suffixes=("", "_advanced"),
        )
        combined["season"] = season
        combined["season_start_year"] = year
        frames.append(combined)
        time.sleep(1.0)
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(["PLAYER_ID", "season"]).any():
        raise ValueError("Duplicate NBA player-season rows remain after team-stint aggregation.")
    return result


def safe_float(value) -> float:
    if value is None or pd.isna(value):
        return 0.0
    return float(value)


def build_three_year_outcomes(
    draft: pd.DataFrame,
    player_seasons: pd.DataFrame,
    start_draft_year: int,
    end_draft_year: int,
    complete_through_start_year: int = COMPLETE_THROUGH_START_YEAR,
) -> pd.DataFrame:
    draft = draft.copy()
    draft["draft_year"] = pd.to_numeric(draft["draft_year"], errors="coerce")
    draft = draft[draft["draft_year"].between(start_draft_year, end_draft_year)].copy()
    draft["PERSON_ID"] = pd.to_numeric(draft["PERSON_ID"], errors="coerce").astype("Int64")
    player_seasons = player_seasons.copy()
    player_seasons["PLAYER_ID"] = pd.to_numeric(
        player_seasons["PLAYER_ID"], errors="coerce"
    ).astype("Int64")
    season_set = set(player_seasons["season"].dropna().astype(str))
    lookup = {
        (int(row.PLAYER_ID), str(row.season)): row
        for row in player_seasons.itertuples(index=False)
        if pd.notna(row.PLAYER_ID)
    }

    rows = []
    for pick in draft.to_dict("records"):
        draft_year = int(pick["draft_year"])
        expected = [season_label(draft_year + offset) for offset in range(3)]
        complete = draft_year + 2 <= complete_through_start_year
        observed = [season for season in expected if season in season_set]
        if complete and len(observed) != 3:
            raise ValueError(
                f"Cannot label {pick['PLAYER_NAME']} ({draft_year}): "
                f"missing NBA season coverage {sorted(set(expected) - season_set)}"
            )

        person_id = pick.get("PERSON_ID")
        player_rows = [
            lookup[(int(person_id), season)]
            for season in observed
            if pd.notna(person_id) and (int(person_id), season) in lookup
        ]
        totals = {}
        for col in COUNT_FIELDS:
            totals[col] = sum(
                safe_float(getattr(row, col, 0)) for row in player_rows
            )
        minutes = totals.get("MIN", 0.0)
        advanced_means = {}
        for col in RATE_FIELDS:
            vals, weights = [], []
            for row in player_rows:
                value = getattr(row, col, None)
                weight = getattr(row, "MIN", 0)
                if value is not None and pd.notna(value) and weight is not None and pd.notna(weight) and weight > 0:
                    vals.append(float(value))
                    weights.append(float(weight))
            advanced_means[col] = (
                sum(v * w for v, w in zip(vals, weights)) / sum(weights)
                if weights else pd.NA
            )

        out = {
            "nba_person_id": person_id,
            "nba_player_name": pick.get("PLAYER_NAME"),
            "draft_year": draft_year,
            "overall_pick": pick.get("OVERALL_PICK"),
            "round_number": pick.get("ROUND_NUMBER"),
            "organization": pick.get("ORGANIZATION"),
            "outcome_complete_3yr": complete,
            "seasons_expected": "|".join(expected),
            "seasons_observed": "|".join(observed),
            "nba_seasons_played_observed": sum(
                1 for row in player_rows if safe_float(getattr(row, "GP", 0)) > 0
            ),
            "nba_observed_games": totals["GP"],
            "nba_observed_minutes": minutes,
            "nba_observed_points": totals["PTS"],
            "nba_observed_rebounds": totals["REB"],
            "nba_observed_assists": totals["AST"],
            "nba_observed_turnovers": totals["TOV"],
            "nba_observed_steals": totals["STL"],
            "nba_observed_blocks": totals["BLK"],
        }
        for col, value in advanced_means.items():
            out[f"nba_observed_{col.lower()}_weighted"] = value
        for col, value in totals.items():
            out[f"nba_3yr_total_{col.lower()}"] = value if complete else pd.NA
        for col, value in advanced_means.items():
            out[f"nba_3yr_{col.lower()}_weighted"] = value if complete else pd.NA
        rows.append(out)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-draft-year", type=int, default=2014)
    parser.add_argument("--end-draft-year", type=int, default=2025)
    parser.add_argument("--start-nba-season", type=int, default=2014)
    parser.add_argument("--end-nba-season", type=int, default=2025)
    parser.add_argument(
        "--complete-through-start-year",
        type=int,
        default=COMPLETE_THROUGH_START_YEAR,
    )
    args = parser.parse_args()
    if args.start_nba_season > args.start_draft_year:
        raise ValueError("NBA season coverage must begin no later than the first draft cohort.")

    raw_dir = ROOT / "data/raw"
    processed_dir = ROOT / "data/processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    draft = None
    seasons = None
    try:
        with curl_requests.Session(impersonate="chrome") as session:
            draft = fetch_draft_history(session)
            draft = draft[draft["draft_year"].between(args.start_draft_year, args.end_draft_year)]
            if draft.empty:
                raise RuntimeError("NBA Stats returned no draft picks for the requested years.")
            draft.to_csv(raw_dir / "nba_draft_history.csv", index=False)
            print(f"Saved {len(draft):,} official NBA draft picks.")
            seasons = fetch_player_seasons(session, args.start_nba_season, args.end_nba_season)
        if seasons.empty:
            raise RuntimeError("NBA Stats returned no player-season rows.")
        seasons.to_csv(raw_dir / "nba_player_season_stats.csv", index=False)
        outcomes = build_three_year_outcomes(
            draft,
            seasons,
            args.start_draft_year,
            args.end_draft_year,
            args.complete_through_start_year,
        )
        outcomes.to_csv(processed_dir / "nba_draft_outcomes_3yr.csv", index=False)
    except Exception as exc:
        print(f"NBA outcome data unavailable or incomplete: {exc}")
        if draft is None:
            draft = pd.DataFrame(columns=[
                "PERSON_ID", "PLAYER_NAME", "SEASON", "draft_year", "OVERALL_PICK",
                "ROUND_NUMBER", "ORGANIZATION",
            ])
        if seasons is None:
            seasons = pd.DataFrame(columns=["PLAYER_ID", "PLAYER_NAME", "season"])
        draft.to_csv(raw_dir / "nba_draft_history.csv", index=False)
        seasons.to_csv(raw_dir / "nba_player_season_stats.csv", index=False)
        empty_outcomes = pd.DataFrame(columns=[
            "nba_person_id", "nba_player_name", "draft_year",
            "outcome_complete_3yr", "nba_3yr_total_min",
        ])
        empty_outcomes.to_csv(processed_dir / "nba_draft_outcomes_3yr.csv", index=False)
        audit = {
            "status": "blocked",
            "draft_year_range": [args.start_draft_year, args.end_draft_year],
            "nba_season_range": [args.start_nba_season, args.end_nba_season],
            "complete_through_start_year": args.complete_through_start_year,
            "draft_picks": int(len(draft)),
            "nba_player_season_rows": int(len(seasons)),
            "nba_player_season_coverage": sorted(seasons["season"].dropna().unique().tolist())
            if "season" in seasons else [],
            "error": str(exc),
            "note": "No complete NBA outcome labels were fabricated; supervised training must remain blocked.",
        }
        (processed_dir / "nba_data_audit.json").write_text(
            json.dumps(audit, indent=2, default=str), encoding="utf-8"
        )
        return

    complete = outcomes[outcomes["outcome_complete_3yr"]]
    audit = {
        "status": "complete",
        "draft_year_range": [args.start_draft_year, args.end_draft_year],
        "nba_season_range": [args.start_nba_season, args.end_nba_season],
        "complete_through_start_year": args.complete_through_start_year,
        "draft_picks": int(len(draft)),
        "nba_player_season_rows": int(len(seasons)),
        "nba_player_season_coverage": sorted(seasons["season"].dropna().unique().tolist()),
        "three_year_outcome_rows_complete": int(len(complete)),
        "three_year_outcome_rows_incomplete": int((~outcomes["outcome_complete_3yr"]).sum()),
        "note": (
            "Only complete three-season outcomes are valid supervised labels. "
            "Recent incomplete cohorts are retained for monitoring and have null 3-year targets."
        ),
    }
    (processed_dir / "nba_data_audit.json").write_text(
        json.dumps(audit, indent=2, default=str), encoding="utf-8"
    )
    print(f"Saved {len(outcomes):,} draft outcomes; {len(complete):,} have complete three-year windows.")


if __name__ == "__main__":
    main()
