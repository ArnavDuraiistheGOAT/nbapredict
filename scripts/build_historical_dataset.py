"""Download historical Torvik player seasons and build draft-match review files.

Run from the repository root:
    python scripts/build_historical_dataset.py --start-year 2010 --end-year 2025

Torvik's CSV is headerless. The first 67 columns follow the documented hoopR
mapping; trailing fields are retained as extra_NN and never used as features.
NBA draft picks are downloaded from the NBA Stats DraftHistory endpoint.
Name matches are suggestions only: no draft_year is assigned without an
explicit approved row in data/draft_match_overrides.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import time
import unicodedata
from pathlib import Path

from curl_cffi import requests as curl_requests

import pandas as pd
from map_torvik_to_phase1 import map_torvik_to_phase1

ROOT = Path(__file__).resolve().parents[1]
TORVIK_URL = "https://barttorvik.com/getadvstats.php?year={year}&csv=1"
NBA_DRAFT_URL = (
    "https://stats.nba.com/stats/drafthistory?"
    "College=&LeagueID=00&OverallPick=&RoundNum=&RoundPick=&Season=&TeamID=&TopX="
)
TORVIK_COLUMNS = [
    "player_name", "team", "conf", "games", "min_pct", "o_rtg", "usage",
    "e_fg", "ts_pct", "orb_pct", "drb_pct", "ast_pct", "to_pct", "ftm",
    "fta", "ft_pct", "two_pm", "two_pa", "two_p_pct", "three_pm",
    "three_pa", "three_p_pct", "blk_pct", "stl_pct", "ftr", "class",
    "height", "number", "porpag", "adj_oe", "pfr", "year", "player_id",
    "hometown", "rec_rank", "ast_to", "rim_made", "rim_attempts",
    "mid_made", "mid_attempts", "rim_pct", "mid_pct", "dunks_made",
    "dunks_attempts", "dunks_pct", "pick", "drtg", "adrtg", "dporpag",
    "stops", "bpm", "obpm", "dbpm", "gbpm", "minutes", "ogbpm", "dgbpm",
    "oreb", "dreb", "treb", "ast", "stl", "blk", "pts", "role", "threat",
    "recruit_date",
]
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def fetch_text(url: str, timeout: int = 45, retries: int = 3) -> str:
    """Fetch a Torvik CSV directly; do not require the homepage to be reachable.

    GitHub-hosted runners can receive a 403 from the homepage even when a
    direct CSV request is permitted. Each attempt uses a fresh browser-like
    session and requests only the actual data URL. A blocked response is
    reported clearly so the pipeline never mistakes HTML for a CSV.
    """
    headers = {
        "Accept": "text/csv,application/octet-stream,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://barttorvik.com/getadvstats.php",
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
    }
    last_error = None
    for attempt in range(retries):
        try:
            with curl_requests.Session(impersonate="chrome") as session:
                response = session.get(url, headers=headers, timeout=timeout)
                response.raise_for_status()
                body = response.content.decode("utf-8-sig")
            if not body.strip():
                raise ValueError(f"Empty response from {url}")
            if body.lstrip().lower().startswith(("<!doctype html", "<html")):
                raise ValueError(f"Received an HTML page instead of data from {url}")
            return body
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(
        f"Could not download {url}: {last_error}. "
        "Torvik may block this runner. Supply the browser-downloaded CSV as "
        "data/raw/torvik/torvik_YEAR.csv (headerless) or "
        "data/raw/torvik/torvik_YEAR_labeled.csv (headered)."
    ) from last_error

def fetch_cbbstat_season(year: int) -> pd.DataFrame:
    """Fallback to the documented toRvik/CBBStat player-season API.

    This is a separate public data endpoint, not an attempt to work around
    Torvik's access controls. Its response is accepted only when the fields
    required by the project's mapper are present.
    """
    url = "https://api.cbbstat.com/players/season/stats"
    with curl_requests.Session(impersonate="chrome") as session:
        response = session.get(
            url,
            params={"year": year, "stat": "advanced"},
            headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = None
        for key in ("data", "players", "results", "rows", "player_season_stats"):
            value = payload.get(key)
            if isinstance(value, list):
                records = value
                break
        if records is None and payload and all(isinstance(v, list) for v in payload.values()):
            raise ValueError("CBBStat returned column-oriented data; explicit schema mapping is required.")
        if records is None:
            raise ValueError(f"Unrecognized CBBStat response keys: {sorted(payload.keys())}")
    else:
        raise ValueError("CBBStat returned an unsupported JSON structure.")

    frame = pd.DataFrame(records)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    aliases = {
        "player": "player_name",
        "name": "player_name",
        "id": "player_id",
        "pid": "player_id",
        "min": "minutes",
        "min_per_game": "minutes",
        "year": "year",
        "height_in": "height",
        "three_pa": "three_pa",
        "rim_att": "rim_attempts",
        "fta": "fta",
        "two_pa": "two_pa",
    }
    frame = frame.rename(columns={key: value for key, value in aliases.items() if key in frame.columns and value not in frame.columns})
    if "year" not in frame.columns:
        frame["year"] = year
    required = {
        "player_name", "player_id", "team", "conf", "games", "minutes", "year",
        "usage", "ast_pct", "to_pct", "ft_pct", "two_pa", "three_pa", "fta",
        "rim_attempts", "blk_pct", "stl_pct", "orb_pct", "drb_pct", "bpm",
        "obpm", "dbpm", "height",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"CBBStat {year} schema is missing required mapper fields: {missing}. "
            f"Received: {list(frame.columns)}"
        )
    frame["download_season"] = year
    frame["source"] = "CBBStat API (toRvik advanced player-season data)"
    return frame


def parse_torvik_csv(text: str, year: int) -> pd.DataFrame:
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    if not rows:
        raise ValueError(f"No player rows returned for Torvik season {year}")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"Torvik {year} has inconsistent row widths: {sorted(widths)}")
    width = widths.pop()
    if width < len(TORVIK_COLUMNS):
        raise ValueError(
            f"Torvik {year} returned {width} columns; expected at least "
            f"{len(TORVIK_COLUMNS)}. The provider layout may have changed."
        )
    columns = TORVIK_COLUMNS + [
        f"extra_{index:02d}" for index in range(1, width - len(TORVIK_COLUMNS) + 1)
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame["download_season"] = year
    return frame


def download_torvik_seasons(
    start_year: int, end_year: int, raw_dir: Path, skip_years: set[int] | None = None
) -> list[pd.DataFrame]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    skip_years = skip_years or set()
    provider_blocked = False
    for year in range(start_year, end_year + 1):
        if year in skip_years:
            continue
        if provider_blocked:
            try:
                frame = fetch_cbbstat_season(year)
                output = raw_dir / f"cbbstat_{year}_advanced.csv"
                frame.to_csv(output, index=False)
                frames.append(frame)
                print(f"Downloaded CBBStat {year}: {len(frame):,} rows")
            except Exception as exc:
                print(f"CBBStat fallback unavailable for {year}: {exc}")
            continue
        output = raw_dir / f"torvik_{year}_labeled.csv"
        if year == 2025:
            existing_2025 = ROOT / "data/raw/college_2025_labeled.csv"
            if existing_2025.exists():
                frame = pd.read_csv(existing_2025, dtype=str)
                if "player_name" not in frame.columns or "player_id" not in frame.columns:
                    raise ValueError("Existing 2025 labeled CSV does not have expected headers.")
                frame["download_season"] = year
                frame.to_csv(output, index=False)
                frames.append(frame)
                print(f"Reused existing 2025 upload: {len(frame):,} rows")
                continue
        if output.exists():
            frame = pd.read_csv(output, dtype=str)
            if "player_name" in frame.columns and "player_id" in frame.columns:
                frames.append(frame)
                print(f"Using cached Torvik {year}: {len(frame):,} rows")
                continue
        cbbstat_cache = raw_dir / f"cbbstat_{year}_advanced.csv"
        if cbbstat_cache.exists():
            frame = pd.read_csv(cbbstat_cache)
            required_cached = {"player_name", "player_id", "year", "team", "conf"}
            if required_cached.issubset(frame.columns):
                frames.append(frame)
                print(f"Using cached CBBStat {year}: {len(frame):,} rows")
                continue
        # If the provider blocks automated requests, accept a CSV downloaded
        # manually in a browser as data/raw/torvik/torvik_YEAR.csv.
        browser_download = raw_dir / f"torvik_{year}.csv"
        if browser_download.exists():
            text = browser_download.read_text(encoding="utf-8-sig")
            frame = parse_torvik_csv(text, year)
            frame.to_csv(output, index=False)
            frames.append(frame)
            print(f"Processed browser-downloaded Torvik {year}: {len(frame):,} rows")
            continue

        try:
            text = fetch_text(TORVIK_URL.format(year=year))
        except RuntimeError as exc:
            print(f"Could not retrieve Torvik {year}: {exc}")
            try:
                frame = fetch_cbbstat_season(year)
                output = raw_dir / f"cbbstat_{year}_advanced.csv"
                frame.to_csv(output, index=False)
                frames.append(frame)
                print(f"Downloaded CBBStat fallback {year}: {len(frame):,} rows")
            except Exception as fallback_exc:
                print(f"CBBStat fallback unavailable for {year}: {fallback_exc}")
            if "403" in str(exc):
                provider_blocked = True
            continue
        frame = parse_torvik_csv(text, year)
        frame.to_csv(output, index=False)
        frames.append(frame)
        print(f"Downloaded Torvik {year}: {len(frame):,} rows")
        time.sleep(1.0)
    return frames


def aggregate_player_team_stints(raw: pd.DataFrame) -> pd.DataFrame:
    """Combine duplicate Torvik team stints into one player-season conservatively.

    Counting totals are summed, minutes/game is reconstructed from estimated
    total minutes, and advanced rates are minutes-weighted. Shooting percentages
    with makes/attempts are recomputed from summed counts where possible.
    """
    df = raw.copy()
    df.columns = [str(column).strip().lower() for column in df.columns]
    if not {"player_id", "year"}.issubset(df.columns):
        raise ValueError("Torvik rows need player_id and year to aggregate stints.")
    df = df.drop_duplicates()
    numeric = [
        "games", "minutes", "ftm", "fta", "two_pm", "two_pa", "three_pm",
        "three_pa", "rim_made", "rim_attempts", "mid_made", "mid_attempts",
        "dunks_made", "dunks_attempts", "oreb", "dreb", "treb", "ast", "stl",
        "blk", "pts",
    ]
    rate_columns = [
        "min_pct", "o_rtg", "usage", "e_fg", "ts_pct", "orb_pct", "drb_pct",
        "ast_pct", "to_pct", "blk_pct", "stl_pct", "ftr", "porpag", "adj_oe",
        "pfr", "rec_rank", "ast_to", "rim_pct", "mid_pct", "dunks_pct", "drtg",
        "adrtg", "dporpag", "stops", "bpm", "obpm", "dbpm", "gbpm", "ogbpm",
        "dgbpm", "threat",
    ]
    for column in numeric + rate_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    groups = []
    for _, group in df.groupby(["player_id", "year"], dropna=False, sort=False):
        if len(group) == 1:
            groups.append(group.iloc[0].to_dict())
            continue
        first = group.iloc[0].to_dict()
        total_games = group["games"].sum(min_count=1) if "games" in group else pd.NA
        estimated_minutes = (
            (group["minutes"] * group["games"]).sum(min_count=1)
            if {"minutes", "games"}.issubset(group.columns) else pd.NA
        )
        if "games" in group:
            first["games"] = total_games
        if pd.notna(total_games) and total_games > 0 and pd.notna(estimated_minutes):
            first["minutes"] = estimated_minutes / total_games
        for column in numeric:
            if column in group.columns and column not in {"games", "minutes"}:
                first[column] = group[column].sum(min_count=1)
        if pd.notna(estimated_minutes) and estimated_minutes > 0:
            for column in rate_columns:
                if column in group.columns:
                    valid = group[column].notna() & group["minutes"].notna() & group["games"].notna()
                    weights = group.loc[valid, "minutes"] * group.loc[valid, "games"]
                    if weights.sum() > 0:
                        first[column] = (group.loc[valid, column] * weights).sum() / weights.sum()
        for count_col, attempt_col, pct_col in [
            ("ftm", "fta", "ft_pct"),
            ("two_pm", "two_pa", "two_p_pct"),
            ("three_pm", "three_pa", "three_p_pct"),
            ("rim_made", "rim_attempts", "rim_pct"),
            ("mid_made", "mid_attempts", "mid_pct"),
            ("dunks_made", "dunks_attempts", "dunks_pct"),
        ]:
            if count_col in first and attempt_col in first:
                attempts = first[attempt_col]
                first[pct_col] = first[count_col] / attempts if pd.notna(attempts) and attempts > 0 else pd.NA
        for column in ("team", "conf"):
            if column in group.columns:
                values = sorted({str(value).strip() for value in group[column].dropna() if str(value).strip()})
                first[column] = " / ".join(values)
        groups.append(first)
    return pd.DataFrame(groups).reset_index(drop=True)


def normalize_name(value: object) -> str:
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"[^a-zA-Z0-9 ]", " ", value).lower()
    tokens = value.split()
    while tokens and tokens[-1] in SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def load_nba_draft_history(output: Path) -> pd.DataFrame:
    # Use the same maintained HTTP client as the Torvik downloader so
    # redirects, TLS negotiation, and response validation are consistent.
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nba.com/",
        "Origin": "https://www.nba.com",
        "x-nba-stats-origin": "stats",
        "x-nba-stats-token": "true",
    }
    try:
        with curl_requests.Session(impersonate="chrome") as session:
            response = session.get(NBA_DRAFT_URL, headers=headers, timeout=60)
            response.raise_for_status()
            payload = response.text
    except Exception as exc:
        raise RuntimeError(
            "NBA Stats DraftHistory download failed. The endpoint may be "
            "temporarily unavailable or deny automated requests. No draft "
            "matches were created; use a verified official NBA draft-history "
            "export rather than guessing player identities."
        ) from exc

    import json
    data = json.loads(payload)
    result_sets = data.get("resultSets") or data.get("resultSet")
    if isinstance(result_sets, dict):
        result_sets = [result_sets]
    if not result_sets:
        raise ValueError("NBA Stats response did not contain resultSets/resultSet.")
    draft_set = next(
        (item for item in result_sets if item.get("name", "").lower() == "drafthistory"),
        result_sets[0],
    )
    frame = pd.DataFrame(draft_set["rowSet"], columns=draft_set["headers"])
    frame["draft_year"] = frame["SEASON"].astype(str).str.extract(r"(\d{4})")[0].astype("Int64")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def build_match_candidates(draft: pd.DataFrame, college: pd.DataFrame) -> pd.DataFrame:
    """Build exact-normalized-name candidate rows; never silently approve matches."""
    college = college.copy()
    college["normalized_name"] = college["player_name"].map(normalize_name)
    college["season"] = pd.to_numeric(college["season"], errors="coerce")
    draft = draft.copy()
    draft["normalized_name"] = draft["PLAYER_NAME"].map(normalize_name)
    draft["draft_year"] = pd.to_numeric(draft["draft_year"], errors="coerce")

    output = []
    for pick in draft.to_dict("records"):
        draft_year = pick.get("draft_year")
        name = pick.get("normalized_name", "")
        if not name or pd.isna(draft_year):
            output.append({
                "nba_person_id": pick.get("PERSON_ID"),
                "draft_year": draft_year,
                "nba_player_name": pick.get("PLAYER_NAME"),
                "college_organization": pick.get("ORGANIZATION"),
                "torvik_player_id": pd.NA,
                "college_player_name": pd.NA,
                "college_team": pd.NA,
                "college_season": pd.NA,
                "candidate_status": "no_exact_name_match",
                "requires_manual_review": True,
            })
            continue
        candidates = college[
            (college["normalized_name"] == name)
            & (college["season"] <= draft_year)
            & (college["season"] >= draft_year - 4)
        ].copy()
        if candidates.empty:
            output.append({
                "nba_person_id": pick.get("PERSON_ID"),
                "draft_year": int(draft_year),
                "nba_player_name": pick.get("PLAYER_NAME"),
                "college_organization": pick.get("ORGANIZATION"),
                "torvik_player_id": pd.NA,
                "college_player_name": pd.NA,
                "college_team": pd.NA,
                "college_season": pd.NA,
                "candidate_status": "no_exact_name_match_in_4_year_window",
                "requires_manual_review": True,
            })
            continue
        latest = candidates["season"].max()
        latest_candidates = candidates[candidates["season"] == latest]
        status = (
            "single_exact_name_candidate_review"
            if len(latest_candidates) == 1
            else "ambiguous_multiple_rows_same_latest_season"
        )
        for candidate in latest_candidates.to_dict("records"):
            output.append({
                "nba_person_id": pick.get("PERSON_ID"),
                "draft_year": int(draft_year),
                "nba_player_name": pick.get("PLAYER_NAME"),
                "college_organization": pick.get("ORGANIZATION"),
                "torvik_player_id": candidate.get("player_id"),
                "college_player_name": candidate.get("player_name"),
                "college_team": candidate.get("team"),
                "college_season": int(latest),
                "candidate_status": status,
                "requires_manual_review": True,
            })
    return pd.DataFrame(output)


def apply_approved_overrides(
    college: pd.DataFrame,
    overrides_path: Path,
    draft_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    required = [
        "nba_person_id", "draft_year", "torvik_player_id", "season", "approved", "notes"
    ]
    if not overrides_path.exists():
        overrides_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=required).to_csv(overrides_path, index=False)
    overrides = pd.read_csv(overrides_path, dtype=str)
    if overrides.empty:
        result = college.copy()
        result["draft_year"] = pd.NA
        result["nba_person_id"] = pd.NA
        return result
    missing = sorted(set(required) - set(overrides.columns))
    if missing:
        raise ValueError(f"Draft override file is missing required columns: {missing}")

    approved = overrides[
        overrides["approved"].astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y"})
    ].copy()
    if approved.empty:
        result = college.copy()
        result["draft_year"] = pd.NA
        result["nba_person_id"] = pd.NA
        return result
    if approved["nba_person_id"].duplicated().any():
        raise ValueError("An NBA person ID appears more than once in approved overrides.")
    if approved["torvik_player_id"].duplicated().any():
        raise ValueError("A Torvik player ID appears more than once in approved overrides.")

    result = college.copy()
    result["draft_year"] = pd.NA
    result["nba_person_id"] = pd.NA
    result["season"] = pd.to_numeric(result["season"], errors="coerce")

    for row in approved.to_dict("records"):
        person_id = str(row["nba_person_id"]).strip()
        player_id = str(row["torvik_player_id"]).strip()
        draft_year = int(row["draft_year"])
        season = int(row["season"])
        if not person_id or not player_id:
            raise ValueError("Approved overrides require non-empty NBA and Torvik player IDs.")
        if pd.isna(row["notes"]) or not str(row["notes"]).strip():
            raise ValueError(f"Approved override for {person_id} requires a review note.")

        if draft_history is not None:
            nba_ids = draft_history["PERSON_ID"].astype(str).str.replace(r"\.0$", "", regex=True)
            nba_rows = draft_history[nba_ids == person_id]
            if nba_rows.empty:
                raise ValueError(f"Override references unknown NBA person ID: {person_id}")
            valid_years = pd.to_numeric(nba_rows["draft_year"], errors="coerce").dropna().astype(int)
            if draft_year not in set(valid_years):
                raise ValueError(
                    f"Override draft year does not match NBA draft history for person ID {person_id}"
                )

        player_rows = result[
            (result["player_id"].astype(str) == player_id)
            & (result["season"] <= draft_year)
        ]
        if player_rows.empty:
            raise ValueError(f"No pre-draft Torvik seasons found for player ID {player_id}.")
        final_pre_draft_season = int(player_rows["season"].max())
        if season != final_pre_draft_season:
            raise ValueError(
                f"Override for Torvik player {player_id} uses season {season}, but the "
                f"final pre-draft season is {final_pre_draft_season}."
            )

        mask = (
            (result["player_id"].astype(str) == player_id)
            & (result["season"] == season)
        )
        if not mask.any():
            raise ValueError(
                f"Approved override references missing Torvik player-season: {player_id} / {season}"
            )
        if result.loc[mask, "draft_year"].notna().any():
            raise ValueError(f"Draft year already assigned to Torvik player-season {player_id} / {season}.")
        result.loc[mask, "draft_year"] = draft_year
        result.loc[mask, "nba_person_id"] = person_id
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--end-year", type=int, default=2025)
    args = parser.parse_args()
    if args.start_year < 2010 or args.end_year < args.start_year:
        raise ValueError("Use start-year >= 2010 and end-year >= start-year.")

    raw_dir = ROOT / "data/raw/torvik"
    processed_dir = ROOT / "data/processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    mapped_frames = []
    preprocessed_years = set()
    for year in range(args.start_year, args.end_year + 1):
        preprocessed_path = processed_dir / f"college_{year}_phase1.csv"
        if not preprocessed_path.exists():
            continue
        mapped = pd.read_csv(preprocessed_path)
        required = {"player_id", "player_name", "season"}
        if not required.issubset(mapped.columns):
            raise ValueError(f"{preprocessed_path} is missing required columns: {sorted(required - set(mapped.columns))}")
        mapped["source"] = mapped.get("source", "Previously validated Phase 1 Torvik export")
        mapped_frames.append(mapped)
        preprocessed_years.add(year)
        print(f"Reused standardized Phase 1 season {year}: {len(mapped):,} rows")

    frames = download_torvik_seasons(
        args.start_year, args.end_year, raw_dir, skip_years=preprocessed_years
    )
    for frame in frames:
        aggregated = aggregate_player_team_stints(frame)
        mapped = map_torvik_to_phase1(aggregated)
        source_name = (
            str(frame["source"].iloc[0])
            if "source" in frame.columns and len(frame)
            else "Bart Torvik getadvstats.php"
        )
        mapped["source"] = source_name
        mapped_frames.append(mapped)

    if not mapped_frames:
        raise RuntimeError(
            f"No usable college player-season data exists for {args.start_year}-{args.end_year}; "
            "refusing to create empty Phase 3 outputs."
        )

    college = pd.concat(mapped_frames, ignore_index=True)
    college["season"] = pd.to_numeric(college["season"], errors="coerce").astype("Int64")
    if college["player_id"].isna().any() or college["season"].isna().any():
        raise ValueError("College dataset contains missing player IDs or seasons.")
    duplicate_keys = college.duplicated(["player_id", "season"], keep=False)
    if duplicate_keys.any():
        sample = college.loc[duplicate_keys, ["player_id", "player_name", "season"]].head(10)
        raise ValueError(f"Duplicate player-season keys remain after aggregation:\\n{sample.to_string(index=False)}")

    available_years = sorted(
        int(year) for year in college["season"].dropna().unique()
    )
    requested_years = set(range(args.start_year, args.end_year + 1))
    missing_years = sorted(requested_years - set(available_years))
    audit = {
        "requested_seasons": [args.start_year, args.end_year],
        "available_seasons": available_years,
        "missing_seasons": missing_years,
        "player_season_rows": int(len(college)),
        "unique_players": int(college["player_id"].nunique()),
        "duplicate_player_season_keys": int(duplicate_keys.sum()),
        "source_note": "Previously validated Phase 1 exports are reused; missing Torvik seasons are reported and never imputed.",
        "historical_coverage_complete": len(missing_years) == 0,
    }
    import json
    (processed_dir / "historical_data_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    college.to_csv(processed_dir / "college_player_seasons.csv", index=False)
    print(f"Saved {len(college):,} standardized player-season rows across {len(available_years)} seasons.")
    if missing_years:
        print(f"WARNING: missing college seasons: {missing_years}")

    draft_path = ROOT / "data/raw/nba_draft_history.csv"
    audit_path = processed_dir / "historical_data_audit.json"
    try:
        if draft_path.exists() and draft_path.stat().st_size > 100:
            cached = pd.read_csv(draft_path)
            required_draft = {"PERSON_ID", "PLAYER_NAME", "draft_year", "ORGANIZATION"}
            if required_draft.issubset(cached.columns):
                draft = cached
                print(f"Reused cached official NBA draft history: {len(draft):,} records")
            else:
                draft = load_nba_draft_history(draft_path)
        else:
            draft = load_nba_draft_history(draft_path)
    except Exception as exc:
        print(f"NBA draft history unavailable: {exc}")
        draft_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=[
            "PERSON_ID", "PLAYER_NAME", "SEASON", "draft_year", "ORGANIZATION"
        ]).to_csv(draft_path, index=False)
        candidate_columns = [
            "nba_person_id", "draft_year", "nba_player_name", "college_organization",
            "torvik_player_id", "college_player_name", "college_team", "college_season",
            "candidate_status", "requires_manual_review",
        ]
        pd.DataFrame(columns=candidate_columns).to_csv(
            processed_dir / "draft_match_review.csv", index=False
        )
        matched = college.copy()
        matched["draft_year"] = pd.NA
        matched["nba_person_id"] = pd.NA
        matched.to_csv(processed_dir / "college_player_seasons_draft_matched.csv", index=False)
        audit["nba_draft_history_available"] = False
        audit["nba_draft_history_error"] = str(exc)
        audit["draft_match_candidates"] = 0
        audit["approved_matches"] = 0
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("College data and coverage audit were saved; draft matching remains blocked.")
        return

    print(f"NBA draft records: {len(draft):,}")
    candidates = build_match_candidates(draft, college)
    candidates.to_csv(processed_dir / "draft_match_review.csv", index=False)
    matched = apply_approved_overrides(
        college, ROOT / "data/draft_match_overrides.csv", draft
    )
    matched.to_csv(processed_dir / "college_player_seasons_draft_matched.csv", index=False)

    audit["nba_draft_history_available"] = True
    audit["nba_draft_history_rows"] = int(len(draft))
    audit["draft_match_candidates"] = int(len(candidates))
    audit["approved_matches"] = int(matched["draft_year"].notna().sum())
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Draft-match review rows: {len(candidates):,}")
    print("No matches were auto-approved. Review draft_match_review.csv and")
    print("enter confirmed rows in data/draft_match_overrides.csv, then rerun.")
    print("Draft-year assignments currently approved:",
          int(matched["draft_year"].notna().sum()))


if __name__ == "__main__":
    main()
