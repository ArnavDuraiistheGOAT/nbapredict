"""Map the documented 2025 Bart Torvik export into the project's Phase 1 schema.

Conservative mapping: unknown extra columns stay out of the model, draft_year
and unavailable possession/context fields remain missing, and minutes are
explicitly estimated from minutes-per-game multiplied by games.
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

def _height_to_inches(value: object) -> float:
    """Convert Torvik M-F height strings (for example, 6-4) to inches."""
    match = re.fullmatch(r"\s*(\d+)\s*[-']\s*(\d+)\s*", str(value))
    if not match:
        return np.nan
    feet, inches = map(int, match.groups())
    if inches >= 12:
        return np.nan
    return float(feet * 12 + inches)

def map_torvik_to_phase1(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per Torvik player-season using only defensible mappings."""
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = {
        "player_name", "player_id", "team", "conf", "games", "minutes",
        "year", "usage", "ast_pct", "to_pct", "ft_pct", "two_pa",
        "three_pa", "fta", "rim_attempts", "blk_pct", "stl_pct",
        "orb_pct", "drb_pct", "bpm", "obpm", "dbpm", "height",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Torvik input is missing expected columns: {missing}")

    numeric_cols = [
        "games", "minutes", "year", "usage", "ast_pct", "to_pct", "ft_pct",
        "two_pa", "three_pa", "fta", "rim_attempts", "blk_pct", "stl_pct",
        "orb_pct", "drb_pct", "bpm", "obpm", "dbpm",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    fga = df["two_pa"] + df["three_pa"]
    out = pd.DataFrame({
        "player_id": df["player_id"].astype("string").str.strip(),
        "player_name": df["player_name"].astype("string").str.strip(),
        "season": df["year"].astype("Int64"),
        # This export does not reliably identify each player's NBA draft year.
        "draft_year": pd.Series(pd.NA, index=df.index, dtype="Int64"),
        # Torvik's minutes field is minutes per game, not season total.
        "minutes": df["minutes"] * df["games"],
        "minutes_per_game": df["minutes"],
        "minutes_estimated": True,
        "games": df["games"],
        "team": df["team"],
        "conference": df["conf"],
        "class_year": df["class"] if "class" in df else pd.NA,
        "source_role": df["role"] if "role" in df else pd.NA,
        "height_in": df["height"].map(_height_to_inches),
        # Torvik rates are percentage points except FT%, already 0-1 here.
        "usg_pct": df["usage"] / 100.0,
        "ast_pct": df["ast_pct"] / 100.0,
        "tov_pct": df["to_pct"] / 100.0,
        "three_pa_rate": df["three_pa"] / fga.replace(0, np.nan),
        "rim_att_rate": df["rim_attempts"] / fga.replace(0, np.nan),
        "ft_rate": df["fta"] / fga.replace(0, np.nan),
        "ft_pct": df["ft_pct"],
        "stl_pct": df["stl_pct"] / 100.0,
        "blk_pct": df["blk_pct"] / 100.0,
        "oreb_pct": df["orb_pct"] / 100.0,
        "dreb_pct": df["drb_pct"] / 100.0,
        "bpm": df["bpm"],
        "obpm": df["obpm"],
        "dbpm": df["dbpm"],
    })

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["player_id", "player_name", "season"])
    out = out[(out["player_id"].str.len() > 0) & (out["player_name"].str.len() > 0)]
    out["season"] = out["season"].astype(int)
    return out.reset_index(drop=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/college_2025_labeled.csv")
    parser.add_argument("--output", default="data/processed/college_2025_phase1.csv")
    args = parser.parse_args()
    source = Path(args.input)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mapped = map_torvik_to_phase1(pd.read_csv(source))
    mapped.to_csv(destination, index=False)
    print(f"Saved {len(mapped):,} player-season rows to {destination}")
    print(f"Season(s): {', '.join(map(str, sorted(mapped.season.unique())))}")
    print(f"Draft year available: {mapped.draft_year.notna().sum():,} rows")
    print(f"Estimated total minutes: {mapped.minutes.notna().sum():,} rows")
    print("Per-100 possession features were not fabricated; possession data is absent.")

if __name__ == "__main__":
    main()
