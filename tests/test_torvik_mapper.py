import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from map_torvik_to_phase1 import map_torvik_to_phase1, _height_to_inches


def sample_torvik_row(**updates):
    row = {
        "player_id": "p1", "player_name": "Example Player", "team": "Example U",
        "conf": "CONF", "games": 20, "minutes": 25, "year": 2024,
        "usage": 20, "ast_pct": 15, "to_pct": 12, "ft_pct": 0.75,
        "two_pa": 100, "three_pa": 50, "fta": 180, "rim_attempts": 40,
        "blk_pct": 2, "stl_pct": 2, "orb_pct": 8, "drb_pct": 15,
        "bpm": 3, "obpm": 2, "dbpm": 1, "height": "6-4",
    }
    row.update(updates)
    return row


def test_height_parser_treats_zero_as_missing_but_keeps_valid_tall_players():
    assert pd.isna(_height_to_inches("0-0"))
    assert _height_to_inches("6-4") == 76
    assert _height_to_inches("7-5") == 89


def test_mapper_marks_impossible_percentages_missing_without_dropping_player():
    raw = pd.DataFrame([sample_torvik_row(blk_pct=125.3, drb_pct=127.2)])
    mapped = map_torvik_to_phase1(raw)
    assert len(mapped) == 1
    assert pd.isna(mapped.loc[0, "blk_pct"])
    assert pd.isna(mapped.loc[0, "dreb_pct"])
    assert mapped.loc[0, "usg_pct"] == 0.20


def test_mapper_does_not_cap_free_throw_attempt_rate():
    raw = pd.DataFrame([sample_torvik_row(fta=180)])
    mapped = map_torvik_to_phase1(raw)
    assert mapped.loc[0, "ft_rate"] == 1.2


def test_mapper_converts_zero_height_to_missing_and_retains_tall_height():
    raw = pd.DataFrame([
        sample_torvik_row(player_id="p1", height="0-0"),
        sample_torvik_row(player_id="p2", height="7-5"),
    ])
    mapped = map_torvik_to_phase1(raw).set_index("player_id")
    assert pd.isna(mapped.loc["p1", "height_in"])
    assert mapped.loc["p2", "height_in"] == 89
