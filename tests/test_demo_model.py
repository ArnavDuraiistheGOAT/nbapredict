import pandas as pd

from scripts.train_demo_model import (
    build_verified_matches,
    normalize_player_name,
    normalize_school,
)


def test_player_name_normalization_handles_punctuation_and_accents():
    assert normalize_player_name("V.J. Edgecombe") == normalize_player_name("VJ Edgecombe")
    assert normalize_player_name("Kasparas Jakučionis") == normalize_player_name("Kasparas Jakucionis")
    assert normalize_player_name("DaRon Holmes II") == normalize_player_name("DaRon Holmes")


def test_school_normalization_handles_provider_abbreviations():
    assert normalize_school("Washington St.") == normalize_school("Washington State")
    assert normalize_school("Miami FL") == normalize_school("Miami")
    assert normalize_school("UConn") == normalize_school("Connecticut")


def test_match_requires_both_name_and_school_and_is_unique():
    picks = pd.DataFrame([{
        "draft_year": 2025,
        "overall_pick": 3,
        "nba_player_name": "VJ Edgecombe",
        "school": "Baylor",
        "torvik_name_alias": "VJ Edgecombe",
        "source_url": "https://www.nba.com/news/2025-nba-draft-order",
    }])
    college = pd.DataFrame([
        {"player_id": 100, "player_name": "V.J. Edgecombe", "season": 2025, "team": "Baylor"},
        {"player_id": 101, "player_name": "V.J. Edgecombe", "season": 2025, "team": "Other"},
    ])
    matches, audit = build_verified_matches(picks, college)
    assert len(matches) == 1
    assert matches.iloc[0]["torvik_player_id"] == "100"
    assert audit.iloc[0]["status"] == "matched"
