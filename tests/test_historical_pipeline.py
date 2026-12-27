import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_historical_dataset import (
    apply_approved_overrides,
    build_match_candidates,
    normalize_name,
)


def test_normalize_name_handles_accents_punctuation_and_suffixes():
    assert normalize_name("José Alvarado Jr.") == "jose alvarado"
    assert normalize_name("N'Faly Dante") == "n faly dante"


def test_exact_match_produces_review_candidate_not_auto_approval():
    draft = pd.DataFrame([{
        "PERSON_ID": 123,
        "PLAYER_NAME": "Example Player Jr.",
        "SEASON": "2024",
        "draft_year": 2024,
        "ORGANIZATION": "Example University",
    }])
    college = pd.DataFrame([{
        "player_id": "torvik-1",
        "player_name": "Example Player",
        "season": 2024,
        "team": "Example U",
    }])
    candidates = build_match_candidates(draft, college)
    assert len(candidates) == 1
    assert candidates.iloc[0]["candidate_status"] == "single_exact_name_candidate_review"
    assert bool(candidates.iloc[0]["requires_manual_review"])


def test_matching_does_not_select_a_college_season_after_draft_year():
    draft = pd.DataFrame([{
        "PERSON_ID": 456,
        "PLAYER_NAME": "Future Player",
        "SEASON": "2023",
        "draft_year": 2023,
        "ORGANIZATION": "College",
    }])
    college = pd.DataFrame([{
        "player_id": "future-1",
        "player_name": "Future Player",
        "season": 2024,
        "team": "College",
    }])
    candidates = build_match_candidates(draft, college)
    assert candidates.iloc[0]["candidate_status"] == "no_exact_name_match_in_4_year_window"
    assert pd.isna(candidates.iloc[0]["torvik_player_id"])


def test_only_explicitly_approved_override_assigns_draft_year(tmp_path):
    college = pd.DataFrame([{
        "player_id": "torvik-1",
        "player_name": "Example Player",
        "season": 2024,
        "draft_year": pd.NA,
        "minutes": 800,
    }])
    overrides = tmp_path / "overrides.csv"
    pd.DataFrame([{
        "nba_person_id": "123",
        "draft_year": "2024",
        "torvik_player_id": "torvik-1",
        "season": "2024",
        "approved": "yes",
        "notes": "Verified manually",
    }]).to_csv(overrides, index=False)
    result = apply_approved_overrides(college, overrides)
    assert int(result.loc[0, "draft_year"]) == 2024


def test_unapproved_override_does_not_assign_draft_year(tmp_path):
    college = pd.DataFrame([{
        "player_id": "torvik-1",
        "player_name": "Example Player",
        "season": 2024,
        "draft_year": 2024,
        "minutes": 800,
    }])
    overrides = tmp_path / "overrides.csv"
    pd.DataFrame([{
        "nba_person_id": "123",
        "draft_year": "2024",
        "torvik_player_id": "torvik-1",
        "season": "2024",
        "approved": "no",
        "notes": "",
    }]).to_csv(overrides, index=False)
    result = apply_approved_overrides(college, overrides)
    assert result["draft_year"].isna().all()
