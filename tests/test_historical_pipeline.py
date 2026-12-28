import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_historical_dataset import (
    apply_approved_overrides,
    aggregate_player_team_stints,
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


def test_multi_team_stints_are_combined_without_averaging_attempt_rates():
    raw = pd.DataFrame([
        {
            "player_id": "p1", "year": 2024, "player_name": "Transfer Player",
            "team": "School A", "conf": "A", "games": 10, "minutes": 20,
            "ftm": 10, "fta": 20, "two_pm": 20, "two_pa": 40,
            "three_pm": 5, "three_pa": 20, "usage": 20,
        },
        {
            "player_id": "p1", "year": 2024, "player_name": "Transfer Player",
            "team": "School B", "conf": "B", "games": 10, "minutes": 30,
            "ftm": 20, "fta": 20, "two_pm": 30, "two_pa": 40,
            "three_pm": 10, "three_pa": 20, "usage": 30,
        },
    ])
    combined = aggregate_player_team_stints(raw)
    assert len(combined) == 1
    row = combined.iloc[0]
    assert row["games"] == 20
    assert row["minutes"] == 25
    assert row["fta"] == 40
    assert row["ftm"] == 30
    assert row["ft_pct"] == 0.75
    assert row["two_pa"] == 80
    assert row["three_pa"] == 40
    assert set(row["team"].split(" / ")) == {"School A", "School B"}


def test_approved_override_rejects_nonfinal_pre_draft_season(tmp_path):
    college = pd.DataFrame([
        {"player_id": "torvik-1", "player_name": "Prospect A", "season": 2022},
        {"player_id": "torvik-1", "player_name": "Prospect A", "season": 2023},
        {"player_id": "torvik-1", "player_name": "Prospect A", "season": 2024},
    ])
    overrides = tmp_path / "overrides.csv"
    pd.DataFrame([{
        "nba_person_id": "1001",
        "draft_year": "2024",
        "torvik_player_id": "torvik-1",
        "season": "2023",
        "approved": "true",
        "notes": "Incorrect earlier season.",
    }]).to_csv(overrides, index=False)
    with pytest.raises(ValueError, match="final pre-draft season"):
        apply_approved_overrides(college, overrides)


def test_approved_override_requires_review_note(tmp_path):
    college = pd.DataFrame([
        {"player_id": "torvik-1", "player_name": "Prospect A", "season": 2024},
    ])
    overrides = tmp_path / "overrides.csv"
    pd.DataFrame([{
        "nba_person_id": "1001",
        "draft_year": "2024",
        "torvik_player_id": "torvik-1",
        "season": "2024",
        "approved": "true",
        "notes": "",
    }]).to_csv(overrides, index=False)
    with pytest.raises(ValueError, match="review note"):
        apply_approved_overrides(college, overrides)


def test_approved_override_checks_official_nba_person_id_and_draft_year(tmp_path):
    college = pd.DataFrame([
        {"player_id": "torvik-1", "player_name": "Prospect A", "season": 2024},
    ])
    overrides = tmp_path / "overrides.csv"
    pd.DataFrame([{
        "nba_person_id": "1001",
        "draft_year": "2023",
        "torvik_player_id": "torvik-1",
        "season": "2024",
        "approved": "true",
        "notes": "Manually reviewed.",
    }]).to_csv(overrides, index=False)
    draft = pd.DataFrame([{"PERSON_ID": 1001, "draft_year": 2024}])
    with pytest.raises(ValueError, match="does not match NBA draft history"):
        apply_approved_overrides(college, overrides, draft)
