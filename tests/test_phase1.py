import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_archetypes.phase1 import build_feature_table, FeaturePreprocessor, validate_and_clean
from scripts.map_torvik_to_phase1 import map_torvik_to_phase1

def sample_data(n=24):
    rows=[]
    for i in range(n):
        rows.append({"player_id":f"p{i}","player_name":f"Player {i}","season":2024,"draft_year":2025,"minutes":800,"games":28,"points":300+i,"assists":70,"turnovers":35,"rebounds":120,"steals":25,"blocks":8,"fga":250,"fta":80,"three_pa":90,"player_possessions":500,"usg_pct":20+i/10,"ast_pct":15,"tov_pct":12,"rim_att_rate":.3,"ft_pct":.75,"stl_pct":2,"blk_pct":1,"oreb_pct":4,"dreb_pct":15,"bpm":3,"obpm":2,"dbpm":1,"age_on_draft_day":19.5,"height_in":78,"wingspan_in":82,"sos_adj_net":5})
    return pd.DataFrame(rows)

def test_features_and_scaler():
    features=build_feature_table(sample_data())
    assert np.isclose(features.loc[0,"points_per100"],60)
    transformed=FeaturePreprocessor().fit_transform(features)
    assert transformed.shape[0]==len(features)
    assert np.isfinite(transformed).all()

def test_duplicate_player_season_rejected():
    raw=sample_data(); raw.loc[1,"player_id"]=raw.loc[0,"player_id"]
    try: validate_and_clean(raw)
    except ValueError as exc: assert "Duplicate player-season" in str(exc)
    else: raise AssertionError("Expected duplicate validation error")

def test_torvik_mapping_is_conservative():
    torvik = pd.DataFrame([{
        "player_id": 123, "player_name": "Example Player", "team": "Example U",
        "conf": "ABC", "games": 20, "minutes": 25.0, "year": 2025,
        "usage": 22.0, "ast_pct": 15.0, "to_pct": 12.0, "ft_pct": 0.8,
        "two_pa": 100, "three_pa": 50, "fta": 60, "rim_attempts": 45,
        "blk_pct": 2.0, "stl_pct": 1.5, "orb_pct": 5.0, "drb_pct": 12.0,
        "bpm": 4.2, "obpm": 3.1, "dbpm": 1.1, "height": "6-7",
        "class": "Jr", "role": "Wing",
    }])
    mapped = map_torvik_to_phase1(torvik)
    row = mapped.iloc[0]
    assert row["season"] == 2025
    assert pd.isna(row["draft_year"])
    assert row["minutes"] == 500
    assert row["minutes_estimated"]
    assert np.isclose(row["usg_pct"], 0.22)
    assert np.isclose(row["three_pa_rate"], 1 / 3)
    assert np.isclose(row["rim_att_rate"], 0.30)
    assert np.isclose(row["ft_rate"], 0.40)
    assert row["height_in"] == 79
    # The main Phase 1 pipeline must retain valid player-seasons with unknown draft year.
    features = build_feature_table(mapped)
    assert len(features) == 1
    assert pd.isna(features.loc[0, "draft_year"])
    assert features.loc[0, "minutes_estimated"]
