import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from draft_archetypes.phase1 import build_feature_table, FeaturePreprocessor, validate_and_clean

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
