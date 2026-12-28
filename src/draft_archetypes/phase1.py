"""Phase 1: validate, engineer, and scale college prospect features."""
from __future__ import annotations
import argparse, json, logging
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

LOGGER = logging.getLogger("draft_archetypes.phase1")
REQUIRED = {"player_id", "player_name", "season", "minutes", "games"}
SKILL_FEATURES = [
    "usg_pct", "ast_pct", "tov_pct", "three_pa_rate", "rim_att_rate",
    "ft_rate", "ft_pct", "stl_pct", "blk_pct", "oreb_pct", "dreb_pct",
    "bpm", "obpm", "dbpm", "per_100_fga", "per_100_fta",
]
SIZE_CONTEXT = ["age", "height_in", "wingspan_in"]
SOS_CONTEXT = ["sos_adj_net"]
DERIVED_FEATURES = ["points_per100", "assists_per100", "turnovers_per100",
                    "rebounds_per100", "steals_per100", "blocks_per100"]
MODEL_FEATURES = SKILL_FEATURES + SIZE_CONTEXT + SOS_CONTEXT + DERIVED_FEATURES
BOX_TOTALS = ["points", "assists", "turnovers", "rebounds", "steals", "blocks",
              "fga", "fta", "three_pa"]

def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

def _numeric(df: pd.DataFrame, columns: Iterable[str]) -> None:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

def validate_and_clean(raw: pd.DataFrame, min_minutes: float = 300,
                       min_games: int = 10) -> pd.DataFrame:
    """Validate rows and enforce sample floors; reject duplicate player-seasons."""
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    _require_columns(df, REQUIRED)
    _numeric(df, ["season", "draft_year", "minutes", "games", *BOX_TOTALS,
                  *SKILL_FEATURES, *SIZE_CONTEXT, *SOS_CONTEXT])
    df["player_id"] = df["player_id"].astype(str).str.strip()
    df["player_name"] = df["player_name"].astype(str).str.strip()
    df = df[(df.player_id != "") & (df.player_name != "")]
    df = df.dropna(subset=["season", "minutes", "games"])
    df = df[(df.minutes >= min_minutes) & (df.games >= min_games)]
    dupes = df.duplicated(["player_id", "season"], keep=False)
    if dupes.any():
        examples = df.loc[dupes, ["player_id", "player_name", "season"]].head(8)
        raise ValueError("Duplicate player-season rows. Aggregate multi-team stints "
                         f"upstream; examples: {examples.to_dict('records')}")
    if df.empty:
        raise ValueError("No rows remain after minutes/games thresholds.")
    df["season"] = df["season"].astype(int)
    if "draft_year" in df.columns:
        df["draft_year"] = df["draft_year"].astype("Int64")
    LOGGER.info("Retained %d rows after sample filters.", len(df))
    return df.sort_values(["season", "player_id"]).reset_index(drop=True)

def add_per100_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert totals to per-100 player-possession rates."""
    out = df.copy()
    if "player_possessions" in out.columns:
        poss = pd.to_numeric(out["player_possessions"], errors="coerce")
    elif {"team_possessions", "minutes", "team_minutes"}.issubset(out.columns):
        poss = (pd.to_numeric(out["team_possessions"], errors="coerce")
                * pd.to_numeric(out["minutes"], errors="coerce")
                / pd.to_numeric(out["team_minutes"], errors="coerce"))
    else:
        poss = pd.Series(np.nan, index=out.index)
        LOGGER.warning("No player_possessions or team_possessions/team_minutes; per-100 fields missing.")
    safe = poss.where(poss > 0)
    mapping = {"points":"points_per100", "assists":"assists_per100",
               "turnovers":"turnovers_per100", "rebounds":"rebounds_per100",
               "steals":"steals_per100", "blocks":"blocks_per100"}
    for source, target in mapping.items():
        out[target] = pd.to_numeric(out[source], errors="coerce") / safe * 100 if source in out else np.nan
    return out

def add_rate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive attempt rates from raw totals when denominators are available."""
    out = df.copy()
    if {"three_pa", "fga"}.issubset(out.columns):
        out["three_pa_rate"] = out["three_pa"] / out["fga"].replace(0, np.nan)
    if {"fta", "fga"}.issubset(out.columns) and "ft_rate" not in out.columns:
        out["ft_rate"] = out["fta"] / out["fga"].replace(0, np.nan)
    if {"rim_fga", "fga"}.issubset(out.columns):
        out["rim_att_rate"] = out["rim_fga"] / out["fga"].replace(0, np.nan)
    return out

def add_age_and_sos_context(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age_on_draft_day" in out.columns:
        out["age"] = pd.to_numeric(out["age_on_draft_day"], errors="coerce")
    elif "age" not in out.columns:
        out["age"] = np.nan
    if "sos_adj_net" not in out.columns:
        out["sos_adj_net"] = pd.to_numeric(out["sos"], errors="coerce") if "sos" in out else np.nan
    return out

def build_feature_table(raw: pd.DataFrame, min_minutes: float = 300,
                        min_games: int = 10) -> pd.DataFrame:
    df = validate_and_clean(raw, min_minutes, min_games)
    df = add_age_and_sos_context(add_rate_features(add_per100_features(df)))
    for col in MODEL_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
    available = [c for c in MODEL_FEATURES if df[c].notna().any()]
    absent = sorted(set(MODEL_FEATURES) - set(available))
    if absent:
        LOGGER.warning("Entirely unavailable features omitted: %s", absent)
    metadata = ["player_id", "player_name", "season", "draft_year", "minutes",
                "minutes_per_game", "minutes_estimated", "games", "team",
                "conference", "position", "class_year", "source_role"]
    return df[[c for c in metadata + available if c in df.columns]].copy()

class FeaturePreprocessor:
    """Median-impute and scale; fit exclusively on training draft classes."""
    def __init__(self, scaler: str = "robust", missing_threshold: float = 0.45,
                 features: Iterable[str] | None = None):
        if scaler not in {"robust", "standard"}:
            raise ValueError("scaler must be robust or standard")
        self.scaler_name, self.missing_threshold = scaler, missing_threshold
        self.requested_features = list(features) if features is not None else list(MODEL_FEATURES)
        self.features_, self.dropped_features_ = [], []
        self.imputer_, self.scaler_ = None, None

    def fit(self, train: pd.DataFrame) -> "FeaturePreprocessor":
        candidates = [c for c in self.requested_features if c in train.columns]
        missing = train[candidates].isna().mean()
        self.dropped_features_ = missing[missing > self.missing_threshold].index.tolist()
        self.features_ = [c for c in candidates if c not in self.dropped_features_
                          and train[c].notna().any()]
        if len(self.features_) < 5:
            raise ValueError("Fewer than five usable features remain; inspect data coverage.")
        self.imputer_ = SimpleImputer(strategy="median", add_indicator=True)
        matrix = self.imputer_.fit_transform(train[self.features_])
        self.scaler_ = RobustScaler() if self.scaler_name == "robust" else StandardScaler()
        self.scaler_.fit(matrix)
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        if self.imputer_ is None or self.scaler_ is None:
            raise RuntimeError("Fit on training rows before transform.")
        matrix = self.imputer_.transform(data.reindex(columns=self.features_))
        return self.scaler_.transform(matrix)

    def fit_transform(self, train: pd.DataFrame) -> np.ndarray:
        return self.fit(train).transform(train)

    def audit(self, train: pd.DataFrame) -> dict:
        return {"scaler": self.scaler_name, "features_used": self.features_,
                "features_dropped_for_missingness": self.dropped_features_,
                "training_missing_fraction": train[self.features_].isna().mean().round(4).to_dict(),
                "note": "Imputer and scaler are fitted on training rows only."}

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 prospect data preparation.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="artifacts/phase1")
    parser.add_argument("--min-minutes", type=float, default=300)
    parser.add_argument("--min-games", type=int, default=10)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    features = build_feature_table(pd.read_csv(args.input), args.min_minutes, args.min_games)
    features.to_csv(out / "college_features_unscaled.csv", index=False)
    cols = [c for c in MODEL_FEATURES if c in features and features[c].notna().any()]
    audit = {"rows": len(features), "players": int(features.player_id.nunique()),
             "draft_classes": sorted(features.draft_year.dropna().astype(int).unique().tolist()) if "draft_year" in features else [],
             "features": cols, "missing_fraction": features[cols].isna().mean().round(4).to_dict(),
             "filters": {"min_minutes": args.min_minutes, "min_games": args.min_games},
             "scaling": "Not fitted on all data. Phase 3 fits only on 2014-2021 classes."}
    (out / "phase1_audit.json").write_text(json.dumps(audit, indent=2))
    LOGGER.info("Wrote Phase 1 artifacts to %s", out)

if __name__ == "__main__":
    main()
