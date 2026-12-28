"""Train a leakage-safe draft-prospect to NBA role-outcome baseline.

Target: total NBA regular-season minutes across the first three completed
seasons after a player's draft. Draft classes 2014-2021 are training data;
2022-2023 are a chronological holdout. 2024-2025 are not labels yet because
their three-season windows are incomplete as of the current data cutoff.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[1]
TRAIN_YEARS = set(range(2014, 2022))
HOLDOUT_YEARS = {2022, 2023}
FEATURES = [
    "usg_pct", "ast_pct", "tov_pct", "three_pa_rate", "rim_att_rate",
    "ft_rate", "ft_pct", "stl_pct", "blk_pct", "oreb_pct", "dreb_pct",
    "bpm", "obpm", "dbpm", "height_in", "minutes", "games",
]
TARGET = "nba_3yr_total_min"


def make_model(model_name: str, random_state: int = 42):
    if model_name == "median_baseline":
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", DummyRegressor(strategy="median")),
        ])
    elif model_name == "ridge":
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ])
    elif model_name == "random_forest":
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestRegressor(
                n_estimators=500,
                min_samples_leaf=5,
                max_features=0.8,
                random_state=random_state,
                n_jobs=-1,
            )),
        ])
    elif model_name == "hist_gradient_boosting":
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=5.0,
                random_state=random_state,
            )),
        ])
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return TransformedTargetRegressor(
        regressor=estimator,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def load_training_frame() -> pd.DataFrame:
    college_path = ROOT / "data/processed/college_player_seasons_draft_matched.csv"
    outcomes_path = ROOT / "data/processed/nba_draft_outcomes_3yr.csv"
    if not college_path.exists() or not outcomes_path.exists():
        raise FileNotFoundError(
            "Phase 3 needs both verified college draft matches and NBA three-year outcomes."
        )
    college = pd.read_csv(college_path)
    outcomes = pd.read_csv(outcomes_path)
    if "nba_person_id" not in college.columns:
        raise ValueError(
            "Verified college rows do not contain nba_person_id. "
            "Rebuild Phase 3 after approving identity matches."
        )
    college = college[college["draft_year"].notna()].copy()
    if college.empty:
        return pd.DataFrame()

    college["draft_year"] = pd.to_numeric(college["draft_year"], errors="coerce")
    college["season"] = pd.to_numeric(college["season"], errors="coerce")
    college["nba_person_id"] = college["nba_person_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    outcomes["draft_year"] = pd.to_numeric(outcomes["draft_year"], errors="coerce")
    outcomes["nba_person_id"] = outcomes["nba_person_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    outcomes = outcomes[outcomes["outcome_complete_3yr"].astype(str).str.lower().isin({"true", "1"})]
    frame = college.merge(
        outcomes,
        on=["nba_person_id", "draft_year"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_outcome"),
    )
    if frame.empty:
        return frame

    final_season = frame.groupby("player_id")["season"].transform("max")
    if not frame["season"].eq(final_season).all():
        raise ValueError("Training data contains a non-final pre-draft college season.")
    return frame


def evaluate(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    rho = spearmanr(y_true, y_pred).statistic if len(y_true) > 2 else np.nan
    return {
        "n": int(len(y_true)),
        "mae_minutes": float(mean_absolute_error(y_true, y_pred)),
        "rmse_minutes": rmse,
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
        "spearman_rho": float(rho) if pd.notna(rho) else None,
    }


def write_blocked_status(reason: str, extra: dict | None = None) -> None:
    output = ROOT / "reports/phase3_training_status.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "blocked",
        "reason": reason,
        "required_training_classes": sorted(TRAIN_YEARS),
        "required_holdout_classes": sorted(HOLDOUT_YEARS),
        "target": TARGET,
        "note": "No model was trained because the required verified real-world labels were unavailable.",
    }
    if extra:
        payload.update(extra)
    output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Training skipped: {reason}")


def main() -> None:
    frame = load_training_frame()
    if frame.empty:
        write_blocked_status("No manually verified college-to-NBA player matches are available.")
        return

    frame["draft_year"] = pd.to_numeric(frame["draft_year"], errors="coerce")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame = frame[frame[TARGET].notna()].copy()
    train = frame[frame["draft_year"].isin(TRAIN_YEARS)].copy()
    holdout = frame[frame["draft_year"].isin(HOLDOUT_YEARS)].copy()
    if train.empty or holdout.empty:
        write_blocked_status(
            "The verified data does not contain both the full training cohort and chronological holdout.",
            {
                "matched_rows": int(len(frame)),
                "training_rows": int(len(train)),
                "holdout_rows": int(len(holdout)),
                "available_draft_years": sorted(frame["draft_year"].dropna().astype(int).unique().tolist()),
            },
        )
        return
    if len(train) < 50 or len(holdout) < 10:
        write_blocked_status(
            "Too few verified prospects for a defensible model evaluation.",
            {
                "training_rows": int(len(train)),
                "holdout_rows": int(len(holdout)),
                "minimum_training_rows": 50,
                "minimum_holdout_rows": 10,
            },
        )
        return

    features = [col for col in FEATURES if col in train.columns]
    features = [col for col in features if pd.to_numeric(train[col], errors="coerce").notna().any()]
    if len(features) < 5:
        write_blocked_status("Fewer than five usable college features remain after missingness checks.")
        return

    X_train = train[features].apply(pd.to_numeric, errors="coerce")
    y_train = train[TARGET].astype(float).clip(lower=0)
    X_holdout = holdout[features].apply(pd.to_numeric, errors="coerce")
    y_holdout = holdout[TARGET].astype(float).clip(lower=0)

    unique_years = train["draft_year"].nunique()
    if unique_years < 3:
        write_blocked_status(
            "At least three training draft classes are required for grouped cross-validation.",
            {"training_draft_classes": sorted(train["draft_year"].astype(int).unique().tolist())},
        )
        return
    cv = GroupKFold(n_splits=min(4, unique_years))
    groups = train["draft_year"].astype(int).to_numpy()
    candidates = ["ridge", "random_forest", "hist_gradient_boosting"]
    cv_results = []
    for name in candidates:
        model = make_model(name)
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            groups=groups,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )
        cv_results.append({
            "model": name,
            "grouped_cv_mae_mean": float(-scores.mean()),
            "grouped_cv_mae_std": float(scores.std()),
        })
    selected_name = min(cv_results, key=lambda item: item["grouped_cv_mae_mean"])["model"]

    selected = make_model(selected_name)
    selected.fit(X_train, y_train)
    holdout_pred = np.maximum(0, selected.predict(X_holdout))
    baseline = make_model("median_baseline")
    baseline.fit(X_train, y_train)
    baseline_pred = np.maximum(0, baseline.predict(X_holdout))

    selected_metrics = evaluate(y_holdout, holdout_pred)
    baseline_metrics = evaluate(y_holdout, baseline_pred)
    metrics = {
        "status": "trained",
        "target": TARGET,
        "target_definition": "Cumulative NBA regular-season minutes over the first three completed seasons after draft.",
        "training_draft_years": sorted(train["draft_year"].astype(int).unique().tolist()),
        "holdout_draft_years": sorted(holdout["draft_year"].astype(int).unique().tolist()),
        "training_rows": int(len(train)),
        "holdout_rows": int(len(holdout)),
        "features": features,
        "selected_model": selected_name,
        "grouped_cross_validation": cv_results,
        "holdout_metrics": selected_metrics,
        "median_baseline_holdout_metrics": baseline_metrics,
        "beats_median_baseline_on_holdout_mae": selected_metrics["mae_minutes"] < baseline_metrics["mae_minutes"],
        "limitations": [
            "Evaluation is based only on manually verified college-to-NBA identity matches.",
            "Draft classes 2024-2025 are excluded because their first-three-season windows are incomplete.",
            "A small number of draft classes can produce wide uncertainty; report the holdout sample size.",
            "This is a role-opportunity proxy based on minutes, not a direct measure of player quality.",
        ],
    }

    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    processed_dir = ROOT / "data/processed"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected, models_dir / "phase3_nba_minutes_model.joblib")

    predictions = holdout[[
        "player_id", "player_name", "nba_person_id", "draft_year"
    ]].copy()
    predictions["actual_nba_3yr_minutes"] = y_holdout.to_numpy()
    predictions["predicted_nba_3yr_minutes"] = holdout_pred
    predictions["prediction_error_minutes"] = holdout_pred - y_holdout.to_numpy()
    predictions.to_csv(processed_dir / "phase3_holdout_predictions.csv", index=False)
    (reports_dir / "phase3_training_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    (reports_dir / "phase3_training_status.json").write_text(
        json.dumps({"status": "trained", "selected_model": selected_name}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
