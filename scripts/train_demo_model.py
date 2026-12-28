"""Train a two-cohort demo model using verified 2024/2025 NBA draft picks.

This is deliberately NOT an NBA career-outcome model. It predicts draft slot
from the final available college-season profile for players selected in the
2024 and 2025 NBA drafts. 2024 is the training cohort; 2025 is a chronological
holdout. The source list is NBA.com; college identity is matched by normalized
player name + school against the supplied Torvik player-season tables.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PICKS_PATH = ROOT / "data/demo/verified_draft_picks_2024_2025.csv"
COLLEGE_PATHS = [
    ROOT / "data/processed/college_2024_phase1.csv",
    ROOT / "data/processed/college_2025_phase1.csv",
]
FEATURE_CANDIDATES = [
    "usg_pct", "ast_pct", "tov_pct", "three_pa_rate", "rim_att_rate",
    "ft_rate", "ft_pct", "stl_pct", "blk_pct", "oreb_pct", "dreb_pct",
    "bpm", "obpm", "dbpm", "height_in", "minutes_per_game", "games",
]
TRAIN_YEAR = 2024
HOLDOUT_YEAR = 2025
TARGET = "overall_pick"

SCHOOL_ALIASES = {
    "miamifl": "miami",
    "weberst": "weberstate",
    "washingtonst": "washingtonstate",
    "coloradost": "coloradostate",
    "michiganst": "michiganstate",
    "pennst": "pennstate",
    "floridast": "floridastate",
    "cal": "california",
    "uconn": "connecticut",
}


def _ascii_key(value: object) -> str:
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]", "", value.lower())


def normalize_player_name(value: object) -> str:
    key = _ascii_key(value)
    for suffix in ("junior", "senior", "iii", "ii", "iv", "jr", "sr", "v"):
        if key.endswith(suffix) and len(key) > len(suffix):
            key = key[:-len(suffix)]
            break
    return key


def normalize_school(value: object) -> str:
    key = _ascii_key(value)
    return SCHOOL_ALIASES.get(key, key)


def build_verified_matches(
    picks: pd.DataFrame, college: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require unique normalized name AND school agreement within draft season."""
    college = college.copy()
    college["season"] = pd.to_numeric(college["season"], errors="coerce")
    college["_name_key"] = college["player_name"].map(normalize_player_name)
    college["_school_key"] = college["team"].map(normalize_school)
    matched_rows = []
    audit_rows = []

    for pick in picks.to_dict("records"):
        year = int(pick["draft_year"])
        alias = pick.get("torvik_name_alias") or pick["nba_player_name"]
        name_key = normalize_player_name(alias)
        school_key = normalize_school(pick["school"])
        season_rows = college[college["season"].eq(year)]
        name_rows = season_rows[season_rows["_name_key"].eq(name_key)]
        exact_rows = name_rows[name_rows["_school_key"].eq(school_key)]

        status = "matched"
        reason = "unique normalized player-name and school match"
        if len(exact_rows) == 1:
            source = exact_rows.iloc[0]
            row = dict(pick)
            row.update({
                "torvik_player_id": str(source["player_id"]),
                "torvik_player_name": source["player_name"],
                "torvik_team": source["team"],
                "season": int(source["season"]),
                "match_basis": reason,
            })
            matched_rows.append(row)
        else:
            status = "unmatched"
            if len(exact_rows) > 1:
                reason = f"ambiguous: {len(exact_rows)} rows share player and school"
            elif len(name_rows):
                reason = "player name found but school did not agree"
            else:
                reason = "no player-name match in the draft-year college season"

        audit_rows.append({
            "draft_year": year,
            "overall_pick": int(pick["overall_pick"]),
            "nba_player_name": pick["nba_player_name"],
            "school": pick["school"],
            "status": status,
            "reason": reason,
        })

    matches = pd.DataFrame(matched_rows)
    audit = pd.DataFrame(audit_rows)
    if not matches.empty:
        if matches.duplicated(["draft_year", "overall_pick"]).any():
            raise ValueError("A draft pick was matched more than once.")
        if matches.duplicated(["torvik_player_id", "season"]).any():
            raise ValueError("A college player-season was assigned to multiple draft picks.")
    return matches, audit


def make_model(name: str):
    if name == "ridge":
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=20.0)),
        ])
    elif name == "random_forest":
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestRegressor(
                n_estimators=500, min_samples_leaf=3, max_features=0.8,
                random_state=42, n_jobs=-1,
            )),
        ])
    elif name == "extra_trees":
        estimator = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", ExtraTreesRegressor(
                n_estimators=500, min_samples_leaf=3, max_features=0.8,
                random_state=42, n_jobs=-1,
            )),
        ])
    else:
        raise ValueError(f"Unknown model: {name}")
    return TransformedTargetRegressor(
        regressor=estimator, func=np.log1p, inverse_func=np.expm1
    )


def score(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    result = {
        "n": int(len(y_true)),
        "mae_pick_slots": float(mean_absolute_error(y_true, y_pred)),
        "rmse_pick_slots": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
    }
    rho = spearmanr(y_true, y_pred).statistic if len(y_true) > 2 else np.nan
    result["spearman_rho"] = float(rho) if pd.notna(rho) else None
    return result


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")



def export_browser_model(estimator, features: list[str], training_rows: int, output_path: Path) -> None:
    """Export the fitted Extra Trees pipeline as JSON for static-browser inference."""
    pipeline = estimator.regressor_
    imputer = pipeline.named_steps["imputer"]
    forest = pipeline.named_steps["model"]
    trees = []
    for fitted_tree in forest.estimators_:
        tree = fitted_tree.tree_
        trees.append({
            "left": tree.children_left.tolist(),
            "right": tree.children_right.tolist(),
            "feature": tree.feature.tolist(),
            "threshold": tree.threshold.tolist(),
            "value": tree.value[:, 0, 0].tolist(),
        })
    indicator = imputer.indicator_
    payload = {
        "model": "Extra Trees",
        "target": "Estimated draft pick number (lower means earlier selection)",
        "features": features,
        "imputer_medians": [
            float(value) if np.isfinite(value) else 0.0
            for value in imputer.statistics_
        ],
        "missing_indicator_features": (
            indicator.features_.astype(int).tolist()
            if indicator is not None else []
        ),
        "trees": trees,
        "training_year": TRAIN_YEAR,
        "holdout_year": HOLDOUT_YEAR,
        "training_rows": int(training_rows),
        "prediction_transform": "expm1(mean(tree predictions on log1p draft pick))",
        "note": "Demo only: trained on 2024 NCAA draft picks; evaluated on 2025. Not an NBA career or role prediction.",
    }
    write_json(output_path, payload)


def export_browser_profiles(
    college: pd.DataFrame,
    matches: pd.DataFrame,
    features: list[str],
    output_path: Path,
) -> None:
    """Export every available 2024/2025 college player-season profile."""
    draft_lookup = {}
    for _, draft_row in matches.iterrows():
        key = (str(draft_row["torvik_player_id"]), int(draft_row["season"]))
        draft_lookup[key] = {
            "draft_year": int(draft_row["draft_year"]),
            "actual_pick": int(draft_row["overall_pick"]),
            "draft_name": str(draft_row["nba_player_name"]),
        }

    profiles = []
    source = college.copy()
    source["player_id"] = source["player_id"].astype(str)
    source["season"] = pd.to_numeric(source["season"], errors="coerce")
    source = source.dropna(subset=["season"])
    source = source.drop_duplicates(["player_id", "season"])
    for _, row in source.iterrows():
        season = int(row["season"])
        key = (str(row["player_id"]), season)
        draft = draft_lookup.get(key)
        profile = {
            "player_id": str(row["player_id"]),
            "name": str(row["player_name"]),
            "school": str(row["team"]),
            "season": season,
            "class_year": str(row.get("class_year", "")),
            "source_role": str(row.get("source_role", "")),
            "draft_year": draft["draft_year"] if draft else None,
            "actual_pick": draft["actual_pick"] if draft else None,
            "draft_name": draft["draft_name"] if draft else None,
        }
        for feature in features:
            value = pd.to_numeric(pd.Series([row.get(feature)]), errors="coerce").iloc[0]
            profile[feature] = float(value) if pd.notna(value) else None
        profiles.append(profile)
    profiles.sort(key=lambda p: (p["name"].casefold(), p["season"], p["school"].casefold()))
    write_json(output_path, {
        "features": features,
        "player_count": len(profiles),
        "seasons": sorted({p["season"] for p in profiles}),
        "players": profiles,
    })


def main() -> None:
    picks = pd.read_csv(PICKS_PATH, dtype={"torvik_name_alias": str})
    college_frames = [pd.read_csv(path) for path in COLLEGE_PATHS]
    college = pd.concat(college_frames, ignore_index=True)
    matches, match_audit = build_verified_matches(picks, college)

    output_dir = ROOT / "data/processed"
    report_dir = ROOT / "reports"
    model_dir = ROOT / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    matches.to_csv(output_dir / "demo_verified_draft_matches.csv", index=False)
    match_audit.to_csv(output_dir / "demo_draft_match_audit.csv", index=False)

    audit_payload = {
        "status": "complete" if len(matches) == len(picks) else "partial",
        "source_rows": int(len(picks)),
        "verified_matches": int(len(matches)),
        "unmatched_picks": int(len(picks) - len(matches)),
        "matches_by_draft_year": {
            str(int(year)): int(count)
            for year, count in matches.groupby("draft_year").size().items()
        } if not matches.empty else {},
        "identity_rule": "unique normalized NBA.com draft player name + school matched to same-year Torvik player-season",
        "nba_person_ids": "not required for draft-slot demo; no NBA career outcomes are joined",
        "sources": sorted(picks["source_url"].dropna().unique().tolist()),
    }
    write_json(report_dir / "demo_match_audit.json", audit_payload)
    print(f"Verified college-to-draft matches: {len(matches)} / {len(picks)}")

    if matches.empty:
        write_json(report_dir / "demo_training_status.json", {
            "status": "blocked", "reason": "No verified college-to-draft matches."
        })
        return

    college["player_id"] = college["player_id"].astype(str)
    college["season"] = pd.to_numeric(college["season"], errors="coerce").astype(int)
    # The Phase 1 input has an intentionally blank draft_year column; retain
    # the verified draft year from the official pick table only.
    college = college.drop(columns=["draft_year"], errors="ignore")
    data = matches.merge(
        college,
        left_on=["torvik_player_id", "season"],
        right_on=["player_id", "season"],
        how="left",
        validate="one_to_one",
    )
    train = data[data["draft_year"].eq(TRAIN_YEAR)].copy()
    holdout = data[data["draft_year"].eq(HOLDOUT_YEAR)].copy()
    if len(train) < 25 or len(holdout) < 25:
        write_json(report_dir / "demo_training_status.json", {
            "status": "blocked",
            "reason": "Need at least 25 matched players in each year for this demo split.",
            "training_rows_2024": int(len(train)),
            "holdout_rows_2025": int(len(holdout)),
        })
        return

    features = [
        column for column in FEATURE_CANDIDATES
        if column in train.columns
        and pd.to_numeric(train[column], errors="coerce").notna().any()
    ]
    if len(features) < 8:
        write_json(report_dir / "demo_training_status.json", {
            "status": "blocked", "reason": "Fewer than eight usable college features."
        })
        return

    X_train = train[features].apply(pd.to_numeric, errors="coerce")
    y_train = pd.to_numeric(train[TARGET], errors="raise").astype(float)
    X_holdout = holdout[features].apply(pd.to_numeric, errors="coerce")
    y_holdout = pd.to_numeric(holdout[TARGET], errors="raise").astype(float)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = []
    for name in ("ridge", "random_forest", "extra_trees"):
        estimator = make_model(name)
        values = cross_val_score(
            estimator, X_train, y_train, cv=cv,
            scoring="neg_mean_absolute_error", n_jobs=1,
        )
        cv_results.append({
            "model": name,
            "cv_mae_mean_pick_slots": float(-values.mean()),
            "cv_mae_std_pick_slots": float(values.std()),
        })
    selected_name = min(
        cv_results, key=lambda item: item["cv_mae_mean_pick_slots"]
    )["model"]

    selected = make_model(selected_name)
    selected.fit(X_train, y_train)
    predictions = np.clip(selected.predict(X_holdout), 1, 60)
    baseline_predictions = np.full(len(y_holdout), float(y_train.median()))

    prediction_frame = holdout[[
        "draft_year", "overall_pick", "nba_player_name", "school",
        "torvik_player_name", "torvik_team",
    ]].copy()
    prediction_frame["predicted_pick"] = predictions.round(2)
    prediction_frame["absolute_error"] = np.abs(
        prediction_frame["overall_pick"] - prediction_frame["predicted_pick"]
    ).round(2)
    prediction_frame["predicted_rank"] = (
        prediction_frame["predicted_pick"].rank(method="first").astype(int)
    )
    prediction_frame.to_csv(
        output_dir / "demo_2025_holdout_predictions.csv", index=False
    )
    joblib.dump(selected, model_dir / "demo_draft_slot_model.joblib")
    browser_dir = ROOT / "site/data"
    browser_dir.mkdir(parents=True, exist_ok=True)
    export_browser_model(selected, features, len(train), browser_dir / "model.json")
    export_browser_profiles(college, matches, features, browser_dir / "players.json")
    write_json(browser_dir / "metrics.json", {
        "holdout_metrics": score(y_holdout, predictions),
        "baseline_metrics": score(y_holdout, baseline_predictions),
        "selected_model": selected_name,
        "training_rows": int(len(train)),
        "holdout_rows": int(len(holdout)),
        "features": features,
    })

    metrics = {
        "status": "trained",
        "model_type": "draft-slot regression demo",
        "target": "overall_pick (lower number means selected earlier)",
        "training_cohort": 2024,
        "holdout_cohort": 2025,
        "training_rows": int(len(train)),
        "holdout_rows": int(len(holdout)),
        "features": features,
        "selected_model": selected_name,
        "cross_validation": cv_results,
        "holdout_metrics": score(y_holdout, predictions),
        "median_baseline_metrics": score(y_holdout, baseline_predictions),
        "caveat": (
            "One draft class trains the model and one draft class is the holdout. "
            "This small two-cohort demo predicts draft selection slot, not NBA career "
            "minutes, player quality, or future NBA role. It is not a robust generalization claim."
        ),
    }
    write_json(report_dir / "demo_training_metrics.json", metrics)
    write_json(report_dir / "demo_training_status.json", {
        "status": "trained", "selected_model": selected_name,
        "training_rows": int(len(train)), "holdout_rows": int(len(holdout)),
    })
    print(json.dumps({
        "selected_model": selected_name,
        "training_rows": len(train),
        "holdout_rows": len(holdout),
        "holdout_mae_pick_slots": metrics["holdout_metrics"]["mae_pick_slots"],
        "baseline_mae_pick_slots": metrics["median_baseline_metrics"]["mae_pick_slots"],
    }, indent=2))


if __name__ == "__main__":
    main()
