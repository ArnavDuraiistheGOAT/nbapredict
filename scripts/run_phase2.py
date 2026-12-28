"""Run Phase 2 archetype fitting.

Default behavior refuses to fit unless draft years exist, so the time split
(fit on 2014-2021 classes) is enforced. Use --exploratory only for local
inspection of single-season data; its outputs are NOT validated.

Example:
    python scripts/run_phase1.py --input data/processed/college_player_seasons_draft_matched.csv && python scripts/run_phase2.py --input artifacts/phase1/college_features_unscaled.csv
    python scripts/run_phase1.py --input data/processed/college_2025_phase1.csv && python scripts/run_phase2.py --input artifacts/phase1/college_features_unscaled.csv --exploratory
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from draft_archetypes.phase2 import (  # noqa: E402
    CLUSTER_FEATURES, cluster_profiles, fit_archetype_model, size_confounding_report,
)

LOGGER = logging.getLogger("draft_archetypes.run_phase2")


def select_fit_rows(df: pd.DataFrame, min_year: int, max_year: int,
                    exploratory: bool) -> tuple[pd.DataFrame, str]:
    if exploratory:
        return df, "EXPLORATORY: all rows, not time-validated"
    if "draft_year" not in df or df["draft_year"].notna().sum() == 0:
        raise SystemExit("No draft_year values found. Approve matches in "
                         "data/draft_match_overrides.csv and rebuild, or pass --exploratory.")
    mask = df["draft_year"].between(min_year, max_year)
    if mask.sum() == 0:
        raise SystemExit(f"No rows with draft_year in {min_year}-{max_year}.")
    return df[mask].copy(), f"time-split fit on draft classes {min_year}-{max_year}"


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2: UMAP + GMM archetypes.")
    p.add_argument("--input", required=True, help="Phase 1 feature table, e.g. artifacts/phase1/college_features_unscaled.csv")
    p.add_argument("--out", default="artifacts/phase2")
    p.add_argument("--fit-min-draft-year", type=int, default=2014)
    p.add_argument("--fit-max-draft-year", type=int, default=2021)
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--exploratory", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    raw = pd.read_csv(args.input)
    df = raw.reset_index(drop=True)
    fit_df, mode = select_fit_rows(df, args.fit_min_draft_year, args.fit_max_draft_year,
                                   args.exploratory)
    LOGGER.info("Fit mode: %s (%d rows)", mode, len(fit_df))

    model = fit_archetype_model(fit_df, features=CLUSTER_FEATURES,
                                k_range=range(args.k_min, args.k_max + 1))
    model.audit["mode"] = mode

    probs = model.predict_proba(df)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    membership = pd.concat([df[["player_id", "player_name", "season"]].reset_index(drop=True),
                            probs.reset_index(drop=True)], axis=1)
    membership.to_csv(out / "archetype_memberships.csv", index=False)
    model.selection.to_csv(out / "gmm_selection.csv", index=False)
    cluster_profiles(probs, df, CLUSTER_FEATURES).to_csv(out / "cluster_profiles.csv")
    size_confounding_report(probs, df).to_csv(out / "size_confounding.csv", index=False)
    joblib.dump(model, out / "archetype_model.joblib")
    (out / "phase2_audit.json").write_text(json.dumps(model.audit, indent=2, default=str))
    LOGGER.info("Chosen k=%d; wrote artifacts to %s", model.chosen_k, out)


if __name__ == "__main__":
    main()
