import numpy as np
import pandas as pd
import pytest

from draft_archetypes.phase2 import (
    CLUSTER_FEATURES, choose_k, cluster_profiles, fit_archetype_model,
    size_confounding_report,
)
from draft_archetypes.phase1 import FeaturePreprocessor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_phase2 import select_fit_rows  # noqa: E402


def make_synthetic(n_per=150, seed=0, shift=0.0):
    """Three well-separated style archetypes across the skill features."""
    rng = np.random.default_rng(seed)
    centers = np.array([
        [0.30, 0.25, 0.10] + [0.5] * 17,
        [0.12, 0.08, 0.05] + [-0.5] * 17,
        [0.20, 0.15, 0.20] + [0.0] * 17,
    ])
    frames = []
    for c_i, c in enumerate(centers):
        vals = rng.normal(loc=c, scale=0.02, size=(n_per, len(c)))
        vals = np.column_stack([vals[:, :3] * 1.0] + [vals[:, 3:] * 10 + 0.0])
        frames.append(vals)
    X = np.vstack(frames) + shift
    cols = CLUSTER_FEATURES
    df = pd.DataFrame(X[:, :len(cols)], columns=cols)
    df.insert(0, "player_id", np.arange(len(df)))
    df["height_in"] = rng.normal(78, 2, len(df))
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.fixture(scope="module")
def fitted():
    df = make_synthetic(seed=1)
    train = df.iloc[:360].copy()
    model = fit_archetype_model(train, k_range=range(2, 6), n_components=3,
                                n_neighbors=15, viz=False, random_state=7)
    return model, df


def test_gmm_selects_three_archetypes(fitted):
    model, _ = fitted
    assert model.chosen_k == 3
    assert model.audit["k_selection_space"] == "scaled"


def test_umap_space_bic_is_not_used_for_k(fitted):
    """Regression: BIC on the UMAP embedding over-splits (5 instead of 3 on this data)."""
    model, _ = fitted
    assert model.audit["k_selection_space"] == "scaled"
    assert model.audit["umap_vs_scaled_label_ari"] > 0.8


def test_soft_probabilities_sum_to_one(fitted):
    model, df = fitted
    probs = model.predict_proba(df.iloc[360:])
    np.testing.assert_allclose(probs.sum(axis=1).values, 1.0, atol=1e-6)
    assert (probs.values >= 0).all()


def test_holdout_does_not_refit_preprocessor(fitted):
    model, df = fitted
    center_before = model.preprocessor.scaler_.center_.copy()
    scale_before = model.preprocessor.scaler_.scale_.copy()
    shifted = df.iloc[360:].copy()
    shifted[CLUSTER_FEATURES] += 5.0  # a very different class must not change the scaler
    model.predict_proba(shifted)
    np.testing.assert_array_equal(model.preprocessor.scaler_.center_, center_before)
    np.testing.assert_array_equal(model.preprocessor.scaler_.scale_, scale_before)


def test_too_few_rows_raises():
    df = make_synthetic(n_per=5, seed=2)
    with pytest.raises(ValueError):
        fit_archetype_model(df, n_neighbors=30, viz=False)


def test_choose_k_respects_min_share_floor():
    sel = pd.DataFrame({
        "k": [2, 3, 4], "bic": [100.0, 90.0, 95.0],
        "silhouette": [0.3, 0.2, 0.4], "min_share": [0.5, 0.01, 0.2],
        "converged": [True, True, True],
    })
    assert choose_k(sel, min_share_floor=0.05) == 4


def test_profiles_and_size_report_have_expected_shape(fitted):
    model, df = fitted
    probs = model.predict_proba(df)
    prof = cluster_profiles(probs, df, CLUSTER_FEATURES)
    assert prof.shape[0] == model.chosen_k
    assert "soft_player_count" in prof.columns
    rep = size_confounding_report(probs, df)
    assert set(rep.columns) >= {"archetype", "spearman_rho", "size_flag"}


def test_runner_refuses_fit_without_draft_years():
    df = pd.DataFrame({"player_id": [1, 2], "draft_year": [pd.NA, pd.NA]})
    with pytest.raises(SystemExit):
        select_fit_rows(df, 2014, 2021, exploratory=False)


def test_runner_filters_to_training_classes():
    df = pd.DataFrame({"player_id": [1, 2, 3], "draft_year": [2013, 2016, 2022]})
    fit_df, mode = select_fit_rows(df, 2014, 2021, exploratory=False)
    assert fit_df["player_id"].tolist() == [2]
    assert "time-split" in mode


def test_preprocessor_accepts_explicit_feature_list():
    df = make_synthetic(seed=3)
    prep = FeaturePreprocessor(features=CLUSTER_FEATURES[:6]).fit(df)
    assert prep.features_ == CLUSTER_FEATURES[:6]
