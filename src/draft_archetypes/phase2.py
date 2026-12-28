"""Phase 2: UMAP embedding and soft archetype clustering with Gaussian mixtures.

Leakage rule: the preprocessor, UMAP reducer, GMM, and any visualization
reducer are fit only on the rows passed to ``fit_archetype_model``. Everything
else (held-out classes, new prospects) goes through ``transform`` or
``predict_proba`` only.

Why GMM instead of HDBSCAN as the primary model: the product needs soft
memberships ("60% 3&D Wing, 40% Movement Shooter"). HDBSCAN returns hard labels
and outlier scores, so it is kept as an optional diagnostic, not the default.

Caveat: UMAP output is not Gaussian. BIC computed on the UMAP embedding keeps
falling as k grows, so it over-splits (diagnosed on synthetic data: BIC picked 5
clusters for 3 true groups while silhouette peaked at 3). For that reason k is
selected by BIC in the scaled feature space, where the Gaussian assumption is far
closer, and the UMAP-space GMM is fit at that k. The two spaces' labels are
compared with ARI and reported in the audit.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
import umap
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .phase1 import FeaturePreprocessor

LOGGER = logging.getLogger("draft_archetypes.phase2")

# Skill-only features. Size and SOS are excluded so archetypes describe what
# players do; size is checked afterwards for confounding (see size_confounding_report).
CLUSTER_FEATURES = [
    "usg_pct", "ast_pct", "tov_pct", "three_pa_rate", "rim_att_rate",
    "ft_rate", "ft_pct", "stl_pct", "blk_pct", "oreb_pct", "dreb_pct",
    "bpm", "obpm", "dbpm",
    "points_per100", "assists_per100", "turnovers_per100",
    "rebounds_per100", "steals_per100", "blocks_per100",
]


@dataclass
class ArchetypeModel:
    preprocessor: FeaturePreprocessor
    cluster_umap: umap.UMAP
    gmm: GaussianMixture
    viz_umap: umap.UMAP | None
    selection: pd.DataFrame
    chosen_k: int
    audit: dict = field(default_factory=dict)

    def embed(self, df: pd.DataFrame) -> np.ndarray:
        """Project rows into the clustering embedding without refitting anything."""
        return self.cluster_umap.transform(self.preprocessor.transform(df))

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """Soft archetype memberships; each row sums to 1."""
        probs = self.gmm.predict_proba(self.embed(df))
        cols = [f"archetype_{k}" for k in range(self.chosen_k)]
        return pd.DataFrame(probs, index=df.index, columns=cols)

    def viz_coords(self, df: pd.DataFrame) -> np.ndarray:
        """2D coordinates for the scout-facing scatter plot (Phase 5)."""
        if self.viz_umap is None:
            raise RuntimeError("Model was fit with viz=False.")
        return self.viz_umap.transform(self.preprocessor.transform(df))


def fit_archetype_model(
    train: pd.DataFrame,
    *,
    features: Iterable[str] = CLUSTER_FEATURES,
    k_range: Iterable[int] = range(2, 9),
    n_components: int = 5,
    n_neighbors: int = 30,
    min_dist: float = 0.0,
    metric: str = "euclidean",
    covariance_type: str = "full",
    min_cluster_share: float = 0.05,
    scaler: str = "robust",
    selection_space: str = "scaled",
    viz: bool = True,
    random_state: int = 42,
) -> ArchetypeModel:
    """Fit preprocessing, UMAP, and GMM on training rows only.

    Hyperparameter notes:
      n_neighbors: 30 balances local and global structure for ~5k player-seasons.
        Smaller values fragment roles into micro-clusters; larger values wash out
        distinct styles.
      min_dist=0.0: packs points tightly, which suits clustering. Use 0.1 or more
        for visualization (handled by the separate 2D reducer).
      metric="euclidean": applied after RobustScaler, so distances are meaningful.
        Cosine is a reasonable alternative if profile shape matters more than magnitude.
      n_components=5: enough dimensions to keep structure for the GMM; 2D distorts
        density too much to use for soft memberships.
    """
    features = list(features)
    if len(train) <= n_neighbors:
        raise ValueError(f"Need more than n_neighbors={n_neighbors} training rows; got {len(train)}.")

    prep = FeaturePreprocessor(scaler=scaler, features=features).fit(train)
    X = prep.transform(train)

    cluster_umap = umap.UMAP(
        n_neighbors=n_neighbors, min_dist=min_dist, metric=metric,
        n_components=n_components, random_state=random_state,
    )
    Z = cluster_umap.fit_transform(X)

    if selection_space not in {"scaled", "umap"}:
        raise ValueError("selection_space must be 'scaled' or 'umap'")
    sel_X = X if selection_space == "scaled" else Z
    selection = select_gmm(sel_X, k_range, covariance_type, min_cluster_share, random_state)
    chosen_k = choose_k(selection, min_cluster_share)
    gmm = GaussianMixture(
        n_components=chosen_k, covariance_type=covariance_type,
        n_init=10, random_state=random_state,
    ).fit(Z)
    scaled_gmm = GaussianMixture(
        n_components=chosen_k, covariance_type=covariance_type,
        n_init=10, random_state=random_state,
    ).fit(X)
    agreement_ari = adjusted_rand_score(gmm.predict(Z), scaled_gmm.predict(X))

    viz_umap = None
    if viz:
        viz_umap = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, n_components=2,
                             metric=metric, random_state=random_state).fit(X)

    stability = stability_ari(Z, chosen_k, covariance_type, random_state=random_state)
    audit = {
        "fit_rows": int(len(train)),
        "fit_players": int(train["player_id"].nunique()) if "player_id" in train else None,
        "features_used": prep.features_,
        "features_dropped_for_missingness": prep.dropped_features_,
        "umap": {"n_neighbors": n_neighbors, "min_dist": min_dist, "metric": metric,
                 "n_components": n_components},
        "gmm": {"covariance_type": covariance_type, "chosen_k": chosen_k,
                "min_cluster_share": min_cluster_share},
        "k_selection_space": selection_space,
        "seed_stability_ari_mean": round(stability, 3),
        "umap_vs_scaled_label_ari": round(float(agreement_ari), 3),
        "note": "All fitted objects use training rows only. Labels are placeholders until named.",
    }
    return ArchetypeModel(prep, cluster_umap, gmm, viz_umap, selection, chosen_k, audit)


def select_gmm(Z: np.ndarray, k_range: Iterable[int], covariance_type: str,
               min_cluster_share: float, random_state: int) -> pd.DataFrame:
    """Score each candidate k with BIC, AIC, silhouette, and smallest cluster share."""
    rows = []
    for k in k_range:
        gmm = GaussianMixture(n_components=k, covariance_type=covariance_type,
                              n_init=5, random_state=random_state).fit(Z)
        labels = gmm.predict(Z)
        shares = np.bincount(labels, minlength=k) / len(labels)
        sil = np.nan
        if len(np.unique(labels)) > 1:
            sil = silhouette_score(Z, labels, sample_size=min(3000, len(Z)),
                                   random_state=random_state)
        rows.append({"k": k, "bic": gmm.bic(Z), "aic": gmm.aic(Z),
                     "silhouette": sil, "min_share": shares.min(),
                     "converged": bool(gmm.converged_)})
    return pd.DataFrame(rows)


def choose_k(selection: pd.DataFrame, min_share_floor: float = 0.05) -> int:
    """Lowest BIC among converged solutions with no tiny clusters.

    Silhouette is reported but not used to pick k: it tends to favor fewer,
    larger clusters, which hides the role distinctions we want to keep.
    """
    eligible = selection[(selection["converged"]) & (selection["min_share"] >= min_share_floor)]
    if eligible.empty:
        raise ValueError("No converged k satisfies the minimum cluster-share floor.")
    return int(eligible.loc[eligible["bic"].idxmin(), "k"])


def stability_ari(Z: np.ndarray, k: int, covariance_type: str,
                  seeds: Iterable[int] = (0, 1, 2, 3, 4), random_state: int = 42) -> float:
    """Mean pairwise adjusted Rand index across GMM seeds. Near 1.0 means stable."""
    labels = [GaussianMixture(k, covariance_type=covariance_type, n_init=3,
                              random_state=s).fit(Z).predict(Z) for s in seeds]
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]))


def cluster_profiles(probs: pd.DataFrame, df: pd.DataFrame,
                     features: Iterable[str]) -> pd.DataFrame:
    """Membership-weighted feature means, z-scored against the training population.

    Read these to name archetypes (e.g., high 3PA rate + high ft_rate + low rim rate
    suggests a perimeter scorer). Weighting by probability uses every player
    rather than only hard assignments.
    """
    features = [f for f in features if f in df.columns]
    x = df[features].apply(pd.to_numeric, errors="coerce")
    pop_mean, pop_std = x.mean(), x.std().replace(0, np.nan)
    rows = {}
    for col in probs.columns:
        w = probs[col].values
        mask = x.notna().values
        w_mat = np.where(mask, w[:, None], 0.0)
        filled = np.where(mask, x.fillna(0).values, 0.0)
        weighted_mean = (w_mat * filled).sum(axis=0) / np.maximum(w_mat.sum(axis=0), 1e-12)
        rows[col] = pd.Series(weighted_mean, index=features)
    means = pd.DataFrame(rows)
    z = means.sub(pop_mean, axis=0).div(pop_std, axis=0)
    z.loc["soft_player_count"] = probs.sum().values
    return z.T


def size_confounding_report(probs: pd.DataFrame, df: pd.DataFrame,
                            size_cols: Iterable[str] = ("height_in",),
                            threshold: float = 0.4) -> pd.DataFrame:
    """Flag archetypes whose membership tracks height (Spearman rank correlation).

    A high correlation means the archetype may be a size proxy. That is not
    automatically wrong (rim protection depends on size), but it needs a
    deliberate decision before the archetype is used.
    """
    rows = []
    for col in probs.columns:
        for s in size_cols:
            if s not in df.columns:
                continue
            ok = df[s].notna()
            if ok.sum() < 30:
                continue
            rho, p = spearmanr(probs.loc[ok, col], df.loc[ok, s])
            rows.append({"archetype": col, "size_col": s, "spearman_rho": round(rho, 3),
                         "p_value": p, "size_flag": abs(rho) >= threshold})
    return pd.DataFrame(rows)
