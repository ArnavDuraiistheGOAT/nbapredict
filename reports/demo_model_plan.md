# 2024–2025 demo model

## Scope

This demo uses official NBA.com 2024 and 2025 draft results and the matching
2024 and 2025 Torvik college player-season exports. It does not depend on
2010–2023 college data or NBA career-outcome endpoints.

## Identity matching

A draft pick is matched only when there is exactly one player-season in the
same draft-year college file with both:
- a normalized player-name match (including punctuation, accents, and known
  nickname/official-name alias handling); and
- a normalized school match.

The curated draft source table contains 89 NCAA-drafted players represented
in the official draft pages. Non-college and international/G League picks are
not included in this college-stat model. Unmatched or ambiguous candidates
are reported rather than guessed. The NBA.com draft pages are retained in
each source row.

## Model target and split

- Target: overall draft pick number (lower means selected earlier).
- Training: 2024 draft class.
- Chronological holdout: 2025 draft class.
- Features: college production, efficiency, playmaking, defensive/rebounding
  rates, height, games, and minutes per game where present.
- Candidate models: regularized Ridge, Random Forest, and Extra Trees.
- Selection: 5-fold cross-validation within the 2024 class, using MAE.
- Final evaluation: one-time evaluation on the 2025 class, with a median-pick
  baseline.

## Important limitation

This is a small two-class demo of predicting draft slot from college profiles.
It is not an NBA career-minutes model, an NBA role predictor, or evidence that
the model generalizes to other draft years. The 2024/2025 classes do not provide
complete three-year NBA career labels. NBA person IDs are not required for
this draft-slot target and are not fabricated.
