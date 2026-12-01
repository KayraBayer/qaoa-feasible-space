"""Supervised ML candidate scoring for cluster-facility pairs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "distance",
    "service_cost",
    "total_demand",
    "avg_delivery_frequency",
    "avg_service_priority",
    "opening_cost",
    "capacity",
    "capacity_gap",
    "capacity_ratio",
]


def train_candidate_scoring_model(
    labeled_pairs: pd.DataFrame,
    seed: int,
    output_dir: Path,
) -> tuple[RandomForestClassifier, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train a RandomForestClassifier and save metrics and feature importance."""
    x = labeled_pairs[FEATURE_COLUMNS]
    y = labeled_pairs["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        # Keep the evaluation split fixed across datasets for reproducible
        # metrics, independent of each dataset's synthetic-data seed.
        random_state=0,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=seed,
        class_weight="balanced_subsample",
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    metrics = pd.DataFrame(
        [
            {
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1_score": f1_score(y_test, predictions, zero_division=0),
            }
        ]
    )
    metrics.to_csv(output_dir / "ml_metrics.csv", index=False)

    feature_importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    scored_pairs = labeled_pairs.copy()
    scored_pairs["ml_score"] = model.predict_proba(scored_pairs[FEATURE_COLUMNS])[:, 1]

    print("ML scoring metrics")
    print(f"  accuracy  = {metrics.loc[0, 'accuracy']:.3f}")
    print(f"  precision = {metrics.loc[0, 'precision']:.3f}")
    print(f"  recall    = {metrics.loc[0, 'recall']:.3f}")
    print(f"  f1_score  = {metrics.loc[0, 'f1_score']:.3f}")

    return model, scored_pairs, metrics, feature_importance
