"""Cluster-facility feature construction and pseudo-labeling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def create_cluster_facility_pairs(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """Create the full c-by-n cluster-facility feature table."""
    rows = []

    for _, cluster in clusters.iterrows():
        cluster_xy = np.array([cluster["center_x"], cluster["center_y"]])

        for _, facility in facilities.iterrows():
            facility_xy = np.array([facility["x"], facility["y"]])
            distance = float(np.linalg.norm(facility_xy - cluster_xy))
            total_demand = float(cluster["total_demand"])
            capacity = float(facility["capacity"])

            rows.append(
                {
                    "cluster_id": int(cluster["cluster_id"]),
                    "facility_id": int(facility["facility_id"]),
                    "distance": distance,
                    "service_cost": distance * total_demand,
                    "total_demand": total_demand,
                    "avg_delivery_frequency": cluster["avg_delivery_frequency"],
                    "avg_service_priority": cluster["avg_service_priority"],
                    "opening_cost": facility["opening_cost"],
                    "capacity": capacity,
                    "capacity_gap": capacity - total_demand,
                    "capacity_ratio": total_demand / capacity,
                }
            )

    pairs = pd.DataFrame(rows)
    pairs.to_csv(output_dir / "cluster_facility_pairs.csv", index=False)
    return pairs


def add_pseudo_labels(pairs: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Label one best load-aware heuristic facility per cluster as a target.

    Raw service cost can dominate every other term because it is distance times
    cluster demand. Scores are therefore normalized inside each cluster before
    combining distance, cost, capacity, and service criticality signals.
    """
    labeled = pairs.copy()
    labeled["heuristic_score"] = 0.0
    labeled["label"] = 0

    for cluster_id, group in labeled.groupby("cluster_id"):
        normalized = group.copy()

        for column in ["distance", "service_cost", "opening_cost", "capacity_ratio"]:
            min_value = normalized[column].min()
            max_value = normalized[column].max()
            denominator = max(max_value - min_value, 1e-9)
            normalized[f"{column}_norm"] = (normalized[column] - min_value) / denominator

        priority_weight = normalized["avg_service_priority"] / 3
        frequency_weight = normalized["avg_delivery_frequency"] / 7
        overload_depth = (
            (normalized["total_demand"] - normalized["capacity"]).clip(lower=0)
            / normalized["total_demand"]
        )
        spare_capacity_ratio = (
            normalized["capacity_gap"].clip(lower=0) / normalized["capacity"]
        )

        score = (
            (0.55 + 0.20 * priority_weight) * normalized["distance_norm"]
            + 0.30 * normalized["service_cost_norm"]
            + 0.35 * normalized["opening_cost_norm"]
            + (0.20 + 0.15 * frequency_weight) * normalized["capacity_ratio_norm"]
            + 5.0 * overload_depth
            - 0.05 * spare_capacity_ratio
        )
        labeled.loc[group.index, "heuristic_score"] = score

    best_indices = labeled.groupby("cluster_id")["heuristic_score"].idxmin()
    labeled.loc[best_indices, "label"] = 1

    labeled.to_csv(output_dir / "cluster_facility_pairs_labeled.csv", index=False)
    return labeled
