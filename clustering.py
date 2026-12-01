"""Demand-weighted customer clustering."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans


def cluster_customers(
    customers: pd.DataFrame,
    num_clusters: int,
    seed: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster customer coordinates using demand as K-Means sample weights."""
    coordinates = customers[["x", "y"]].to_numpy()
    demand_weights = customers["demand"].to_numpy()

    model = KMeans(n_clusters=num_clusters, random_state=seed, n_init=10)
    cluster_labels = model.fit_predict(coordinates, sample_weight=demand_weights)

    clustered_customers = customers.copy()
    clustered_customers["cluster_id"] = cluster_labels

    rows = []
    for cluster_id in range(num_clusters):
        members = clustered_customers[clustered_customers["cluster_id"] == cluster_id]
        rows.append(
            {
                "cluster_id": cluster_id,
                "center_x": model.cluster_centers_[cluster_id, 0],
                "center_y": model.cluster_centers_[cluster_id, 1],
                "total_demand": members["demand"].sum(),
                "avg_delivery_frequency": members["delivery_frequency"].mean(),
                "avg_service_priority": members["service_priority"].mean(),
                "number_of_customers": len(members),
            }
        )

    clusters = pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)
    clusters.to_csv(output_dir / "clusters.csv", index=False)

    return clustered_customers, clusters
