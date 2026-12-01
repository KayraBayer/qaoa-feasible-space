"""ML-based and nearest-distance Top-K filtering."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


TOPK_COLUMNS = [
    "cluster_id",
    "facility_id",
    "ml_score",
    "distance",
    "service_cost",
    "opening_cost",
    "capacity",
    "total_demand",
    "capacity_gap",
]


def create_ml_topk(
    scored_pairs: pd.DataFrame,
    top_k: int,
    output_dir: Path,
) -> pd.DataFrame:
    """Select Top-K facilities per cluster by ML probability score."""
    topk = (
        scored_pairs.sort_values(
            ["cluster_id", "ml_score", "distance"],
            ascending=[True, False, True],
        )
        .groupby("cluster_id", as_index=False)
        .head(top_k)
        .reset_index(drop=True)
    )

    topk[TOPK_COLUMNS].to_csv(output_dir / "ml_topk_facilities.csv", index=False)
    return topk[TOPK_COLUMNS]


def create_nearest_topk(
    scored_pairs: pd.DataFrame,
    top_k: int,
    output_dir: Path,
) -> pd.DataFrame:
    """Select Top-K facilities per cluster by nearest distance."""
    topk = (
        scored_pairs.sort_values(["cluster_id", "distance"])
        .groupby("cluster_id", as_index=False)
        .head(top_k)
        .reset_index(drop=True)
    )

    topk[TOPK_COLUMNS].to_csv(output_dir / "nearest_topk_facilities.csv", index=False)
    return topk[TOPK_COLUMNS]


def compare_topk_sets(
    ml_topk: pd.DataFrame,
    nearest_topk: pd.DataFrame,
    top_k: int,
    output_dir: Path,
) -> pd.DataFrame:
    """Compare aggregate quality and overlap of two Top-K candidate sets."""
    ml_pairs = set(zip(ml_topk["cluster_id"], ml_topk["facility_id"]))
    nearest_pairs = set(zip(nearest_topk["cluster_id"], nearest_topk["facility_id"]))
    overlap_ratio = len(ml_pairs & nearest_pairs) / len(ml_pairs)

    rows = []
    for method, table in [
        ("ml_topk", ml_topk),
        ("nearest_topk", nearest_topk),
    ]:
        rows.append(
            {
                "selection_method": method,
                "K": top_k,
                "average_distance": table["distance"].mean(),
                "average_service_cost": table["service_cost"].mean(),
                "average_capacity_gap": table["capacity_gap"].mean(),
                "overloaded_candidate_pairs": int(
                    (table["capacity"] < table["total_demand"]).sum()
                ),
                "overlap_ratio_between_methods": overlap_ratio,
            }
        )

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "topk_comparison.csv", index=False)
    return comparison
