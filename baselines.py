"""Greedy baselines on reduced Top-K candidate sets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def run_greedy_baseline(
    topk: pd.DataFrame,
    facilities: pd.DataFrame,
    output_dir: Path,
    method_name: str,
    score_column: str,
    prefer_high_score: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign each cluster to one candidate and compute cost/load metrics."""
    sorted_topk = topk.sort_values(
        ["cluster_id", score_column],
        ascending=[True, not prefer_high_score],
    )
    assignments = sorted_topk.groupby("cluster_id", as_index=False).first()

    open_facility_ids = sorted(assignments["facility_id"].unique())
    total_service_cost = float(assignments["service_cost"].sum())
    total_opening_cost = float(
        facilities[facilities["facility_id"].isin(open_facility_ids)][
            "opening_cost"
        ].sum()
    )
    total_cost = total_service_cost + total_opening_cost

    facility_loads = (
        facilities[["facility_id", "capacity"]]
        .merge(
            assignments.groupby("facility_id", as_index=False)["total_demand"].sum(),
            on="facility_id",
            how="left",
        )
        .rename(columns={"total_demand": "load"})
    )
    facility_loads["load"] = facility_loads["load"].fillna(0)
    facility_loads["is_open"] = facility_loads["facility_id"].isin(open_facility_ids)
    facility_loads["unused_capacity"] = facility_loads["capacity"] - facility_loads["load"]
    facility_loads["utilization"] = facility_loads["load"] / facility_loads["capacity"]
    facility_loads["is_overloaded"] = facility_loads["load"] > facility_loads["capacity"]

    load_variance = float(np.var(facility_loads["load"], ddof=0))
    overloaded_facilities = int(facility_loads["is_overloaded"].sum())

    summary = pd.DataFrame(
        [
            {
                "method": method_name,
                "total_service_cost": total_service_cost,
                "total_opening_cost": total_opening_cost,
                "total_cost": total_cost,
                "load_variance": load_variance,
                "overloaded_facilities": overloaded_facilities,
                "number_open_facilities": len(open_facility_ids),
            }
        ]
    )

    summary.to_csv(output_dir / f"greedy_{method_name}_baseline.csv", index=False)
    facility_loads.to_csv(output_dir / f"facility_loads_{method_name}.csv", index=False)

    return summary, facility_loads


def run_load_aware_greedy_baseline(
    topk: pd.DataFrame,
    facilities: pd.DataFrame,
    output_dir: Path,
    method_name: str = "load_aware_ml_topk",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign clusters sequentially while penalizing load concentration.

    This baseline uses the ML Top-K feasible space but does not blindly choose
    the highest ML score. It trades off service cost, opening cost, current
    facility utilization, and overload risk.
    """
    facility_lookup = facilities.set_index("facility_id")
    loads = {int(facility_id): 0.0 for facility_id in facilities["facility_id"]}
    open_facilities: set[int] = set()
    assignment_rows = []

    cluster_order = (
        topk[["cluster_id", "total_demand"]]
        .drop_duplicates()
        .sort_values("total_demand", ascending=False)
    )

    for _, cluster in cluster_order.iterrows():
        cluster_id = int(cluster["cluster_id"])
        candidates = topk[topk["cluster_id"] == cluster_id]

        best_candidate = None
        best_score = float("inf")

        for _, candidate in candidates.iterrows():
            facility_id = int(candidate["facility_id"])
            capacity = float(facility_lookup.loc[facility_id, "capacity"])
            projected_load = loads[facility_id] + float(candidate["total_demand"])
            utilization = projected_load / capacity

            opening_term = 0.0
            if facility_id not in open_facilities:
                opening_term = 0.35 * float(facility_lookup.loc[facility_id, "opening_cost"])

            overload_penalty = 0.0
            if projected_load > capacity:
                overload_penalty = 2500.0 * ((projected_load - capacity) / capacity)

            utilization_penalty = 900.0 * utilization**2
            ml_bonus = 250.0 * float(candidate["ml_score"])

            score = (
                float(candidate["service_cost"])
                + opening_term
                + utilization_penalty
                + overload_penalty
                - ml_bonus
            )

            if score < best_score:
                best_score = score
                best_candidate = candidate

        if best_candidate is None:
            raise ValueError(f"No candidate facility found for cluster {cluster_id}")

        assigned_facility = int(best_candidate["facility_id"])
        loads[assigned_facility] += float(best_candidate["total_demand"])
        open_facilities.add(assigned_facility)
        assignment_rows.append(best_candidate)

    assignments = pd.DataFrame(assignment_rows)
    total_service_cost = float(assignments["service_cost"].sum())
    total_opening_cost = float(
        facilities[facilities["facility_id"].isin(open_facilities)]["opening_cost"].sum()
    )
    total_cost = total_service_cost + total_opening_cost

    facility_loads = facilities[["facility_id", "capacity"]].copy()
    facility_loads["load"] = facility_loads["facility_id"].map(loads).fillna(0.0)
    facility_loads["is_open"] = facility_loads["facility_id"].isin(open_facilities)
    facility_loads["unused_capacity"] = facility_loads["capacity"] - facility_loads["load"]
    facility_loads["utilization"] = facility_loads["load"] / facility_loads["capacity"]
    facility_loads["is_overloaded"] = facility_loads["load"] > facility_loads["capacity"]

    summary = pd.DataFrame(
        [
            {
                "method": method_name,
                "total_service_cost": total_service_cost,
                "total_opening_cost": total_opening_cost,
                "total_cost": total_cost,
                "load_variance": float(np.var(facility_loads["load"], ddof=0)),
                "overloaded_facilities": int(facility_loads["is_overloaded"].sum()),
                "number_open_facilities": len(open_facilities),
            }
        ]
    )

    summary.to_csv(output_dir / f"greedy_{method_name}_baseline.csv", index=False)
    facility_loads.to_csv(output_dir / f"facility_loads_{method_name}.csv", index=False)

    return summary, facility_loads
