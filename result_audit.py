"""Audit QAOA results against honest classical baselines.

This script is intentionally separate from the Qiskit experiment. It uses the
already generated small_qaoa_demo outputs to answer a stricter question:

Did QAOA beat the best classical baseline or just one weaker baseline?
"""

from __future__ import annotations

import itertools
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DATASET_NAME = "small_qaoa_demo"
DATA_DIR = Path("outputs") / DATASET_NAME


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Audit QAOA result quality.")
    parser.add_argument(
        "--dataset",
        default=DATASET_NAME,
        help="Dataset folder under outputs/ to audit.",
    )
    return parser.parse_args()


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the reduced small instance."""
    clusters = pd.read_csv(data_dir / "clusters.csv")
    facilities = pd.read_csv(data_dir / "facilities.csv")
    topk = pd.read_csv(data_dir / "ml_topk_facilities.csv")
    return clusters, facilities, topk


def evaluate_assignment(
    assignment_rows: list[dict],
    facilities: pd.DataFrame,
    method: str,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Evaluate service cost, opening cost, load variance, and feasibility."""
    assignments = pd.DataFrame(assignment_rows)
    open_facilities = sorted(assignments["facility_id"].astype(int).unique())

    total_service_cost = float(assignments["service_cost"].sum())
    total_opening_cost = float(
        facilities[facilities["facility_id"].isin(open_facilities)]["opening_cost"].sum()
    )

    loads = facilities[["facility_id", "capacity"]].copy()
    demand_by_facility = (
        assignments.groupby("facility_id", as_index=False)["total_demand"].sum()
    )
    loads = loads.merge(demand_by_facility, on="facility_id", how="left")
    loads = loads.rename(columns={"total_demand": "load"})
    loads["load"] = loads["load"].fillna(0.0)
    loads["method"] = method
    loads["is_open"] = loads["facility_id"].isin(open_facilities)
    loads["unused_capacity"] = loads["capacity"] - loads["load"]
    loads["utilization"] = loads["load"] / loads["capacity"]
    loads["is_overloaded"] = loads["load"] > loads["capacity"]

    summary = {
        "method": method,
        "total_cost": total_service_cost + total_opening_cost,
        "service_cost": total_service_cost,
        "opening_cost": total_opening_cost,
        "load_variance": float(np.var(loads["load"], ddof=0)),
        "overloaded_facilities": int(loads["is_overloaded"].sum()),
        "open_facilities": " ".join(map(str, open_facilities)),
        "feasible": True,
    }

    assignments = assignments.copy()
    assignments["method"] = method

    return summary, assignments, loads


def enumerate_exact_feasible_solutions(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Enumerate all feasible Top-K cluster assignments for the small instance."""
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())
    choices_by_cluster = {
        cluster_id: topk[topk["cluster_id"] == cluster_id].to_dict("records")
        for cluster_id in cluster_ids
    }

    summaries = []
    assignment_tables = []
    load_tables = []

    for index, choice in enumerate(
        itertools.product(*[choices_by_cluster[cluster_id] for cluster_id in cluster_ids])
    ):
        assignment_rows = [
            {
                "cluster_id": int(row["cluster_id"]),
                "facility_id": int(row["facility_id"]),
                "service_cost": float(row["service_cost"]),
                "total_demand": float(row["total_demand"]),
            }
            for row in choice
        ]
        method = f"exact_feasible_{index}"
        summary, assignments, loads = evaluate_assignment(
            assignment_rows,
            facilities,
            method,
        )
        summaries.append(summary)
        assignment_tables.append(assignments)
        load_tables.append(loads)

    all_summaries = pd.DataFrame(summaries)
    ranked = all_summaries.sort_values(
        ["total_cost", "load_variance"],
        ascending=[True, True],
    ).reset_index(drop=True)

    best_method = ranked.loc[0, "method"]
    best_assignments = pd.concat(assignment_tables, ignore_index=True)
    best_assignments = best_assignments[best_assignments["method"] == best_method]
    best_loads = pd.concat(load_tables, ignore_index=True)
    best_loads = best_loads[best_loads["method"] == best_method]

    ranked.to_csv(data_dir / "exact_feasible_rankings.csv", index=False)
    best_assignments.to_csv(data_dir / "exact_best_assignments.csv", index=False)
    best_loads.to_csv(data_dir / "exact_best_facility_loads.csv", index=False)

    return ranked, best_assignments, best_loads


def load_classical_baselines(data_dir: Path) -> pd.DataFrame:
    """Load all classical greedy baseline summaries."""
    files = [
        "greedy_ml_topk_baseline.csv",
        "greedy_nearest_topk_baseline.csv",
        "greedy_load_aware_ml_topk_baseline.csv",
    ]
    rows = []
    for file_name in files:
        table = pd.read_csv(data_dir / file_name)
        row = table.iloc[0].to_dict()
        rows.append(
            {
                "method": row["method"],
                "total_cost": row["total_cost"],
                "service_cost": row["total_service_cost"],
                "opening_cost": row["total_opening_cost"],
                "load_variance": row["load_variance"],
                "feasible": True,
                "source": "classical_baseline",
            }
        )
    return pd.DataFrame(rows)


def evaluate_initial_state_strategies(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    data_dir: Path,
) -> pd.DataFrame:
    """Evaluate the deterministic initial states used by feasible-XY QAOA."""
    strategies = ["ml_score", "nearest", "capacity_slack", "load_aware", "random0", "random1"]
    rows = []

    capacity_by_facility = facilities.set_index("facility_id")["capacity"].to_dict()

    for strategy in strategies:
        current_loads = {
            int(facility_id): 0.0 for facility_id in facilities["facility_id"].astype(int)
        }
        assignment_rows = []

        for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
            candidates = topk[topk["cluster_id"] == cluster_id].copy()

            if strategy.startswith("random"):
                suffix = strategy.removeprefix("random")
                offset = int(suffix) if suffix else 0
                rng = np.random.default_rng(42 + offset + cluster_id)
                selected = candidates.iloc[int(rng.integers(0, len(candidates)))]
            elif strategy == "nearest":
                selected = candidates.sort_values("distance").iloc[0]
            elif strategy == "capacity_slack":
                selected = candidates.sort_values(
                    ["capacity_gap", "service_cost"],
                    ascending=[False, True],
                ).iloc[0]
            elif strategy == "load_aware":
                scored_candidates = []
                for _, row in candidates.iterrows():
                    facility_id = int(row["facility_id"])
                    projected_load = current_loads[facility_id] + float(row["total_demand"])
                    utilization = projected_load / float(capacity_by_facility[facility_id])
                    score = float(row["service_cost"]) + 1500.0 * utilization**2
                    scored_candidates.append((score, row))
                selected = min(scored_candidates, key=lambda item: item[0])[1]
            elif strategy == "ml_score":
                selected = candidates.sort_values(
                    ["ml_score", "service_cost"],
                    ascending=[False, True],
                ).iloc[0]
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            facility_id = int(selected["facility_id"])
            current_loads[facility_id] += float(selected["total_demand"])
            assignment_rows.append(
                {
                    "cluster_id": cluster_id,
                    "facility_id": facility_id,
                    "service_cost": float(selected["service_cost"]),
                    "total_demand": float(selected["total_demand"]),
                }
            )

        summary, _, _ = evaluate_assignment(
            assignment_rows,
            facilities,
            method=f"initial_state_{strategy}",
        )
        rows.append(summary)

    initial_states = pd.DataFrame(rows).sort_values("total_cost")
    initial_states.to_csv(data_dir / "qaoa_initial_state_baselines.csv", index=False)
    return initial_states


def create_honest_comparison(exact_rankings: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Compare QAOA against exact feasible optimum and all classical baselines."""
    qaoa = pd.read_csv(data_dir / "qaoa_vs_greedy_comparison.csv")
    qaoa = qaoa[qaoa["method"].str.startswith("qaoa_")].copy()
    qaoa["source"] = "qaoa"

    classical = load_classical_baselines(data_dir)

    exact_best = exact_rankings.iloc[0]
    exact_row = pd.DataFrame(
        [
            {
                "method": "exact_feasible_total_cost_optimum",
                "total_cost": exact_best["total_cost"],
                "service_cost": exact_best["service_cost"],
                "opening_cost": exact_best["opening_cost"],
                "load_variance": exact_best["load_variance"],
                "feasible": True,
                "source": "exact_enumeration",
            }
        ]
    )

    comparison = pd.concat([exact_row, classical, qaoa], ignore_index=True)
    comparison["feasible"] = comparison["feasible"].astype(bool)

    best_classical = comparison[
        comparison["source"].isin(["exact_enumeration", "classical_baseline"])
    ].sort_values("total_cost").iloc[0]
    best_qaoa = comparison[
        (comparison["source"] == "qaoa") & (comparison["feasible"])
    ].sort_values("total_cost").iloc[0]

    comparison["gap_to_exact_best"] = (
        comparison["total_cost"] - exact_best["total_cost"]
    )
    comparison["gap_to_best_classical"] = (
        comparison["total_cost"] - best_classical["total_cost"]
    )
    comparison["beats_best_classical"] = (
        comparison["total_cost"] < best_classical["total_cost"]
    ) & comparison["feasible"]

    comparison = comparison.sort_values(
        ["feasible", "total_cost"],
        ascending=[False, True],
    )
    comparison.to_csv(data_dir / "honest_qaoa_classical_comparison.csv", index=False)

    initial_states = pd.read_csv(data_dir / "qaoa_initial_state_baselines.csv")
    best_initial_state = initial_states.sort_values("total_cost").iloc[0]

    audit_summary = pd.DataFrame(
        [
            {
                "exact_best_method": exact_best["method"],
                "exact_best_total_cost": exact_best["total_cost"],
                "best_classical_method": best_classical["method"],
                "best_classical_total_cost": best_classical["total_cost"],
                "best_initial_state_method": best_initial_state["method"],
                "best_initial_state_total_cost": best_initial_state["total_cost"],
                "best_qaoa_method": best_qaoa["method"],
                "best_qaoa_total_cost": best_qaoa["total_cost"],
                "best_qaoa_gap_to_best_classical": (
                    best_qaoa["total_cost"] - best_classical["total_cost"]
                ),
                "best_qaoa_gap_to_best_initial_state": (
                    best_qaoa["total_cost"] - best_initial_state["total_cost"]
                ),
                "qaoa_beats_best_classical": (
                    best_qaoa["total_cost"] < best_classical["total_cost"]
                ),
                "qaoa_improves_over_initial_state": (
                    best_qaoa["total_cost"] < best_initial_state["total_cost"]
                ),
            }
        ]
    )
    audit_summary.to_csv(data_dir / "honest_qaoa_audit_summary.csv", index=False)

    return audit_summary


def main() -> None:
    """Run the result audit."""
    args = parse_args()
    data_dir = Path("outputs") / args.dataset
    print(f"Auditing dataset: {args.dataset}")
    clusters, facilities, topk = load_data(data_dir)
    exact_rankings, _, _ = enumerate_exact_feasible_solutions(
        clusters,
        facilities,
        topk,
        data_dir,
    )
    evaluate_initial_state_strategies(clusters, facilities, topk, data_dir)
    audit_summary = create_honest_comparison(exact_rankings, data_dir)
    print(audit_summary.to_string(index=False))


if __name__ == "__main__":
    main()
