"""Feasible-subspace CVaR-QAOA benchmark.

This simulator keeps only the one-hot assignment subspace instead of the full
2^(cK) computational basis. It is still simulating the same constraint-preserving
QAOA idea: a diagonal cost phase followed by an XY-style mixer inside each
cluster's K candidate assignments.

The smaller K^c state space lets us test larger reduced instances and compare
against stronger classical baselines without the full statevector bottleneck.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hard_instance_benchmark import (
    generate_deceptive_instance,
    local_search_baseline,
    random_feasible_sampling_baseline,
    values_from_strategy,
)
from feature_engineering import create_cluster_facility_pairs
from topk_filtering import TOPK_COLUMNS
from assignment_only_qaoa import decode_assignment, make_assignment_variables, y_var


SEED = 321


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run feasible-subspace QAOA benchmark.")
    parser.add_argument("--instances", type=int, default=5)
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--facilities", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--reps", default="1")
    parser.add_argument("--strategies", default="nearest,cheap,load_aware,random0")
    parser.add_argument(
        "--qaoa-strategies",
        default=None,
        help="Comma-separated QAOA initial states; defaults to --strategies.",
    )
    parser.add_argument("--starts", type=int, default=2)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--classical-samples", type=int, default=1024)
    parser.add_argument("--quantum-objective", choices=["expectation", "cvar"], default="cvar")
    parser.add_argument("--cvar-alpha", type=float, default=0.1)
    parser.add_argument("--output-name", default="feasible_subspace_benchmark")
    parser.add_argument(
        "--instance-family",
        choices=["deceptive", "shared_opening_trap"],
        default="deceptive",
    )
    return parser.parse_args()


def generate_shared_opening_trap_instance(
    instance_id: int,
    num_clusters: int,
    top_k: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate an instance where several coordinated moves share one opening cost."""
    if top_k != 3:
        raise ValueError("shared_opening_trap currently expects K=3.")

    rng = np.random.default_rng(SEED + instance_id)
    angles = np.linspace(0, 2 * np.pi, num_clusters, endpoint=False)
    centers = np.column_stack(
        [
            50 + 34 * np.cos(angles),
            50 + 34 * np.sin(angles),
        ]
    )
    centers += rng.normal(0, 1.2, size=centers.shape)
    demand = rng.integers(8, 13, size=num_clusters)

    clusters = pd.DataFrame(
        {
            "cluster_id": np.arange(num_clusters),
            "center_x": centers[:, 0],
            "center_y": centers[:, 1],
            "total_demand": demand,
            "avg_delivery_frequency": rng.uniform(3, 7, size=num_clusters),
            "avg_service_priority": rng.uniform(1, 3, size=num_clusters),
            "number_of_customers": rng.integers(3, 8, size=num_clusters),
        }
    )

    facility_rows = []
    for cluster_id in range(num_clusters):
        facility_rows.append(
            {
                "facility_id": cluster_id,
                "x": centers[cluster_id, 0] + rng.normal(0, 0.4),
                "y": centers[cluster_id, 1] + rng.normal(0, 0.4),
                "opening_cost": int(rng.integers(420, 481)),
                "capacity": int(demand[cluster_id] + rng.integers(5, 15)),
            }
        )

    facility_rows.extend(
        [
            {
                "facility_id": num_clusters,
                "x": 50 + rng.normal(0, 0.6),
                "y": 50 + rng.normal(0, 0.6),
                "opening_cost": int(rng.integers(850, 951)),
                "capacity": int(demand.sum() * 0.75),
            },
            {
                "facility_id": num_clusters + 1,
                "x": 53 + rng.normal(0, 0.6),
                "y": 47 + rng.normal(0, 0.6),
                "opening_cost": int(rng.integers(850, 951)),
                "capacity": int(demand.sum() * 0.75),
            },
        ]
    )
    facilities = pd.DataFrame(facility_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = create_cluster_facility_pairs(clusters, facilities, output_dir)
    rows = []
    central_ids = [num_clusters, num_clusters + 1]
    for cluster_id, group in pairs.groupby("cluster_id"):
        local = group[group["facility_id"] == cluster_id]
        central = group[group["facility_id"].isin(central_ids)].sort_values(
            ["service_cost", "opening_cost"]
        )
        selected = pd.concat([local, central], ignore_index=True).head(top_k)
        selected = selected.copy()
        selected["ml_score"] = 1 / (
            1 + selected["distance"] / 40 + selected["opening_cost"] / 1000
        )
        rows.append(selected)

    topk = pd.concat(rows, ignore_index=True)
    return clusters, facilities, topk[TOPK_COLUMNS]


def import_runtime_dependencies() -> dict[str, Any]:
    """Import SciPy runtime dependencies."""
    from scipy.linalg import expm
    from scipy.optimize import minimize

    return {"expm": expm, "minimize": minimize}


def build_assignment_space(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
) -> tuple[list[int], list[list[dict[str, Any]]], pd.DataFrame]:
    """Enumerate feasible assignment tuples and their true costs."""
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())
    choices = [
        topk[topk["cluster_id"] == cluster_id]
        .sort_values(["facility_id"])
        .to_dict("records")
        for cluster_id in cluster_ids
    ]
    variable_names, _ = make_assignment_variables(topk)

    rows = []
    for state_index, assignment_indices in enumerate(
        itertools.product(*[range(len(items)) for items in choices])
    ):
        values = {name: 0.0 for name in variable_names}
        for cluster_position, choice_index in enumerate(assignment_indices):
            row = choices[cluster_position][choice_index]
            values[y_var(int(row["cluster_id"]), int(row["facility_id"]))] = 1.0
        summary, _, _ = decode_assignment(
            values,
            clusters,
            facilities,
            topk,
            method="feasible_state",
            objective_value=None,
        )
        rows.append(
            {
                "state_index": state_index,
                "assignment_indices": assignment_indices,
                "total_cost": summary["total_cost"],
                "service_cost": summary["total_service_cost"],
                "opening_cost": summary["total_opening_cost"],
                "load_variance": summary["load_variance"],
            }
        )

    return cluster_ids, choices, pd.DataFrame(rows)


def tuple_to_state_index(assignment_indices: tuple[int, ...], k_values: list[int]) -> int:
    """Convert mixed-radix assignment tuple to flat state index."""
    index = 0
    multiplier = 1
    for value, base in zip(reversed(assignment_indices), reversed(k_values)):
        index += value * multiplier
        multiplier *= base
    return index


def strategy_assignment_tuple(
    strategy: str,
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    choices: list[list[dict[str, Any]]],
) -> tuple[int, ...]:
    """Return assignment-choice indices for a classical strategy."""
    variable_names, _ = make_assignment_variables(topk)
    values = values_from_strategy(clusters, facilities, topk, variable_names, strategy)
    assignment_indices = []
    for cluster_choices in choices:
        selected_facility = None
        cluster_id = int(cluster_choices[0]["cluster_id"])
        for row in cluster_choices:
            facility_id = int(row["facility_id"])
            if values.get(y_var(cluster_id, facility_id), 0.0) >= 0.5:
                selected_facility = facility_id
                break
        if selected_facility is None:
            selected_facility = int(cluster_choices[0]["facility_id"])
        choice_index = next(
            index
            for index, row in enumerate(cluster_choices)
            if int(row["facility_id"]) == selected_facility
        )
        assignment_indices.append(choice_index)
    return tuple(assignment_indices)


def apply_mixer(
    state: np.ndarray,
    beta: float,
    k_values: list[int],
    runtime: dict[str, Any],
) -> np.ndarray:
    """Apply product XY-style mixer over every cluster axis."""
    expm = runtime["expm"]
    tensor = state.reshape(k_values)
    for axis, k_value in enumerate(k_values):
        adjacency = np.ones((k_value, k_value)) - np.eye(k_value)
        unitary = expm(-1j * beta * adjacency)
        moved = np.moveaxis(tensor, axis, 0).reshape(k_value, -1)
        moved = unitary @ moved
        tensor = np.moveaxis(moved.reshape([k_value] + [v for i, v in enumerate(k_values) if i != axis]), 0, axis)
    return tensor.reshape(-1)


def simulate_qaoa(
    angles: np.ndarray,
    initial_state: int | np.ndarray,
    costs: np.ndarray,
    k_values: list[int],
    runtime: dict[str, Any],
) -> np.ndarray:
    """Simulate feasible-subspace QAOA and return probabilities."""
    reps = len(angles) // 2
    if isinstance(initial_state, np.ndarray):
        state = initial_state.astype(complex).copy()
    else:
        state = np.zeros(len(costs), dtype=complex)
        state[int(initial_state)] = 1.0
    cost_scale = max(float(np.max(np.abs(costs))), 1.0)
    for layer in range(reps):
        gamma = float(angles[2 * layer])
        beta = float(angles[2 * layer + 1])
        state *= np.exp(-1j * gamma * costs / cost_scale)
        state = apply_mixer(state, beta, k_values, runtime)
    probabilities = np.abs(state) ** 2
    return probabilities / probabilities.sum()


def cvar_objective(probabilities: np.ndarray, costs: np.ndarray, alpha: float) -> float:
    """Compute lower-tail CVaR for the cost distribution."""
    order = np.argsort(costs)
    remaining = float(np.clip(alpha, 1e-6, 1.0))
    weighted = 0.0
    for index in order:
        probability = float(probabilities[index])
        take = min(probability, remaining)
        weighted += take * float(costs[index])
        remaining -= take
        if remaining <= 1e-12:
            break
    return weighted / float(np.clip(alpha, 1e-6, 1.0))


def optimize_angles(
    initial_state: int | np.ndarray,
    costs: np.ndarray,
    k_values: list[int],
    reps: int,
    starts: int,
    maxiter: int,
    quantum_objective: str,
    cvar_alpha: float,
    runtime: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Optimize QAOA angles in the feasible subspace."""
    minimize = runtime["minimize"]
    rng = np.random.default_rng(SEED + reps + len(costs))

    def objective(angles: np.ndarray) -> float:
        probabilities = simulate_qaoa(angles, initial_state, costs, k_values, runtime)
        if quantum_objective == "cvar":
            return cvar_objective(probabilities, costs, cvar_alpha)
        return float(np.dot(probabilities, costs))

    best_result = None
    initial_points = [np.array([0.6, 0.2] * reps)]
    for _ in range(max(0, starts - 1)):
        initial_points.append(rng.uniform([0.0, 0.0] * reps, [np.pi, np.pi / 2] * reps))

    for point in initial_points:
        result = minimize(
            objective,
            point,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.5},
        )
        if best_result is None or result.fun < best_result.fun:
            best_result = result

    assert best_result is not None
    probabilities = simulate_qaoa(best_result.x, initial_state, costs, k_values, runtime)
    return best_result.x, probabilities, float(best_result.fun)


def initial_state_for_strategy(
    strategy: str,
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    choices: list[list[dict[str, Any]]],
    k_values: list[int],
    num_states: int,
) -> int | np.ndarray:
    """Build a feasible-subspace initial state from a strategy name."""
    if strategy == "uniform":
        return np.ones(num_states, dtype=complex) / np.sqrt(num_states)
    initial_tuple = strategy_assignment_tuple(
        strategy,
        clusters,
        facilities,
        topk,
        choices,
    )
    return tuple_to_state_index(initial_tuple, k_values)


def sample_best_cost(
    probabilities: np.ndarray,
    costs: np.ndarray,
    shots: int,
    seed: int,
) -> tuple[float, int, float]:
    """Sample measurements and return best sampled cost."""
    rng = np.random.default_rng(seed)
    samples = rng.choice(len(probabilities), size=shots, replace=True, p=probabilities)
    best_index = int(min(np.unique(samples), key=lambda index: costs[index]))
    return float(costs[best_index]), best_index, float(probabilities[best_index])


def classical_local_search_cost(
    strategy: str,
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
) -> float:
    """Run existing local search baseline and return its total cost."""
    variable_names, _ = make_assignment_variables(topk)
    values = values_from_strategy(clusters, facilities, topk, variable_names, strategy)
    assignment = []
    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        selected = None
        for _, row in topk[topk["cluster_id"] == cluster_id].iterrows():
            if values.get(y_var(cluster_id, int(row["facility_id"])), 0.0) >= 0.5:
                selected = row.to_dict()
                break
        assignment.append(selected)
    return float(local_search_baseline(assignment, clusters, facilities, topk)["total_cost"])


def run() -> None:
    """Run feasible-subspace benchmark."""
    args = parse_args()
    output_dir = Path("outputs") / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = import_runtime_dependencies()

    reps_values = [int(item) for item in args.reps.split(",") if item.strip()]
    strategies = [item.strip() for item in args.strategies.split(",") if item.strip()]
    qaoa_strategies = (
        [item.strip() for item in args.qaoa_strategies.split(",") if item.strip()]
        if args.qaoa_strategies
        else strategies
    )
    rows = []

    for instance_id in range(args.instances):
        if args.instance_family == "shared_opening_trap":
            clusters, facilities, topk = generate_shared_opening_trap_instance(
                instance_id,
                args.clusters,
                args.top_k,
                output_dir,
            )
        else:
            clusters, facilities, topk = generate_deceptive_instance(
                instance_id,
                args.clusters,
                args.facilities,
                args.top_k,
            )
        cluster_ids, choices, states = build_assignment_space(clusters, facilities, topk)
        k_values = [len(items) for items in choices]
        costs = states["total_cost"].to_numpy(dtype=float)
        exact_cost = float(costs.min())

        greedy_costs = {
            strategy: float(
                decode_assignment(
                    values_from_strategy(
                        clusters,
                        facilities,
                        topk,
                        make_assignment_variables(topk)[0],
                        strategy,
                    ),
                    clusters,
                    facilities,
                    topk,
                    method=strategy,
                    objective_value=None,
                )[0]["total_cost"]
            )
            for strategy in strategies
        }
        greedy_best = min(greedy_costs.values())
        local_best = min(
            classical_local_search_cost(strategy, clusters, facilities, topk)
            for strategy in strategies
        )
        random_best = float(
            random_feasible_sampling_baseline(
                clusters,
                facilities,
                topk,
                args.classical_samples,
                SEED + instance_id,
            )["total_cost"]
        )
        strong_best = min(greedy_best, local_best, random_best)

        qaoa_candidates = []
        for strategy in qaoa_strategies:
            initial_state = initial_state_for_strategy(
                strategy,
                clusters,
                facilities,
                topk,
                choices,
                k_values,
                len(costs),
            )
            for reps in reps_values:
                angles, probabilities, objective_value = optimize_angles(
                    initial_state,
                    costs,
                    k_values,
                    reps,
                    args.starts,
                    args.maxiter,
                    args.quantum_objective,
                    args.cvar_alpha,
                    runtime,
                )
                sample_cost, sample_index, sample_probability = sample_best_cost(
                    probabilities,
                    costs,
                    args.shots,
                    SEED + 10_000 * instance_id + reps,
                )
                mode_index = int(np.argmax(probabilities))
                qaoa_candidates.append(
                    {
                        "strategy": strategy,
                        "reps": reps,
                        "sample_cost": sample_cost,
                        "mode_cost": float(costs[mode_index]),
                        "exact_probability": float(probabilities[costs == exact_cost].sum()),
                        "sample_probability": sample_probability,
                        "objective_value": objective_value,
                        "angles": " ".join(f"{angle:.6g}" for angle in angles),
                    }
                )

        best_qaoa = min(qaoa_candidates, key=lambda row: row["sample_cost"])
        rows.append(
            {
                "instance_id": instance_id,
                "num_clusters": args.clusters,
                "instance_family": args.instance_family,
                "top_k": args.top_k,
                "state_space_size": len(costs),
                "exact_cost": exact_cost,
                "greedy_best_cost": greedy_best,
                "random_sampling_best_cost": random_best,
                "local_search_best_cost": local_best,
                "strong_classical_best_cost": strong_best,
                "qaoa_sample_cost": best_qaoa["sample_cost"],
                "qaoa_mode_cost": best_qaoa["mode_cost"],
                "qaoa_exact_probability": best_qaoa["exact_probability"],
                "qaoa_strategy": best_qaoa["strategy"],
                "qaoa_reps": best_qaoa["reps"],
                "qaoa_beats_greedy": best_qaoa["sample_cost"] < greedy_best - 1e-9,
                "qaoa_beats_strong_classical": best_qaoa["sample_cost"] < strong_best - 1e-9,
                "qaoa_matches_exact": abs(best_qaoa["sample_cost"] - exact_cost) < 1e-9,
            }
        )
        print(
            f"instance {instance_id:03d}: exact={exact_cost:.2f}, "
            f"greedy={greedy_best:.2f}, strong={strong_best:.2f}, "
            f"qaoa_sample={best_qaoa['sample_cost']:.2f}, "
            f"p_exact={best_qaoa['exact_probability']:.4f}"
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "feasible_subspace_summary.csv", index=False)
    aggregate = pd.DataFrame(
        [
            {
                "instances": len(summary),
                "num_clusters": args.clusters,
                "instance_family": args.instance_family,
                "state_space_size_mean": float(summary["state_space_size"].mean()),
                "qaoa_beat_greedy_rate": float(summary["qaoa_beats_greedy"].mean()),
                "qaoa_beat_strong_classical_rate": float(
                    summary["qaoa_beats_strong_classical"].mean()
                ),
                "qaoa_match_exact_rate": float(summary["qaoa_matches_exact"].mean()),
                "mean_greedy_gap": float(
                    (summary["greedy_best_cost"] - summary["exact_cost"]).mean()
                ),
                "mean_strong_classical_gap": float(
                    (summary["strong_classical_best_cost"] - summary["exact_cost"]).mean()
                ),
                "mean_qaoa_gap": float(
                    (summary["qaoa_sample_cost"] - summary["exact_cost"]).mean()
                ),
                "mean_qaoa_exact_probability": float(
                    summary["qaoa_exact_probability"].mean()
                ),
            }
        ]
    )
    aggregate.to_csv(output_dir / "feasible_subspace_aggregate.csv", index=False)
    print("\nFeasible-subspace aggregate")
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    run()
