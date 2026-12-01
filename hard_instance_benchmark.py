"""Benchmark harder reduced facility-location instances for QAOA search.

This script creates several small deceptive instances where nearest assignment
can be trapped by close but expensive facilities. It then compares:

1. exact feasible optimum by enumeration,
2. greedy initial states,
3. assignment-only feasible-space QAOA with a custom SciPy angle optimizer.

The QAOA simulation uses Qiskit QuantumCircuit + Statevector directly, avoiding
the slower Qiskit QAOA wrapper while still simulating genuine quantum circuits.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from assignment_only_qaoa import (
    assignment_qubit_groups,
    build_search_polynomial,
    decode_assignment,
    exact_cost_probability,
    grid_qaoa_state,
    make_assignment_variables,
    polynomial_value,
    repair_one_hot,
    y_var,
)
from feature_engineering import create_cluster_facility_pairs
from topk_filtering import TOPK_COLUMNS


OUTPUT_DIR = Path("outputs") / "hard_instance_benchmark"
SEED = 123


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run hard-instance QAOA benchmark.")
    parser.add_argument("--instances", type=int, default=8)
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument("--facilities", type=int, default=6)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--reps", default="1,2")
    parser.add_argument("--mu-values", default="0.0,0.25,1.0")
    parser.add_argument("--strategies", default="nearest,cheap,load_aware,random0")
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--output-name", default="hard_instance_benchmark")
    parser.add_argument(
        "--shots",
        type=int,
        default=1024,
        help="Number of simulated QAOA measurements used for best-sample cost.",
    )
    parser.add_argument(
        "--classical-samples",
        type=int,
        default=1024,
        help="Number of random feasible samples for the classical sampling baseline.",
    )
    parser.add_argument(
        "--quantum-objective",
        choices=["expectation", "cvar"],
        default="expectation",
        help="Optimize the full expected cost or the low-cost CVaR tail.",
    )
    parser.add_argument(
        "--cvar-alpha",
        type=float,
        default=0.20,
        help="Probability tail mass used when --quantum-objective=cvar.",
    )
    return parser.parse_args()


def import_runtime_dependencies() -> dict[str, Any]:
    """Import Qiskit and SciPy with a concise installation hint."""
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
        from scipy.optimize import minimize
    except ImportError as exc:
        print("Missing benchmark dependencies.")
        print("Install with:")
        print("  python3 -m venv .venv")
        print("  .venv/bin/pip install -r requirements.txt")
        print(f"\nImport error: {exc}")
        sys.exit(1)

    return {
        "QuantumCircuit": QuantumCircuit,
        "Statevector": Statevector,
        "minimize": minimize,
    }


def generate_deceptive_instance(
    instance_id: int,
    num_clusters: int,
    num_facilities: int,
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate one reduced instance with local-vs-shared cost traps."""
    if num_facilities < 3 or top_k > num_facilities:
        raise ValueError("Use at least 3 facilities and K <= number of facilities.")

    rng = np.random.default_rng(SEED + instance_id)
    if num_clusters == 6:
        base_centers = np.array(
            [
                [18, 18],
                [82, 18],
                [18, 82],
                [82, 82],
                [50, 20],
                [50, 80],
            ],
            dtype=float,
        )
    else:
        angles = np.linspace(0, 2 * np.pi, num_clusters, endpoint=False)
        base_centers = np.column_stack(
            [
                50 + 36 * np.cos(angles),
                50 + 36 * np.sin(angles),
            ]
        )
    centers = np.clip(base_centers + rng.normal(0, 2.5, size=base_centers.shape), 0, 100)
    demand = rng.integers(65, 105, size=num_clusters)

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

    local_count = num_facilities - 2
    local_open = rng.integers(1800, 3200, size=local_count)
    central_open = rng.integers(80, 180, size=2)
    facility_rows = []
    for facility_id in range(local_count):
        anchor = centers[facility_id % num_clusters]
        facility_rows.append(
            {
                "facility_id": facility_id,
                "x": anchor[0] + rng.normal(0, 1.5),
                "y": anchor[1] + rng.normal(0, 1.5),
                "opening_cost": int(local_open[facility_id]),
                "capacity": int(demand[facility_id % num_clusters] + rng.integers(10, 35)),
            }
        )

    facility_rows.extend(
        [
            {
                "facility_id": local_count,
                "x": 50 + rng.normal(0, 2.0),
                "y": 44 + rng.normal(0, 2.0),
                "opening_cost": int(central_open[0]),
                "capacity": int(demand.sum() * rng.uniform(0.52, 0.70)),
            },
            {
                "facility_id": local_count + 1,
                "x": 50 + rng.normal(0, 2.0),
                "y": 56 + rng.normal(0, 2.0),
                "opening_cost": int(central_open[1]),
                "capacity": int(demand.sum() * rng.uniform(0.52, 0.70)),
            },
        ]
    )
    facilities = pd.DataFrame(facility_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = create_cluster_facility_pairs(clusters, facilities, OUTPUT_DIR)
    topk = create_deceptive_topk(pairs, top_k)
    return clusters, facilities, topk


def create_deceptive_topk(pairs: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Keep each cluster's nearest facility plus cheapest shared alternatives."""
    rows = []
    for cluster_id, group in pairs.groupby("cluster_id"):
        nearest = group.sort_values("distance").head(1)
        cheap = group.sort_values(["opening_cost", "service_cost"]).head(top_k)
        selected = (
            pd.concat([nearest, cheap], ignore_index=True)
            .drop_duplicates("facility_id")
            .sort_values(["distance", "opening_cost"])
            .head(top_k)
        )
        selected = selected.copy()
        selected["ml_score"] = 1 / (
            1 + selected["distance"] / 50 + selected["opening_cost"] / 1000
        )
        rows.append(selected)

    topk = pd.concat(rows, ignore_index=True)
    return topk[TOPK_COLUMNS]


def values_from_strategy(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    variable_names: list[str],
    strategy: str,
) -> dict[str, float]:
    """Build a feasible assignment bit dictionary from a classical strategy."""
    values = {name: 0.0 for name in variable_names}
    loads = {int(facility_id): 0.0 for facility_id in facilities["facility_id"]}
    capacities = facilities.set_index("facility_id")["capacity"].to_dict()
    rng = np.random.default_rng(SEED + abs(hash(strategy)) % 10_000)

    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        candidates = topk[topk["cluster_id"] == cluster_id].copy()
        if strategy == "nearest":
            selected = candidates.sort_values("distance").iloc[0]
        elif strategy == "cheap":
            selected = candidates.sort_values(["opening_cost", "service_cost"]).iloc[0]
        elif strategy == "load_aware":
            scored = []
            for _, row in candidates.iterrows():
                facility_id = int(row["facility_id"])
                projected = loads[facility_id] + float(row["total_demand"])
                utilization = projected / float(capacities[facility_id])
                score = float(row["service_cost"]) + 900.0 * utilization**2
                score += 0.25 * float(row["opening_cost"])
                scored.append((score, row))
            selected = min(scored, key=lambda item: item[0])[1]
        elif strategy.startswith("random"):
            selected = candidates.iloc[int(rng.integers(0, len(candidates)))]
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        facility_id = int(selected["facility_id"])
        loads[facility_id] += float(selected["total_demand"])
        values[y_var(cluster_id, facility_id)] = 1.0

    return values


def enumerate_exact(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
) -> pd.DataFrame:
    """Enumerate all feasible reduced assignments."""
    summaries = []
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())
    choices = [
        topk[topk["cluster_id"] == cluster_id].to_dict("records")
        for cluster_id in cluster_ids
    ]
    for index, assignment in enumerate(itertools.product(*choices)):
        values = {}
        for row in assignment:
            values[y_var(int(row["cluster_id"]), int(row["facility_id"]))] = 1.0
        summary, _, _ = decode_assignment(
            values,
            clusters,
            facilities,
            topk,
            method=f"exact_{index}",
            objective_value=None,
        )
        summaries.append(summary)
    return pd.DataFrame(summaries).sort_values(["total_cost", "load_variance"])


def evaluate_assignment_choice(
    assignment_choice: list[dict[str, Any]],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    method: str,
) -> dict[str, Any]:
    """Evaluate a list of one selected candidate row per cluster."""
    values = {}
    for row in assignment_choice:
        values[y_var(int(row["cluster_id"]), int(row["facility_id"]))] = 1.0
    summary, _, _ = decode_assignment(
        values,
        clusters,
        facilities,
        topk,
        method=method,
        objective_value=None,
    )
    return summary


def assignment_choice_from_values(
    values: dict[str, float],
    clusters: pd.DataFrame,
    topk: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Extract one candidate row per cluster from a feasible value dictionary."""
    assignment = []
    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        candidates = topk[topk["cluster_id"] == cluster_id]
        selected = None
        for _, row in candidates.iterrows():
            if values.get(y_var(cluster_id, int(row["facility_id"])), 0.0) >= 0.5:
                selected = row.to_dict()
                break
        if selected is None:
            selected = candidates.sort_values("service_cost").iloc[0].to_dict()
        assignment.append(selected)
    return assignment


def random_feasible_sampling_baseline(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Sample random feasible assignments and return the best true-cost one."""
    rng = np.random.default_rng(seed)
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())
    choices = {
        cluster_id: topk[topk["cluster_id"] == cluster_id].to_dict("records")
        for cluster_id in cluster_ids
    }
    best_summary: dict[str, Any] | None = None

    for _ in range(samples):
        assignment = [
            choices[cluster_id][int(rng.integers(0, len(choices[cluster_id])))]
            for cluster_id in cluster_ids
        ]
        summary = evaluate_assignment_choice(
            assignment,
            clusters,
            facilities,
            topk,
            method="classical_random_sampling",
        )
        if best_summary is None or (
            summary["total_cost"],
            summary["load_variance"],
        ) < (
            best_summary["total_cost"],
            best_summary["load_variance"],
        ):
            best_summary = summary

    if best_summary is None:
        raise RuntimeError("Classical random sampling produced no assignments.")
    best_summary["classical_samples"] = samples
    return best_summary


def local_search_baseline(
    initial_assignment: list[dict[str, Any]],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
) -> dict[str, Any]:
    """Run one-flip descent over cluster assignments."""
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())
    current = list(initial_assignment)
    current_summary = evaluate_assignment_choice(
        current,
        clusters,
        facilities,
        topk,
        method="classical_local_search",
    )

    improved = True
    while improved:
        improved = False
        best_neighbor = current
        best_summary = current_summary

        for cluster_position, cluster_id in enumerate(cluster_ids):
            for candidate in topk[topk["cluster_id"] == cluster_id].to_dict("records"):
                if int(candidate["facility_id"]) == int(
                    current[cluster_position]["facility_id"]
                ):
                    continue
                neighbor = list(current)
                neighbor[cluster_position] = candidate
                summary = evaluate_assignment_choice(
                    neighbor,
                    clusters,
                    facilities,
                    topk,
                    method="classical_local_search",
                )
                if (
                    summary["total_cost"],
                    summary["load_variance"],
                ) < (
                    best_summary["total_cost"],
                    best_summary["load_variance"],
                ):
                    best_summary = summary
                    best_neighbor = neighbor
                    improved = True

        current = best_neighbor
        current_summary = best_summary

    return current_summary


def build_initial_state(
    values: dict[str, float],
    variable_names: list[str],
    runtime: dict[str, Any],
) -> Any:
    """Create a computational-basis initial state from assignment bits."""
    QuantumCircuit = runtime["QuantumCircuit"]
    circuit = QuantumCircuit(len(variable_names))
    for index, name in enumerate(variable_names):
        if values.get(name, 0.0) >= 0.5:
            circuit.x(index)
    return circuit


def values_from_basis_index(index: int, variable_names: list[str]) -> dict[str, float]:
    """Map a computational-basis integer to assignment variable values."""
    return {
        name: float((index >> qubit) & 1)
        for qubit, name in enumerate(variable_names)
    }


def build_search_cost_vector(
    variable_names: list[str],
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    constant: float,
) -> np.ndarray:
    """Precompute the diagonal surrogate cost for every basis state."""
    num_states = 2 ** len(variable_names)
    costs = np.full(num_states, float(constant), dtype=float)
    indices = np.arange(num_states, dtype=np.uint64)

    for qubit, coefficient in linear.items():
        bits = ((indices >> np.uint64(qubit)) & np.uint64(1)).astype(float)
        costs += coefficient * bits

    for (left, right), coefficient in quadratic.items():
        left_bits = ((indices >> np.uint64(left)) & np.uint64(1)).astype(float)
        right_bits = ((indices >> np.uint64(right)) & np.uint64(1)).astype(float)
        costs += coefficient * left_bits * right_bits

    return costs


def cvar_from_probabilities(
    probabilities: np.ndarray,
    cost_vector: np.ndarray,
    cost_order: np.ndarray,
    alpha: float,
) -> float:
    """Compute lower-tail CVaR for a discrete measured cost distribution."""
    alpha = float(np.clip(alpha, 1e-6, 1.0))
    remaining_mass = alpha
    weighted_cost = 0.0

    for index in cost_order:
        probability = float(probabilities[index])
        if probability <= 1e-15:
            continue
        take = min(probability, remaining_mass)
        weighted_cost += take * float(cost_vector[index])
        remaining_mass -= take
        if remaining_mass <= 1e-12:
            break

    if remaining_mass > 1e-9:
        weighted_cost += remaining_mass * float(cost_vector[cost_order[-1]])
    return weighted_cost / alpha


def expectation_for_angles(
    angles: np.ndarray,
    initial_state: Any,
    groups: list[list[int]],
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    cost_vector: np.ndarray,
    cost_order: np.ndarray,
    quantum_objective: str,
    cvar_alpha: float,
    qiskit_modules: dict[str, Any],
) -> float:
    """Objective minimized by SciPy: expected or CVaR surrogate cost."""
    reps = len(angles) // 2
    schedule = [(float(angles[2 * i]), float(angles[2 * i + 1])) for i in range(reps)]
    state = grid_qaoa_state(
        initial_state,
        groups,
        linear,
        quadratic,
        schedule,
        max(
            [abs(value) for value in linear.values()]
            + [abs(value) for value in quadratic.values()]
            + [1.0]
        ),
        qiskit_modules,
    )
    probabilities = state.probabilities()
    if quantum_objective == "cvar":
        return cvar_from_probabilities(
            probabilities,
            cost_vector,
            cost_order,
            cvar_alpha,
        )
    return float(np.dot(probabilities, cost_vector))


def evaluate_basis_state_cost(
    basis_index: int,
    variable_names: list[str],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    method: str,
) -> dict[str, Any]:
    """Repair one computational-basis sample and evaluate true total cost."""
    values = values_from_basis_index(basis_index, variable_names)
    repaired = repair_one_hot(values, clusters, topk)
    summary, _, _ = decode_assignment(
        repaired,
        clusters,
        facilities,
        topk,
        method=method,
        objective_value=None,
    )
    return summary


def best_sample_from_distribution(
    probabilities: np.ndarray,
    variable_names: list[str],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    shots: int,
    seed: int,
) -> dict[str, Any]:
    """Draw simulated measurements and return the best true-cost sample."""
    rng = np.random.default_rng(seed)
    sampled_indices = rng.choice(
        len(probabilities),
        size=shots,
        replace=True,
        p=probabilities / probabilities.sum(),
    )

    best_summary: dict[str, Any] | None = None
    best_basis_index = -1
    for basis_index in np.unique(sampled_indices):
        summary = evaluate_basis_state_cost(
            int(basis_index),
            variable_names,
            clusters,
            facilities,
            topk,
            method="qaoa_best_sample",
        )
        if best_summary is None or (
            summary["total_cost"],
            summary["load_variance"],
        ) < (
            best_summary["total_cost"],
            best_summary["load_variance"],
        ):
            best_summary = summary
            best_basis_index = int(basis_index)

    if best_summary is None:
        raise RuntimeError("No sampled measurements were generated.")

    best_summary["best_sample_basis_index"] = best_basis_index
    best_summary["best_sample_probability"] = float(probabilities[best_basis_index])
    return best_summary


def optimize_qaoa_angles(
    initial_values: dict[str, float],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    variable_names: list[str],
    variable_to_qubit: dict[str, int],
    reps: int,
    mu_value: float,
    starts: int,
    maxiter: int,
    quantum_objective: str,
    cvar_alpha: float,
    runtime: dict[str, Any],
    qiskit_modules: dict[str, Any],
    exact_best_cost: float,
    shots: int,
    sample_seed: int,
) -> dict[str, Any]:
    """Run multi-start SciPy optimization over QAOA angles."""
    minimize = runtime["minimize"]
    linear, quadratic, constant = build_search_polynomial(
        clusters,
        facilities,
        topk,
        variable_to_qubit,
        mu_load_balance=mu_value,
        opening_mode="amortized",
    )
    cost_vector = build_search_cost_vector(
        variable_names,
        linear,
        quadratic,
        constant,
    )
    cost_order = np.argsort(cost_vector)
    groups = assignment_qubit_groups(clusters, topk, variable_to_qubit)
    initial_state = build_initial_state(initial_values, variable_names, runtime)

    best_result = None
    rng = np.random.default_rng(SEED + int(1000 * mu_value) + reps)
    initial_points = [np.array([0.6, 0.2] * reps)]
    for _ in range(max(0, starts - 1)):
        initial_points.append(rng.uniform([0.0, 0.0] * reps, [np.pi, np.pi / 2] * reps))

    for initial_point in initial_points:
        result = minimize(
            expectation_for_angles,
            initial_point,
            args=(
                initial_state,
                groups,
                linear,
                quadratic,
                cost_vector,
                cost_order,
                quantum_objective,
                cvar_alpha,
                qiskit_modules,
            ),
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.5},
        )
        if best_result is None or result.fun < best_result.fun:
            best_result = result

    assert best_result is not None
    schedule = [
        (float(best_result.x[2 * i]), float(best_result.x[2 * i + 1]))
        for i in range(reps)
    ]
    state = grid_qaoa_state(
        initial_state,
        groups,
        linear,
        quadratic,
        schedule,
        max(
            [abs(value) for value in linear.values()]
            + [abs(value) for value in quadratic.values()]
            + [1.0]
        ),
        qiskit_modules,
    )
    probability_array = state.probabilities()
    probabilities = state.probabilities_dict()
    most_bitstring, most_probability = max(probabilities.items(), key=lambda item: item[1])
    most_values = {
        name: float(int(most_bitstring[::-1][index]))
        for index, name in enumerate(variable_names)
    }
    repaired = repair_one_hot(most_values, clusters, topk)
    summary, _, _ = decode_assignment(
        repaired,
        clusters,
        facilities,
        topk,
        method="qaoa_custom_optimizer",
        objective_value=float(best_result.fun),
    )
    opt_probability = exact_cost_probability(
        probabilities,
        variable_names,
        clusters,
        facilities,
        topk,
        exact_best_cost,
    )
    best_sample = best_sample_from_distribution(
        probability_array,
        variable_names,
        clusters,
        facilities,
        topk,
        shots,
        sample_seed,
    )
    return {
        **summary,
        "most_probable_total_cost": summary["total_cost"],
        "most_probable_load_variance": summary["load_variance"],
        "best_sample_total_cost": best_sample["total_cost"],
        "best_sample_service_cost": best_sample["total_service_cost"],
        "best_sample_opening_cost": best_sample["total_opening_cost"],
        "best_sample_load_variance": best_sample["load_variance"],
        "best_sample_probability": best_sample["best_sample_probability"],
        "best_sample_basis_index": best_sample["best_sample_basis_index"],
        "shots": shots,
        "surrogate_expectation": float(best_result.fun),
        "quantum_objective": quantum_objective,
        "cvar_alpha": cvar_alpha if quantum_objective == "cvar" else np.nan,
        "most_probable_probability": float(most_probability),
        "exact_best_probability": float(opt_probability),
        "optimizer_success": bool(best_result.success),
        "optimizer_evaluations": int(best_result.nfev),
        "angles": " ".join(f"{angle:.6g}" for angle in best_result.x),
    }


def run_benchmark(args: argparse.Namespace) -> None:
    """Run all benchmark instances and save aggregate CSVs."""
    global OUTPUT_DIR
    OUTPUT_DIR = Path("outputs") / args.output_name
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runtime = import_runtime_dependencies()
    qiskit_modules = {
        "QuantumCircuit": runtime["QuantumCircuit"],
        "Statevector": runtime["Statevector"],
    }

    reps_values = [int(item) for item in args.reps.split(",") if item.strip()]
    mu_values = [float(item) for item in args.mu_values.split(",") if item.strip()]
    strategies = [item.strip() for item in args.strategies.split(",") if item.strip()]
    benchmark_rows = []
    detail_rows = []

    for instance_id in range(args.instances):
        clusters, facilities, topk = generate_deceptive_instance(
            instance_id,
            args.clusters,
            args.facilities,
            args.top_k,
        )
        instance_dir = OUTPUT_DIR / f"instance_{instance_id:03d}"
        instance_dir.mkdir(parents=True, exist_ok=True)
        clusters.to_csv(instance_dir / "clusters.csv", index=False)
        facilities.to_csv(instance_dir / "facilities.csv", index=False)
        topk.to_csv(instance_dir / "ml_topk_facilities.csv", index=False)

        variable_names, variable_to_qubit = make_assignment_variables(topk)
        exact = enumerate_exact(clusters, facilities, topk)
        exact.to_csv(instance_dir / "exact_rankings.csv", index=False)
        exact_best_cost = float(exact.iloc[0]["total_cost"])

        baseline_summaries = {}
        for strategy in strategies:
            values = values_from_strategy(
                clusters,
                facilities,
                topk,
                variable_names,
                strategy,
            )
            summary, _, _ = decode_assignment(
                values,
                clusters,
                facilities,
                topk,
                method=strategy,
                objective_value=None,
            )
            baseline_summaries[strategy] = summary

        best_baseline = min(
            baseline_summaries.values(),
            key=lambda row: (row["total_cost"], row["load_variance"]),
        )
        random_sampling_summary = random_feasible_sampling_baseline(
            clusters,
            facilities,
            topk,
            args.classical_samples,
            SEED + 20_000 + instance_id,
        )
        local_search_summaries = []
        for strategy, summary in baseline_summaries.items():
            initial_values = values_from_strategy(
                clusters,
                facilities,
                topk,
                variable_names,
                strategy,
            )
            initial_assignment = assignment_choice_from_values(
                initial_values,
                clusters,
                topk,
            )
            local_summary = local_search_baseline(
                initial_assignment,
                clusters,
                facilities,
                topk,
            )
            local_summary["method"] = f"local_search_from_{strategy}"
            local_search_summaries.append(local_summary)

        best_local_search = min(
            local_search_summaries,
            key=lambda row: (row["total_cost"], row["load_variance"]),
        )
        best_strong_classical = min(
            [best_baseline, random_sampling_summary, best_local_search],
            key=lambda row: (row["total_cost"], row["load_variance"]),
        )
        qaoa_candidates = []
        for strategy in strategies:
            initial_values = values_from_strategy(
                clusters,
                facilities,
                topk,
                variable_names,
                strategy,
            )
            for mu_value in mu_values:
                for reps in reps_values:
                    result = optimize_qaoa_angles(
                        initial_values,
                        clusters,
                        facilities,
                        topk,
                        variable_names,
                        variable_to_qubit,
                        reps,
                        mu_value,
                        args.starts,
                        args.maxiter,
                        args.quantum_objective,
                        args.cvar_alpha,
                        runtime,
                        qiskit_modules,
                        exact_best_cost,
                        args.shots,
                        SEED + 10_000 * instance_id + 100 * reps + int(10 * mu_value),
                    )
                    result.update(
                        {
                            "instance_id": instance_id,
                            "initial_strategy": strategy,
                            "mu": mu_value,
                            "reps": reps,
                        }
                    )
                    qaoa_candidates.append(result)
                    detail_rows.append(result)

        best_qaoa = min(
            qaoa_candidates,
            key=lambda row: (
                row["best_sample_total_cost"],
                -row["exact_best_probability"],
            ),
        )
        row = {
            "instance_id": instance_id,
            "exact_best_total_cost": exact_best_cost,
            "best_baseline_method": best_baseline["method"],
            "best_baseline_total_cost": best_baseline["total_cost"],
            "random_sampling_total_cost": random_sampling_summary["total_cost"],
            "random_sampling_samples": args.classical_samples,
            "best_local_search_method": best_local_search["method"],
            "best_local_search_total_cost": best_local_search["total_cost"],
            "best_strong_classical_method": best_strong_classical["method"],
            "best_strong_classical_total_cost": best_strong_classical["total_cost"],
            "nearest_total_cost": baseline_summaries.get("nearest", {}).get(
                "total_cost",
                np.nan,
            ),
            "cheap_total_cost": baseline_summaries.get("cheap", {}).get(
                "total_cost",
                np.nan,
            ),
            "load_aware_total_cost": baseline_summaries.get("load_aware", {}).get(
                "total_cost",
                np.nan,
            ),
            "random0_total_cost": baseline_summaries.get("random0", {}).get(
                "total_cost",
                np.nan,
            ),
            "best_qaoa_total_cost": best_qaoa["best_sample_total_cost"],
            "best_qaoa_most_probable_total_cost": best_qaoa[
                "most_probable_total_cost"
            ],
            "best_qaoa_initial_strategy": best_qaoa["initial_strategy"],
            "best_qaoa_mu": best_qaoa["mu"],
            "best_qaoa_reps": best_qaoa["reps"],
            "best_qaoa_shots": best_qaoa["shots"],
            "best_qaoa_exact_probability": best_qaoa["exact_best_probability"],
            "qaoa_gap_to_exact": best_qaoa["best_sample_total_cost"]
            - exact_best_cost,
            "baseline_gap_to_exact": best_baseline["total_cost"] - exact_best_cost,
            "strong_classical_gap_to_exact": best_strong_classical["total_cost"]
            - exact_best_cost,
            "qaoa_beats_best_baseline": best_qaoa["best_sample_total_cost"]
            < best_baseline["total_cost"] - 1e-6,
            "qaoa_beats_strong_classical": best_qaoa["best_sample_total_cost"]
            < best_strong_classical["total_cost"] - 1e-6,
            "nearest_is_trapped": (
                baseline_summaries["nearest"]["total_cost"] > exact_best_cost + 1e-6
                if "nearest" in baseline_summaries
                else False
            ),
        }
        benchmark_rows.append(row)
        print(
            f"instance {instance_id:03d}: exact={exact_best_cost:.2f}, "
            f"baseline={best_baseline['total_cost']:.2f}, "
            f"strong_classical={best_strong_classical['total_cost']:.2f}, "
            f"qaoa_sample={best_qaoa['best_sample_total_cost']:.2f}, "
            f"qaoa_mode={best_qaoa['most_probable_total_cost']:.2f}, "
            f"p_opt={best_qaoa['exact_best_probability']:.4f}"
        )

    benchmark = pd.DataFrame(benchmark_rows)
    details = pd.DataFrame(detail_rows)
    benchmark.to_csv(OUTPUT_DIR / "benchmark_summary.csv", index=False)
    details.to_csv(OUTPUT_DIR / "qaoa_optimizer_details.csv", index=False)

    aggregate = pd.DataFrame(
        [
            {
                "instances": len(benchmark),
                "quantum_objective": args.quantum_objective,
                "cvar_alpha": args.cvar_alpha
                if args.quantum_objective == "cvar"
                else np.nan,
                "nearest_trap_rate": float(benchmark["nearest_is_trapped"].mean()),
                "qaoa_beat_best_baseline_rate": float(
                    benchmark["qaoa_beats_best_baseline"].mean()
                ),
                "qaoa_beat_strong_classical_rate": float(
                    benchmark["qaoa_beats_strong_classical"].mean()
                ),
                "mean_baseline_gap_to_exact": float(
                    benchmark["baseline_gap_to_exact"].mean()
                ),
                "mean_strong_classical_gap_to_exact": float(
                    benchmark["strong_classical_gap_to_exact"].mean()
                ),
                "mean_qaoa_gap_to_exact": float(benchmark["qaoa_gap_to_exact"].mean()),
                "mean_best_qaoa_exact_probability": float(
                    benchmark["best_qaoa_exact_probability"].mean()
                ),
                "mean_qaoa_most_probable_gap_to_exact": float(
                    (
                        benchmark["best_qaoa_most_probable_total_cost"]
                        - benchmark["exact_best_total_cost"]
                    ).mean()
                ),
            }
        ]
    )
    aggregate.to_csv(OUTPUT_DIR / "benchmark_aggregate.csv", index=False)
    print("\nBenchmark aggregate")
    print(aggregate.to_string(index=False))


def main() -> None:
    """CLI entrypoint."""
    run_benchmark(parse_args())


if __name__ == "__main__":
    main()
