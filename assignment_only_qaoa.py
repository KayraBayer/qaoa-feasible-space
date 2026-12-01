"""Assignment-only feasible-space QAOA experiment.

This experiment removes facility-open x_j variables and uses only y_r_j
assignment variables. The default search Hamiltonian uses an amortized opening
cost surrogate so the QAOA operator remains linear/quadratic and practical for
statevector simulation. Exact opening cost is still used when decoding and
auditing measured assignments.

An exact OR opening-cost Hamiltonian is available with ``--opening-mode exact_or``
for reference, but it is much slower because it creates high-order Pauli terms.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_DATASET = "qaoa_hard_demo"
SEED = 42
MU_SWEEP = [0.0, 0.25, 1.0]
QAOA_REPS_LIST = [1, 2]
QAOA_MAXITER = 100


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run assignment-only QAOA.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument(
        "--strategies",
        default="ml_score,nearest,load_aware,random0,random1",
    )
    parser.add_argument("--mu-values", default="0.0,0.25,1.0")
    parser.add_argument("--reps", default="1")
    parser.add_argument("--maxiter", type=int, default=60)
    parser.add_argument(
        "--solver",
        choices=["grid", "optimizer"],
        default="grid",
        help="Use fast statevector grid search or qiskit_algorithms QAOA.",
    )
    parser.add_argument("--gamma-grid", default="0.2,0.6,1.0,1.4")
    parser.add_argument("--beta-grid", default="0.1,0.3,0.6,0.9")
    parser.add_argument(
        "--schedule-families",
        default="tied,anneal,reverse",
        help="Comma-separated p>1 schedule families for the grid solver.",
    )
    parser.add_argument(
        "--opening-mode",
        choices=["amortized", "exact_or"],
        default="amortized",
        help="Use a fast opening-cost surrogate or the slow exact OR Hamiltonian.",
    )
    parser.add_argument(
        "--output-prefix",
        default="assignment_only",
        help="Prefix for generated assignment-only output CSV files.",
    )
    return parser.parse_args()


def import_qiskit_dependencies() -> dict[str, Any]:
    """Import Qiskit dependencies with helpful installation guidance."""
    try:
        from qiskit.circuit import Parameter, QuantumCircuit
        from qiskit.primitives import StatevectorSampler
        from qiskit.quantum_info import SparsePauliOp
        from qiskit.quantum_info import Statevector
        from qiskit_algorithms.minimum_eigensolvers import QAOA
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_algorithms.utils import algorithm_globals
    except ImportError as exc:
        print("Qiskit dependencies are missing or incompatible.")
        print("Install them with:")
        print("  python3 -m venv .venv")
        print("  .venv/bin/pip install -r requirements.txt")
        print(f"\nImport error: {exc}")
        sys.exit(1)

    return {
        "Parameter": Parameter,
        "QuantumCircuit": QuantumCircuit,
        "StatevectorSampler": StatevectorSampler,
        "SparsePauliOp": SparsePauliOp,
        "Statevector": Statevector,
        "QAOA": QAOA,
        "COBYLA": COBYLA,
        "algorithm_globals": algorithm_globals,
    }


def load_inputs(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load reduced dataset tables."""
    clusters = pd.read_csv(data_dir / "clusters.csv")
    facilities = pd.read_csv(data_dir / "facilities.csv")
    topk = pd.read_csv(data_dir / "ml_topk_facilities.csv")
    return clusters, facilities, topk


def y_var(cluster_id: int, facility_id: int) -> str:
    """Return assignment variable name."""
    return f"y_{cluster_id}_{facility_id}"


def make_assignment_variables(topk: pd.DataFrame) -> tuple[list[str], dict[str, int]]:
    """Create a stable assignment-variable order."""
    variable_names = [
        y_var(int(row["cluster_id"]), int(row["facility_id"]))
        for _, row in topk.sort_values(["cluster_id", "facility_id"]).iterrows()
    ]
    return variable_names, {name: index for index, name in enumerate(variable_names)}


def z_label(num_qubits: int, qubits: tuple[int, ...]) -> str:
    """Build a Pauli-Z label for the given qubits."""
    chars = ["I"] * num_qubits
    for qubit in qubits:
        chars[num_qubits - 1 - qubit] = "Z"
    return "".join(chars)


def add_pauli_term(
    terms: dict[str, float],
    num_qubits: int,
    qubits: tuple[int, ...],
    coefficient: float,
) -> None:
    """Accumulate Pauli terms by label."""
    label = z_label(num_qubits, qubits)
    terms[label] = terms.get(label, 0.0) + float(coefficient)


def add_binary_linear(
    terms: dict[str, float],
    num_qubits: int,
    qubit: int,
    coefficient: float,
) -> None:
    """Add coefficient * y where y = (1 - Z) / 2."""
    add_pauli_term(terms, num_qubits, tuple(), coefficient / 2)
    add_pauli_term(terms, num_qubits, (qubit,), -coefficient / 2)


def add_binary_quadratic(
    terms: dict[str, float],
    num_qubits: int,
    left: int,
    right: int,
    coefficient: float,
) -> None:
    """Add coefficient * y_left * y_right."""
    add_pauli_term(terms, num_qubits, tuple(), coefficient / 4)
    add_pauli_term(terms, num_qubits, (left,), -coefficient / 4)
    add_pauli_term(terms, num_qubits, (right,), -coefficient / 4)
    add_pauli_term(terms, num_qubits, tuple(sorted((left, right))), coefficient / 4)


def add_polynomial_linear(
    linear: dict[int, float],
    qubit: int,
    coefficient: float,
) -> None:
    """Accumulate a linear binary-polynomial term."""
    linear[qubit] = linear.get(qubit, 0.0) + float(coefficient)


def add_polynomial_quadratic(
    quadratic: dict[tuple[int, int], float],
    left: int,
    right: int,
    coefficient: float,
) -> None:
    """Accumulate a quadratic binary-polynomial term."""
    key = tuple(sorted((left, right)))
    quadratic[key] = quadratic.get(key, 0.0) + float(coefficient)


def build_search_polynomial(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    variable_to_qubit: dict[str, int],
    mu_load_balance: float,
    opening_mode: str,
) -> tuple[dict[int, float], dict[tuple[int, int], float], float]:
    """Build the assignment-only search objective as a binary polynomial."""
    if opening_mode != "amortized":
        raise ValueError("The fast grid solver supports --opening-mode amortized only.")

    linear: dict[int, float] = {}
    quadratic: dict[tuple[int, int], float] = {}
    constant = 0.0

    facility_opening_cost = facilities.set_index("facility_id")["opening_cost"].to_dict()
    candidate_counts = topk.groupby("facility_id").size().to_dict()

    # Linear service cost plus an amortized opening-cost share.
    for _, row in topk.iterrows():
        cluster_id = int(row["cluster_id"])
        facility_id = int(row["facility_id"])
        qubit = variable_to_qubit[y_var(cluster_id, facility_id)]
        opening_share = float(facility_opening_cost[facility_id]) / float(
            candidate_counts[facility_id]
        )
        add_polynomial_linear(
            linear,
            qubit,
            float(row["service_cost"]) + opening_share,
        )

    # Quadratic load-spreading surrogate: mu * sum_j (L_j - target_load)^2.
    if mu_load_balance > 0:
        target_load = float(clusters["total_demand"].sum()) / len(facilities)
        for _, facility in facilities.iterrows():
            facility_id = int(facility["facility_id"])
            rows = topk[topk["facility_id"] == facility_id].to_dict("records")
            for row in rows:
                qubit = variable_to_qubit[y_var(int(row["cluster_id"]), facility_id)]
                demand = float(row["total_demand"])
                add_polynomial_linear(
                    linear,
                    qubit,
                    mu_load_balance * (demand**2 - 2 * target_load * demand),
                )

            for left, right in itertools.combinations(rows, 2):
                left_qubit = variable_to_qubit[
                    y_var(int(left["cluster_id"]), facility_id)
                ]
                right_qubit = variable_to_qubit[
                    y_var(int(right["cluster_id"]), facility_id)
                ]
                add_polynomial_quadratic(
                    quadratic,
                    left_qubit,
                    right_qubit,
                    mu_load_balance
                    * 2
                    * float(left["total_demand"])
                    * float(right["total_demand"]),
                )

            constant += mu_load_balance * target_load**2

    return linear, quadratic, constant


def polynomial_value(
    values: dict[str, float],
    variable_names: list[str],
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    constant: float,
) -> float:
    """Evaluate a binary-polynomial search objective."""
    bits = [values.get(name, 0.0) for name in variable_names]
    objective = float(constant)
    for qubit, coefficient in linear.items():
        objective += coefficient * bits[qubit]
    for (left, right), coefficient in quadratic.items():
        objective += coefficient * bits[left] * bits[right]
    return float(objective)


def build_cost_hamiltonian(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    variable_to_qubit: dict[str, int],
    qiskit_modules: dict[str, Any],
    mu_load_balance: float,
    opening_mode: str,
) -> Any:
    """Build assignment-only cost Hamiltonian as a SparsePauliOp."""
    SparsePauliOp = qiskit_modules["SparsePauliOp"]
    num_qubits = len(variable_to_qubit)
    terms: dict[str, float] = {}

    # Service cost.
    for _, row in topk.iterrows():
        qubit = variable_to_qubit[y_var(int(row["cluster_id"]), int(row["facility_id"]))]
        add_binary_linear(terms, num_qubits, qubit, float(row["service_cost"]))

    if opening_mode == "amortized":
        # Fast surrogate: spread a facility's fixed opening cost across the
        # assignment variables that can open it. Decoding still evaluates the
        # exact fixed opening cost once per opened facility.
        candidate_counts = topk.groupby("facility_id").size().to_dict()
        for _, row in topk.iterrows():
            facility_id = int(row["facility_id"])
            qubit = variable_to_qubit[y_var(int(row["cluster_id"]), facility_id)]
            opening_cost = float(
                facilities.loc[
                    facilities["facility_id"] == facility_id,
                    "opening_cost",
                ].iloc[0]
            )
            add_binary_linear(
                terms,
                num_qubits,
                qubit,
                opening_cost / float(candidate_counts[facility_id]),
            )
    elif opening_mode == "exact_or":
        # Exact opening cost: f_j * OR_r(y_r_j). This is faithful but can be
        # exponentially expensive in the number of candidate clusters per
        # facility, so it is not the default search Hamiltonian.
        for _, facility in facilities.iterrows():
            facility_id = int(facility["facility_id"])
            facility_vars = [
                variable_to_qubit[y_var(int(row["cluster_id"]), facility_id)]
                for _, row in topk[topk["facility_id"] == facility_id].iterrows()
            ]
            if not facility_vars:
                continue

            opening_cost = float(facility["opening_cost"])
            scale = opening_cost / (2 ** len(facility_vars))
            add_pauli_term(terms, num_qubits, tuple(), opening_cost - scale)

            for subset_size in range(1, len(facility_vars) + 1):
                for subset in itertools.combinations(facility_vars, subset_size):
                    add_pauli_term(terms, num_qubits, tuple(sorted(subset)), -scale)
    else:
        raise ValueError(f"Unsupported opening mode: {opening_mode}")

    # Load-spreading objective: mu * sum_j (L_j - target_load)^2.
    if mu_load_balance > 0:
        target_load = float(clusters["total_demand"].sum()) / len(facilities)
        for _, facility in facilities.iterrows():
            facility_id = int(facility["facility_id"])
            rows = topk[topk["facility_id"] == facility_id].to_dict("records")
            for row in rows:
                qubit = variable_to_qubit[y_var(int(row["cluster_id"]), facility_id)]
                demand = float(row["total_demand"])
                add_binary_linear(
                    terms,
                    num_qubits,
                    qubit,
                    mu_load_balance * (demand**2 - 2 * target_load * demand),
                )

            for left, right in itertools.combinations(rows, 2):
                left_qubit = variable_to_qubit[
                    y_var(int(left["cluster_id"]), facility_id)
                ]
                right_qubit = variable_to_qubit[
                    y_var(int(right["cluster_id"]), facility_id)
                ]
                add_binary_quadratic(
                    terms,
                    num_qubits,
                    left_qubit,
                    right_qubit,
                    mu_load_balance
                    * 2
                    * float(left["total_demand"])
                    * float(right["total_demand"]),
                )

            add_pauli_term(terms, num_qubits, tuple(), mu_load_balance * target_load**2)

    paulis = [(label, coeff) for label, coeff in terms.items() if abs(coeff) > 1e-9]
    return SparsePauliOp.from_list(paulis).simplify()


def build_xy_mixer_and_initial_state(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    variable_to_qubit: dict[str, int],
    qiskit_modules: dict[str, Any],
    strategy: str,
) -> tuple[Any, Any]:
    """Build XY mixer and a feasible one-hot initial state."""
    QuantumCircuit = qiskit_modules["QuantumCircuit"]
    Parameter = qiskit_modules["Parameter"]
    beta = Parameter("beta")
    num_qubits = len(variable_to_qubit)
    mixer = QuantumCircuit(num_qubits, name="assignment_xy_mixer")
    initial_state = QuantumCircuit(num_qubits, name=f"init_{strategy}")

    current_loads = {
        int(facility_id): 0.0 for facility_id in facilities["facility_id"].astype(int)
    }
    capacity_by_facility = facilities.set_index("facility_id")["capacity"].to_dict()

    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        candidates = topk[topk["cluster_id"] == cluster_id].copy()
        qubits = [
            variable_to_qubit[y_var(cluster_id, int(row["facility_id"]))]
            for _, row in candidates.iterrows()
        ]

        for left, right in itertools.combinations(qubits, 2):
            mixer.rxx(2 * beta, left, right)
            mixer.ryy(2 * beta, left, right)

        if strategy.startswith("random"):
            suffix = strategy.removeprefix("random")
            offset = int(suffix) if suffix else 0
            rng = np.random.default_rng(SEED + offset + cluster_id)
            selected = candidates.iloc[int(rng.integers(0, len(candidates)))]
        elif strategy == "nearest":
            selected = candidates.sort_values("distance").iloc[0]
        elif strategy == "load_aware":
            scored = []
            for _, row in candidates.iterrows():
                facility_id = int(row["facility_id"])
                projected_load = current_loads[facility_id] + float(row["total_demand"])
                utilization = projected_load / float(capacity_by_facility[facility_id])
                score = float(row["service_cost"]) + 1500.0 * utilization**2
                scored.append((score, row))
            selected = min(scored, key=lambda item: item[0])[1]
        elif strategy == "ml_score":
            selected = candidates.sort_values(
                ["ml_score", "service_cost"],
                ascending=[False, True],
            ).iloc[0]
        else:
            raise ValueError(f"Unknown initial strategy: {strategy}")

        facility_id = int(selected["facility_id"])
        current_loads[facility_id] += float(selected["total_demand"])
        initial_state.x(variable_to_qubit[y_var(cluster_id, facility_id)])

    return mixer, initial_state


def assignment_qubit_groups(
    clusters: pd.DataFrame,
    topk: pd.DataFrame,
    variable_to_qubit: dict[str, int],
) -> list[list[int]]:
    """Return qubits grouped by cluster one-hot assignment block."""
    groups = []
    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        candidates = topk[topk["cluster_id"] == cluster_id].copy()
        groups.append(
            [
                variable_to_qubit[y_var(cluster_id, int(row["facility_id"]))]
                for _, row in candidates.iterrows()
            ]
        )
    return groups


def cost_scale_from_polynomial(
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
) -> float:
    """Choose a scale so QAOA phase angles remain numerically reasonable."""
    coefficients = [abs(value) for value in linear.values()]
    coefficients.extend(abs(value) for value in quadratic.values())
    return max(coefficients) if coefficients else 1.0


def apply_cost_layer(
    circuit: Any,
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    gamma: float,
    scale: float,
) -> None:
    """Apply exp(-i gamma C) for a binary linear/quadratic cost surrogate."""
    scaled_gamma = gamma / scale
    for qubit, coefficient in linear.items():
        circuit.rz(-scaled_gamma * coefficient, qubit)

    for (left, right), coefficient in quadratic.items():
        circuit.rz(-scaled_gamma * coefficient / 2.0, left)
        circuit.rz(-scaled_gamma * coefficient / 2.0, right)
        circuit.rzz(scaled_gamma * coefficient / 2.0, left, right)


def apply_xy_mixer_layer(circuit: Any, groups: list[list[int]], beta: float) -> None:
    """Apply an all-to-all XY mixer inside each cluster assignment block."""
    for qubits in groups:
        for left, right in itertools.combinations(qubits, 2):
            circuit.rxx(2 * beta, left, right)
            circuit.ryy(2 * beta, left, right)


def grid_qaoa_state(
    initial_state: Any,
    groups: list[list[int]],
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    schedule: list[tuple[float, float]],
    cost_scale: float,
    qiskit_modules: dict[str, Any],
) -> Any:
    """Build and simulate a small assignment-only QAOA circuit."""
    QuantumCircuit = qiskit_modules["QuantumCircuit"]
    Statevector = qiskit_modules["Statevector"]
    circuit = QuantumCircuit(initial_state.num_qubits)
    circuit.compose(initial_state, inplace=True)
    for gamma, beta in schedule:
        apply_cost_layer(circuit, linear, quadratic, gamma, cost_scale)
        apply_xy_mixer_layer(circuit, groups, beta)
    return Statevector.from_instruction(circuit)


def make_angle_schedules(
    reps: int,
    gamma_values: list[float],
    beta_values: list[float],
    schedule_families: list[str],
) -> list[tuple[str, list[tuple[float, float]]]]:
    """Create compact per-layer angle schedules for grid-style QAOA search."""
    schedules: list[tuple[str, list[tuple[float, float]]]] = []
    for gamma in gamma_values:
        for beta in beta_values:
            base_name = f"g{str(gamma).replace('.', 'p')}_b{str(beta).replace('.', 'p')}"
            if reps == 1:
                schedules.append((base_name, [(gamma, beta)]))
                continue

            if "tied" in schedule_families:
                schedules.append((f"tied_{base_name}", [(gamma, beta)] * reps))

            layer_positions = np.linspace(0.0, 1.0, reps)
            if "anneal" in schedule_families:
                schedule = [
                    (gamma * (0.5 + position), beta * (1.5 - position))
                    for position in layer_positions
                ]
                schedules.append((f"anneal_{base_name}", schedule))

            if "reverse" in schedule_families:
                schedule = [
                    (gamma * (1.5 - position), beta * (0.5 + position))
                    for position in layer_positions
                ]
                schedules.append((f"reverse_{base_name}", schedule))

            if "front" in schedule_families:
                schedule = [
                    (gamma * (1.2 if layer == 0 else 0.8), beta)
                    for layer in range(reps)
                ]
                schedules.append((f"front_{base_name}", schedule))

            if "back" in schedule_families:
                schedule = [
                    (gamma * (0.8 if layer < reps - 1 else 1.2), beta)
                    for layer in range(reps)
                ]
                schedules.append((f"back_{base_name}", schedule))

    return schedules


def select_best_grid_measurement(
    probabilities: dict[str, float],
    variable_names: list[str],
    clusters: pd.DataFrame,
    topk: pd.DataFrame,
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    constant: float,
) -> tuple[dict[str, float], float, str, float]:
    """Pick the lowest-surrogate-cost measured bitstring from a distribution."""
    best_values: dict[str, float] | None = None
    best_objective = np.inf
    best_bitstring = ""
    best_probability = 0.0

    for bitstring, probability in probabilities.items():
        if probability < 1e-12:
            continue
        values = bitstring_to_values(bitstring, variable_names)
        repaired = repair_one_hot(values, clusters, topk)
        objective = polynomial_value(
            repaired,
            variable_names,
            linear,
            quadratic,
            constant,
        )
        if (
            objective < best_objective - 1e-9
            or (
                abs(objective - best_objective) <= 1e-9
                and probability > best_probability
            )
        ):
            best_values = repaired
            best_objective = objective
            best_bitstring = bitstring
            best_probability = float(probability)

    if best_values is None:
        raise RuntimeError("No measurement probabilities were available.")
    return best_values, float(best_objective), best_bitstring, best_probability


def select_most_probable_measurement(
    probabilities: dict[str, float],
    variable_names: list[str],
    clusters: pd.DataFrame,
    topk: pd.DataFrame,
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    constant: float,
) -> tuple[dict[str, float], float, str, float]:
    """Pick the most likely measured bitstring from a distribution."""
    bitstring, probability = max(probabilities.items(), key=lambda item: item[1])
    values = bitstring_to_values(bitstring, variable_names)
    repaired = repair_one_hot(values, clusters, topk)
    objective = polynomial_value(
        repaired,
        variable_names,
        linear,
        quadratic,
        constant,
    )
    return repaired, float(objective), bitstring, float(probability)


def exact_cost_probability(
    probabilities: dict[str, float],
    variable_names: list[str],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    target_cost: float,
    tolerance: float = 1e-6,
) -> float:
    """Sum probability mass assigned to repaired samples with a target true cost."""
    total_probability = 0.0
    for bitstring, probability in probabilities.items():
        if probability < 1e-12:
            continue
        values = bitstring_to_values(bitstring, variable_names)
        repaired = repair_one_hot(values, clusters, topk)
        summary, _, _ = decode_assignment(
            repaired,
            clusters,
            facilities,
            topk,
            method="probability_audit",
            objective_value=None,
        )
        if summary["feasible"] and abs(summary["total_cost"] - target_cost) <= tolerance:
            total_probability += float(probability)
    return float(total_probability)


def expected_polynomial_value(
    probabilities: dict[str, float],
    variable_names: list[str],
    clusters: pd.DataFrame,
    topk: pd.DataFrame,
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    constant: float,
) -> float:
    """Compute expected search-objective value from statevector probabilities."""
    expectation = 0.0
    for bitstring, probability in probabilities.items():
        if probability < 1e-12:
            continue
        values = bitstring_to_values(bitstring, variable_names)
        repaired = repair_one_hot(values, clusters, topk)
        expectation += float(probability) * polynomial_value(
            repaired,
            variable_names,
            linear,
            quadratic,
            constant,
        )
    return float(expectation)


def solve_grid_qaoa(
    initial_state: Any,
    groups: list[list[int]],
    variable_names: list[str],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    linear: dict[int, float],
    quadratic: dict[tuple[int, int], float],
    constant: float,
    reps: int,
    gamma_values: list[float],
    beta_values: list[float],
    schedule_families: list[str],
    exact_best_cost: float,
    qiskit_modules: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Run a deterministic small grid search over QAOA parameters."""
    cost_scale = cost_scale_from_polynomial(linear, quadratic)
    best_grid: dict[str, float] | None = None
    best_probabilities: dict[str, float] | None = None
    schedules = make_angle_schedules(
        reps,
        gamma_values,
        beta_values,
        schedule_families,
    )

    for schedule_name, schedule in schedules:
        state = grid_qaoa_state(
            initial_state,
            groups,
            linear,
            quadratic,
            schedule,
            cost_scale,
            qiskit_modules,
        )
        probabilities = state.probabilities_dict()
        expectation = expected_polynomial_value(
            probabilities,
            variable_names,
            clusters,
            topk,
            linear,
            quadratic,
            constant,
        )
        if best_grid is None or expectation < best_grid["expected_search_cost"]:
            best_grid = {
                "schedule_name": schedule_name,
                "gamma": float(schedule[0][0]),
                "beta": float(schedule[0][1]),
                "gamma_schedule": " ".join(f"{item[0]:.6g}" for item in schedule),
                "beta_schedule": " ".join(f"{item[1]:.6g}" for item in schedule),
                "expected_search_cost": float(expectation),
                "cost_scale": float(cost_scale),
                "num_schedules_evaluated": len(schedules),
            }
            best_probabilities = probabilities

    if best_grid is None or best_probabilities is None:
        raise RuntimeError("Grid QAOA did not evaluate any parameter points.")

    values, search_cost, bitstring, probability = select_best_grid_measurement(
        best_probabilities,
        variable_names,
        clusters,
        topk,
        linear,
        quadratic,
        constant,
    )
    best_grid["best_measurement_search_cost"] = float(search_cost)
    best_grid["best_measurement_probability"] = float(probability)
    best_grid["best_measurement_bitstring"] = bitstring
    most_values, most_cost, most_bitstring, most_probability = (
        select_most_probable_measurement(
            best_probabilities,
            variable_names,
            clusters,
            topk,
            linear,
            quadratic,
            constant,
        )
    )
    best_grid["most_probable_search_cost"] = float(most_cost)
    best_grid["most_probable_probability"] = float(most_probability)
    best_grid["most_probable_bitstring"] = most_bitstring
    best_grid["exact_best_probability"] = exact_cost_probability(
        best_probabilities,
        variable_names,
        clusters,
        facilities,
        topk,
        exact_best_cost,
    )
    return values, most_values, best_grid


def make_initial_points(reps: int) -> list[tuple[str, list[float]]]:
    """Return deterministic initial angle choices."""
    return [
        ("warm_0p1", [0.1] * (2 * reps)),
        ("balanced_0p4_0p2", [0.4, 0.2] * reps),
        ("wide_0p8_0p35", [0.8, 0.35] * reps),
    ]


def solve_qaoa(
    operator: Any,
    mixer: Any,
    initial_state: Any,
    reps: int,
    initial_point: list[float],
    qiskit_modules: dict[str, Any],
    maxiter: int,
) -> Any:
    """Run QAOA directly on a SparsePauliOp."""
    QAOA = qiskit_modules["QAOA"]
    COBYLA = qiskit_modules["COBYLA"]
    StatevectorSampler = qiskit_modules["StatevectorSampler"]
    algorithm_globals = qiskit_modules["algorithm_globals"]
    algorithm_globals.random_seed = SEED

    qaoa = QAOA(
        sampler=StatevectorSampler(seed=SEED),
        optimizer=COBYLA(maxiter=maxiter),
        reps=reps,
        initial_state=initial_state,
        mixer=mixer,
        initial_point=initial_point,
    )
    return qaoa.compute_minimum_eigenvalue(operator)


def bitstring_to_values(bitstring: str, variable_names: list[str]) -> dict[str, float]:
    """Map Qiskit measurement bitstring to variable values."""
    bits = [int(bit) for bit in bitstring[::-1]]
    return {name: float(bits[index]) for index, name in enumerate(variable_names)}


def best_measurement_to_values(result: Any, variable_names: list[str]) -> dict[str, float]:
    """Extract best bitstring from a QAOA result."""
    if hasattr(result, "best_measurement") and result.best_measurement:
        return bitstring_to_values(result.best_measurement["bitstring"], variable_names)

    distribution = getattr(result, "eigenstate", {})
    if not distribution:
        raise RuntimeError("QAOA result does not expose a measurement distribution.")

    best_key = max(distribution, key=distribution.get)
    if isinstance(best_key, str):
        bitstring = best_key
    else:
        bitstring = format(int(best_key), f"0{len(variable_names)}b")
    return bitstring_to_values(bitstring, variable_names)


def repair_one_hot(
    values: dict[str, float],
    clusters: pd.DataFrame,
    topk: pd.DataFrame,
) -> dict[str, float]:
    """Repair a measurement to one assignment per cluster if needed."""
    repaired = {name: 0.0 for name in values}
    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        candidates = topk[topk["cluster_id"] == cluster_id].copy()
        selected = []
        for _, row in candidates.iterrows():
            facility_id = int(row["facility_id"])
            name = y_var(cluster_id, facility_id)
            if values.get(name, 0.0) >= 0.5:
                selected.append(row)

        if selected:
            choice = min(selected, key=lambda row: float(row["service_cost"]))
        else:
            choice = candidates.sort_values("service_cost").iloc[0]
        repaired[y_var(cluster_id, int(choice["facility_id"]))] = 1.0
    return repaired


def decode_assignment(
    values: dict[str, float],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    method: str,
    objective_value: float | None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Decode assignment-only bit values into cost and load metrics."""
    rows = []
    assigned_once = True
    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        selected = []
        for _, row in topk[topk["cluster_id"] == cluster_id].iterrows():
            facility_id = int(row["facility_id"])
            if values.get(y_var(cluster_id, facility_id), 0.0) >= 0.5:
                selected.append(row)
        if len(selected) != 1:
            assigned_once = False
            continue
        row = selected[0]
        rows.append(
            {
                "method": method,
                "cluster_id": cluster_id,
                "facility_id": int(row["facility_id"]),
                "service_cost": float(row["service_cost"]),
                "total_demand": float(row["total_demand"]),
            }
        )

    assignments = pd.DataFrame(rows)
    open_facilities = sorted(assignments["facility_id"].unique()) if len(assignments) else []
    service_cost = float(assignments["service_cost"].sum()) if len(assignments) else 0.0
    opening_cost = float(
        facilities[facilities["facility_id"].isin(open_facilities)]["opening_cost"].sum()
    )
    loads = facilities[["facility_id", "capacity"]].copy()
    if len(assignments):
        load_by_facility = assignments.groupby("facility_id", as_index=False)[
            "total_demand"
        ].sum()
        loads = loads.merge(load_by_facility, on="facility_id", how="left")
        loads = loads.rename(columns={"total_demand": "load"})
        loads["load"] = loads["load"].fillna(0.0)
    else:
        loads["load"] = 0.0
    loads["method"] = method
    loads["is_open"] = loads["facility_id"].isin(open_facilities)
    loads["unused_capacity"] = loads["capacity"] - loads["load"]
    loads["utilization"] = loads["load"] / loads["capacity"]
    loads["is_overloaded"] = loads["load"] > loads["capacity"]

    summary = {
        "method": method,
        "objective_value": objective_value,
        "total_service_cost": service_cost,
        "total_opening_cost": opening_cost,
        "total_cost": service_cost + opening_cost,
        "load_variance": float(np.var(loads["load"], ddof=0)),
        "feasible": bool(assigned_once),
        "opened_facilities": " ".join(map(str, open_facilities)),
    }
    return summary, assignments, loads


def enumerate_exact(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
) -> pd.DataFrame:
    """Enumerate exact feasible assignment-only solutions."""
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())
    choices = [
        topk[topk["cluster_id"] == cluster_id].to_dict("records")
        for cluster_id in cluster_ids
    ]
    summaries = []
    for index, assignment in enumerate(itertools.product(*choices)):
        values = {}
        for row in assignment:
            values[y_var(int(row["cluster_id"]), int(row["facility_id"]))] = 1.0
        summary, _, _ = decode_assignment(
            values,
            clusters,
            facilities,
            topk,
            method=f"exact_assignment_only_{index}",
            objective_value=None,
        )
        summaries.append(summary)
    return pd.DataFrame(summaries).sort_values(["total_cost", "load_variance"])


def main() -> None:
    """Run assignment-only QAOA and save audit outputs."""
    args = parse_args()
    data_dir = Path("outputs") / args.dataset
    qiskit_modules = import_qiskit_dependencies()
    clusters, facilities, topk = load_inputs(data_dir)
    variable_names, variable_to_qubit = make_assignment_variables(topk)

    strategies = [item.strip() for item in args.strategies.split(",") if item.strip()]
    mu_values = [float(item.strip()) for item in args.mu_values.split(",") if item.strip()]
    reps_values = [int(item.strip()) for item in args.reps.split(",") if item.strip()]
    gamma_values = [
        float(item.strip()) for item in args.gamma_grid.split(",") if item.strip()
    ]
    beta_values = [
        float(item.strip()) for item in args.beta_grid.split(",") if item.strip()
    ]
    schedule_families = [
        item.strip()
        for item in args.schedule_families.split(",")
        if item.strip()
    ]

    exact = enumerate_exact(clusters, facilities, topk)
    exact.to_csv(data_dir / f"{args.output_prefix}_exact_rankings.csv", index=False)

    result_rows = []
    assignment_tables = []
    load_tables = []

    print(f"Assignment-only QAOA dataset: {args.dataset}")
    print(f"  qubits: {len(variable_names)}")
    print(f"  solver: {args.solver}")
    print(f"  opening search mode: {args.opening_mode}")
    print(f"  exact best total cost: {exact.iloc[0]['total_cost']:.3f}")

    for mu_value in mu_values:
        linear: dict[int, float] = {}
        quadratic: dict[tuple[int, int], float] = {}
        constant = 0.0
        operator = None
        if args.solver == "grid":
            linear, quadratic, constant = build_search_polynomial(
                clusters,
                facilities,
                topk,
                variable_to_qubit,
                mu_load_balance=mu_value,
                opening_mode=args.opening_mode,
            )
            print(
                f"\nmu={mu_value}, search terms="
                f"{len(linear)} linear + {len(quadratic)} quadratic"
            )
        else:
            operator = build_cost_hamiltonian(
                clusters,
                facilities,
                topk,
                variable_to_qubit,
                qiskit_modules,
                mu_load_balance=mu_value,
                opening_mode=args.opening_mode,
            )
            print(f"\nmu={mu_value}, Hamiltonian terms={len(operator)}")

        for strategy in strategies:
            mixer, initial_state = build_xy_mixer_and_initial_state(
                clusters,
                facilities,
                topk,
                variable_to_qubit,
                qiskit_modules,
                strategy,
            )
            groups = assignment_qubit_groups(clusters, topk, variable_to_qubit)
            for reps in reps_values:
                if args.solver == "grid":
                    method = (
                        f"assignment_only_mu{str(mu_value).replace('.', 'p')}_"
                        f"{args.opening_mode}_{strategy}_p{reps}_grid"
                    )
                    try:
                        best_values, most_values, grid_info = solve_grid_qaoa(
                            initial_state,
                            groups,
                            variable_names,
                            clusters,
                            facilities,
                            topk,
                            linear,
                            quadratic,
                            constant,
                            reps,
                            gamma_values,
                            beta_values,
                            schedule_families,
                            float(exact.iloc[0]["total_cost"]),
                            qiskit_modules,
                        )
                    except Exception as exc:
                        print(f"  {method} failed: {exc}")
                        continue

                    decoded_variants = [
                        ("best_measurement", best_values),
                        ("most_probable", most_values),
                    ]
                    for variant_name, values in decoded_variants:
                        summary, assignments, loads = decode_assignment(
                            values,
                            clusters,
                            facilities,
                            topk,
                            method=f"{method}_{variant_name}",
                            objective_value=grid_info["expected_search_cost"],
                        )
                        summary.update(grid_info)
                        summary["selection_rule"] = variant_name
                        result_rows.append(summary)
                        assignment_tables.append(assignments)
                        load_tables.append(loads)

                    best_summary = result_rows[-2]
                    most_summary = result_rows[-1]
                    print(
                        f"  {method}: best={best_summary['total_cost']:.3f} "
                        f"(p={grid_info['best_measurement_probability']:.4f}), "
                        f"most_probable={most_summary['total_cost']:.3f} "
                        f"(p={grid_info['most_probable_probability']:.4f}), "
                        f"p_opt={grid_info['exact_best_probability']:.4f}, "
                        f"schedule={grid_info['schedule_name']}"
                    )
                else:
                    for point_name, initial_point in make_initial_points(reps):
                        method = (
                            f"assignment_only_mu{str(mu_value).replace('.', 'p')}_"
                            f"{args.opening_mode}_{strategy}_p{reps}_{point_name}"
                        )
                        try:
                            result = solve_qaoa(
                                operator,
                                mixer,
                                initial_state,
                                reps,
                                initial_point,
                                qiskit_modules,
                                maxiter=args.maxiter,
                            )
                        except Exception as exc:
                            print(f"  {method} failed: {exc}")
                            continue

                        values = best_measurement_to_values(result, variable_names)
                        repaired = repair_one_hot(values, clusters, topk)
                        summary, assignments, loads = decode_assignment(
                            repaired,
                            clusters,
                            facilities,
                            topk,
                            method=method,
                            objective_value=float(np.real(result.eigenvalue)),
                        )
                        result_rows.append(summary)
                        assignment_tables.append(assignments)
                        load_tables.append(loads)
                        print(
                            f"  {method}: cost={summary['total_cost']:.3f}, "
                            f"feasible={summary['feasible']}"
                        )

    results = pd.DataFrame(result_rows).sort_values(["total_cost", "load_variance"])
    results.to_csv(data_dir / f"{args.output_prefix}_qaoa_results.csv", index=False)
    if assignment_tables:
        pd.concat(assignment_tables, ignore_index=True).to_csv(
            data_dir / f"{args.output_prefix}_qaoa_assignments.csv",
            index=False,
        )
        pd.concat(load_tables, ignore_index=True).to_csv(
            data_dir / f"{args.output_prefix}_qaoa_facility_loads.csv",
            index=False,
        )

    best = results.iloc[0]
    if "selection_rule" in results.columns:
        most_probable_results = results[results["selection_rule"] == "most_probable"]
    else:
        most_probable_results = pd.DataFrame()
    best_most_probable = (
        most_probable_results.sort_values(["total_cost", "load_variance"]).iloc[0]
        if len(most_probable_results)
        else best
    )
    summary = pd.DataFrame(
        [
            {
                "dataset": args.dataset,
                "opening_search_mode": args.opening_mode,
                "assignment_only_qubits": len(variable_names),
                "previous_qubits_n_plus_cK": len(variable_names) + len(facilities),
                "exact_best_total_cost": exact.iloc[0]["total_cost"],
                "best_postselected_method": best["method"],
                "best_postselected_total_cost": best["total_cost"],
                "best_postselected_probability": best.get(
                    "best_measurement_probability",
                    np.nan,
                ),
                "postselected_gap_to_exact": best["total_cost"]
                - exact.iloc[0]["total_cost"],
                "best_most_probable_method": best_most_probable["method"],
                "best_most_probable_total_cost": best_most_probable["total_cost"],
                "most_probable_gap_to_exact": best_most_probable["total_cost"]
                - exact.iloc[0]["total_cost"],
                "postselected_matches_exact": abs(
                    best["total_cost"] - exact.iloc[0]["total_cost"]
                )
                < 1e-6,
                "most_probable_matches_exact": abs(
                    best_most_probable["total_cost"] - exact.iloc[0]["total_cost"]
                )
                < 1e-6,
            }
        ]
    )
    summary.to_csv(data_dir / f"{args.output_prefix}_qaoa_summary.csv", index=False)
    print("\nAssignment-only summary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
