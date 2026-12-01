"""Qiskit QAOA experiment for a reduced small dataset instance.

By default this script uses outputs/small_qaoa_demo, but another small dataset
folder can be selected with --dataset. It builds a reduced facility-location
QuadraticProgram from the ML Top-K candidate graph, converts it to QUBO, solves
a classical benchmark, and then runs QAOA variants.
"""

from __future__ import annotations

import itertools
import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DATASET_NAME = "small_qaoa_demo"
DATA_DIR = Path("outputs") / DATASET_NAME
LAMBDA_OPEN = 20000.0
ASSIGNMENT_PENALTY = 50000.0
MU_LOAD_BALANCE = 1.0
MU_SWEEP = [0.0, 1.0, 2.0]
INCLUDE_LOAD_BALANCE = True
QAOA_REPS_LIST = [1, 2, 3]
QAOA_MAXITER = 80
SEED = 42
MAX_NUMPY_EXACT_QUBO_VARS = 20
MAX_STATEVECTOR_QAOA_VARS = 20
QAOA_SHOTS = 1024


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run reduced QAOA experiment.")
    parser.add_argument(
        "--dataset",
        default=DATASET_NAME,
        help="Dataset folder under outputs/ to use for QAOA.",
    )
    parser.add_argument(
        "--strategies",
        default="ml_score,nearest,capacity_slack,load_aware,random0,random1",
        help="Comma-separated feasible initial-state strategies.",
    )
    parser.add_argument(
        "--mu-values",
        default="0.0,1.0,2.0",
        help="Comma-separated load-balance mu values for feasible-XY sweep.",
    )
    return parser.parse_args()


def import_qiskit_dependencies() -> dict[str, Any]:
    """Import Qiskit dependencies with helpful installation guidance."""
    try:
        from qiskit.primitives import StatevectorSampler
        from qiskit.circuit import Parameter, QuantumCircuit
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_aer import AerSimulator
        try:
            from qiskit_aer.primitives import SamplerV2 as AerSampler
        except ImportError:
            from qiskit_aer.primitives import Sampler as AerSampler
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_algorithms.utils import algorithm_globals
        from qiskit_optimization.algorithms import MinimumEigenOptimizer
        from qiskit_optimization.converters import QuadraticProgramToQubo
        from qiskit_optimization.minimum_eigensolvers import NumPyMinimumEigensolver, QAOA
        from qiskit_optimization.problems import QuadraticProgram
    except ImportError as exc:
        print("Qiskit dependencies are missing or incompatible.")
        print("Install them with:")
        print("  python3 -m venv .venv")
        print("  .venv/bin/pip install -r requirements.txt")
        print("or directly:")
        print(
            "  pip install qiskit qiskit-optimization qiskit-aer "
            "qiskit-algorithms"
        )
        print(f"\nImport error: {exc}")
        sys.exit(1)

    return {
        "StatevectorSampler": StatevectorSampler,
        "Parameter": Parameter,
        "QuantumCircuit": QuantumCircuit,
        "AerSimulator": AerSimulator,
        "AerSampler": AerSampler,
        "generate_preset_pass_manager": generate_preset_pass_manager,
        "COBYLA": COBYLA,
        "algorithm_globals": algorithm_globals,
        "MinimumEigenOptimizer": MinimumEigenOptimizer,
        "QuadraticProgramToQubo": QuadraticProgramToQubo,
        "NumPyMinimumEigensolver": NumPyMinimumEigensolver,
        "QAOA": QAOA,
        "QuadraticProgram": QuadraticProgram,
    }


def load_inputs(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the reduced small instance and greedy baseline."""
    required_files = [
        "clusters.csv",
        "facilities.csv",
        "ml_topk_facilities.csv",
        "greedy_ml_topk_baseline.csv",
    ]
    missing = [name for name in required_files if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required files in {data_dir}: {', '.join(missing)}. "
            "Run main.py first."
        )

    clusters = pd.read_csv(data_dir / "clusters.csv")
    facilities = pd.read_csv(data_dir / "facilities.csv")
    topk = pd.read_csv(data_dir / "ml_topk_facilities.csv")
    greedy = pd.read_csv(data_dir / "greedy_ml_topk_baseline.csv")

    return clusters, facilities, topk, greedy


def x_var(facility_id: int) -> str:
    """Return the binary open-facility variable name."""
    return f"x_{facility_id}"


def y_var(cluster_id: int, facility_id: int) -> str:
    """Return the binary assignment variable name."""
    return f"y_{cluster_id}_{facility_id}"


def add_linear(linear: dict[str, float], variable: str, coefficient: float) -> None:
    """Accumulate a linear objective coefficient."""
    linear[variable] = linear.get(variable, 0.0) + float(coefficient)


def add_quadratic(
    quadratic: dict[tuple[str, str], float],
    left: str,
    right: str,
    coefficient: float,
) -> None:
    """Accumulate a quadratic objective coefficient."""
    if left == right:
        raise ValueError("Use add_linear for binary square terms because z^2 = z.")
    key = tuple(sorted((left, right)))
    quadratic[key] = quadratic.get(key, 0.0) + float(coefficient)


def build_quadratic_program(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    qiskit_modules: dict[str, Any],
    include_load_balance: bool = INCLUDE_LOAD_BALANCE,
    mu_load_balance: float = MU_LOAD_BALANCE,
) -> tuple[Any, dict[str, Any]]:
    """Build the constrained reduced facility-location QuadraticProgram."""
    QuadraticProgram = qiskit_modules["QuadraticProgram"]
    problem = QuadraticProgram("small_qaoa_demo_ml_topk_facility_location")

    facility_ids = sorted(facilities["facility_id"].astype(int).tolist())
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())

    pair_rows = []
    for _, row in topk.iterrows():
        cluster_id = int(row["cluster_id"])
        facility_id = int(row["facility_id"])
        variable = y_var(cluster_id, facility_id)
        pair_rows.append(
            {
                "cluster_id": cluster_id,
                "facility_id": facility_id,
                "variable": variable,
                "service_cost": float(row["service_cost"]),
                "total_demand": float(row["total_demand"]),
            }
        )

    for facility_id in facility_ids:
        problem.binary_var(name=x_var(facility_id))

    for pair in pair_rows:
        problem.binary_var(name=pair["variable"])

    linear: dict[str, float] = {}
    quadratic: dict[tuple[str, str], float] = {}

    # A) Service cost.
    for pair in pair_rows:
        add_linear(linear, pair["variable"], pair["service_cost"])

    # B) Opening cost.
    opening_cost_by_facility = facilities.set_index("facility_id")["opening_cost"].to_dict()
    for facility_id in facility_ids:
        add_linear(linear, x_var(facility_id), opening_cost_by_facility[facility_id])

    # C) Open-facility penalty: lambda_open * y_r_j * (1 - x_j).
    for pair in pair_rows:
        x_name = x_var(pair["facility_id"])
        y_name = pair["variable"]
        add_linear(linear, y_name, LAMBDA_OPEN)
        add_quadratic(quadratic, x_name, y_name, -LAMBDA_OPEN)

    # E) Optional load balancing penalty:
    # mu * sum_j (L_j - target_load * x_j)^2.
    total_demand_all = float(clusters["total_demand"].sum())
    target_load = total_demand_all / len(facility_ids)
    if include_load_balance:
        for facility_id in facility_ids:
            x_name = x_var(facility_id)
            facility_pairs = [p for p in pair_rows if p["facility_id"] == facility_id]

            # target_load^2 * x_j^2, and x_j is binary.
            add_linear(linear, x_name, mu_load_balance * target_load**2)

            # L_j^2.
            for pair in facility_pairs:
                y_name = pair["variable"]
                demand = pair["total_demand"]
                add_linear(linear, y_name, mu_load_balance * demand**2)

            for left, right in itertools.combinations(facility_pairs, 2):
                add_quadratic(
                    quadratic,
                    left["variable"],
                    right["variable"],
                    mu_load_balance
                    * 2
                    * left["total_demand"]
                    * right["total_demand"],
                )

            # -2 * target_load * x_j * L_j.
            for pair in facility_pairs:
                add_quadratic(
                    quadratic,
                    x_name,
                    pair["variable"],
                    mu_load_balance * -2 * target_load * pair["total_demand"],
                )

    problem.minimize(linear=linear, quadratic=quadratic)

    # D) Assignment constraints: each cluster must be assigned exactly once.
    for cluster_id in cluster_ids:
        allowed = topk[topk["cluster_id"] == cluster_id]
        problem.linear_constraint(
            linear={
                y_var(cluster_id, int(row["facility_id"])): 1.0
                for _, row in allowed.iterrows()
            },
            sense="==",
            rhs=1.0,
            name=f"assign_cluster_{cluster_id}",
        )

    metadata = {
        "facility_ids": facility_ids,
        "cluster_ids": cluster_ids,
        "pair_rows": pair_rows,
        "target_load": target_load,
        "include_load_balance": include_load_balance,
        "mu_load_balance": mu_load_balance,
        "linear_terms": len(linear),
        "quadratic_terms": len(quadratic),
    }

    return problem, metadata


def print_problem_summary(problem: Any, metadata: dict[str, Any]) -> None:
    """Print variable and objective statistics."""
    number_x = len(metadata["facility_ids"])
    number_y = len(metadata["pair_rows"])
    print("Reduced QAOA problem summary")
    print(f"  x variables:             {number_x}")
    print(f"  y variables:             {number_y}")
    print(f"  total binary variables:  {problem.get_num_vars()}")
    print(f"  constraints:             {problem.get_num_linear_constraints()}")
    print("  objective:")
    print("    service cost terms")
    print("    opening cost terms")
    print(f"    open penalty lambda =  {LAMBDA_OPEN}")
    print(f"    assignment penalty =   {ASSIGNMENT_PENALTY}")
    print(f"    load balance enabled = {metadata['include_load_balance']}")
    print(f"    load balance mu =      {metadata['mu_load_balance']}")
    print(f"    target load =          {metadata['target_load']:.3f}")
    print(f"    linear terms =         {metadata['linear_terms']}")
    print(f"    quadratic terms =      {metadata['quadratic_terms']}")
    sys.stdout.flush()


def solve_exact_with_qiskit_or_enumeration(
    problem: Any,
    qubo: Any,
    qiskit_modules: dict[str, Any],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
) -> dict[str, Any]:
    """Solve a classical benchmark safely for this small constrained instance."""
    MinimumEigenOptimizer = qiskit_modules["MinimumEigenOptimizer"]
    NumPyMinimumEigensolver = qiskit_modules["NumPyMinimumEigensolver"]

    if qubo.get_num_vars() <= MAX_NUMPY_EXACT_QUBO_VARS:
        try:
            exact_optimizer = MinimumEigenOptimizer(NumPyMinimumEigensolver())
            exact_result = exact_optimizer.solve(qubo)
            print("\nClassical exact Qiskit result")
            print(exact_result.prettyprint())
            return {"source": "qiskit_numpy_minimum_eigensolver", "result": exact_result}
        except Exception as exc:
            print("\nExact Qiskit solve failed; falling back to feasible enumeration.")
            print(f"  reason: {exc}")
    else:
        print("\nSkipping NumPyMinimumEigensolver exact solve.")
        print(
            f"  QUBO has {qubo.get_num_vars()} variables, above safe limit "
            f"{MAX_NUMPY_EXACT_QUBO_VARS}."
        )
        print("  Using exact feasible enumeration over the ML Top-K assignment graph.")

    enumeration = enumerate_feasible_assignments(problem, clusters, facilities, topk)
    print("\nClassical exact enumeration result")
    print(f"  total cost:    {enumeration['total_cost']:.3f}")
    print(f"  service cost:  {enumeration['service_cost']:.3f}")
    print(f"  opening cost:  {enumeration['opening_cost']:.3f}")
    print(f"  load variance: {enumeration['load_variance']:.3f}")
    print(f"  feasible:      {enumeration['feasible']}")
    return {"source": "exact_feasible_enumeration", "result": enumeration}


def enumerate_feasible_assignments(
    problem: Any,
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
) -> dict[str, Any]:
    """Enumerate all Top-K assignments and evaluate the QuadraticProgram."""
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())
    choices_by_cluster = {
        cluster_id: topk[topk["cluster_id"] == cluster_id].to_dict("records")
        for cluster_id in cluster_ids
    }
    variable_names = [var.name for var in problem.variables]
    best: dict[str, Any] | None = None

    for assignment_choice in itertools.product(
        *[choices_by_cluster[cluster_id] for cluster_id in cluster_ids]
    ):
        values = {name: 0.0 for name in variable_names}
        opened = set()
        for row in assignment_choice:
            cluster_id = int(row["cluster_id"])
            facility_id = int(row["facility_id"])
            values[y_var(cluster_id, facility_id)] = 1.0
            values[x_var(facility_id)] = 1.0
            opened.add(facility_id)

        vector = np.array([values[name] for name in variable_names], dtype=float)
        objective_value = float(problem.objective.evaluate(vector))
        decoded = decode_solution_vector(
            values,
            clusters,
            facilities,
            topk,
            method="classical_exact",
            objective_value=objective_value,
        )

        if best is None or objective_value < best["objective_value"]:
            best = decoded

    if best is None:
        raise RuntimeError("No feasible assignment found during enumeration.")

    return best


def solve_with_qaoa(
    qubo: Any,
    qiskit_modules: dict[str, Any],
    reps: int,
    mixer: Any | None = None,
    initial_state: Any | None = None,
    initial_point: list[float] | None = None,
    label: str = "standard",
) -> Any:
    """Run standard QAOA on the QUBO for the requested depth."""
    StatevectorSampler = qiskit_modules["StatevectorSampler"]
    AerSampler = qiskit_modules["AerSampler"]
    AerSimulator = qiskit_modules["AerSimulator"]
    generate_preset_pass_manager = qiskit_modules["generate_preset_pass_manager"]
    COBYLA = qiskit_modules["COBYLA"]
    QAOA = qiskit_modules["QAOA"]
    MinimumEigenOptimizer = qiskit_modules["MinimumEigenOptimizer"]
    algorithm_globals = qiskit_modules["algorithm_globals"]

    algorithm_globals.random_seed = SEED

    if qubo.get_num_vars() <= MAX_STATEVECTOR_QAOA_VARS:
        sampler = StatevectorSampler(seed=SEED)
        sampler_name = "StatevectorSampler"
        pass_manager = None
    else:
        pass_manager = generate_preset_pass_manager(
            backend=AerSimulator(seed_simulator=SEED),
            optimization_level=1,
        )
        try:
            sampler = AerSampler(default_shots=QAOA_SHOTS, seed=SEED)
        except TypeError:
            sampler = AerSampler(
                backend_options={"seed_simulator": SEED},
                run_options={"shots": QAOA_SHOTS, "seed": SEED},
            )
        sampler_name = f"AerSampler shots={QAOA_SHOTS}"

    print("\nQAOA configuration")
    print(f"  mode:    {label}")
    print(f"  sampler: {sampler_name}")
    print(f"  reps:    {reps}")
    print(f"  maxiter: {QAOA_MAXITER}")
    sys.stdout.flush()

    optimizer = COBYLA(maxiter=QAOA_MAXITER)
    qaoa_mes = QAOA(
        sampler=sampler,
        optimizer=optimizer,
        reps=reps,
        initial_point=initial_point or [0.1] * (2 * reps),
        initial_state=initial_state,
        mixer=mixer,
        pass_manager=pass_manager,
    )
    qaoa_optimizer = MinimumEigenOptimizer(qaoa_mes)
    result = qaoa_optimizer.solve(qubo)

    print("\nQAOA result")
    print(result.prettyprint())
    sys.stdout.flush()
    return result


def result_to_variable_dict(result: Any, problem: Any) -> dict[str, float]:
    """Convert a Qiskit optimization result to a variable-value dictionary."""
    if hasattr(result, "variables_dict"):
        return {name: float(value) for name, value in result.variables_dict.items()}

    names = [variable.name for variable in problem.variables]
    return {name: float(value) for name, value in zip(names, result.x)}


def repair_solution_values(
    values: dict[str, float],
    clusters: pd.DataFrame,
    topk: pd.DataFrame,
) -> dict[str, float]:
    """Project a raw QAOA bitstring back to the reduced feasible assignment set.

    The repair is deterministic: keep one selected assignment per cluster when
    possible, otherwise use the highest-ML-score candidate, and then open
    exactly the facilities that receive at least one cluster.
    """
    repaired = {name: 0.0 for name in values}
    opened_facilities: set[int] = set()

    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        candidates = topk[topk["cluster_id"] == cluster_id].copy()
        selected = []

        for _, row in candidates.iterrows():
            facility_id = int(row["facility_id"])
            if values.get(y_var(cluster_id, facility_id), 0) >= 0.5:
                selected.append(row)

        if selected:
            selected_row = min(selected, key=lambda row: float(row["service_cost"]))
        else:
            selected_row = candidates.sort_values(
                ["ml_score", "service_cost"],
                ascending=[False, True],
            ).iloc[0]

        facility_id = int(selected_row["facility_id"])
        repaired[y_var(cluster_id, facility_id)] = 1.0
        opened_facilities.add(facility_id)

    for facility_id in opened_facilities:
        repaired[x_var(facility_id)] = 1.0

    return repaired


def build_feasible_mixer_and_initial_state(
    qubo: Any,
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    qiskit_modules: dict[str, Any],
    initial_strategy: str = "ml_score",
) -> tuple[Any, Any, dict[str, int]]:
    """Build an XY feasible-space mixer and a feasible initial state.

    The mixer applies:
    - RX rotations to x_j facility-open variables;
    - XY rotations within each cluster's allowed y_r_j assignment variables.

    Starting from one selected y variable per cluster, the XY blocks preserve the
    one-hot cluster assignment structure. The optional "uniform" strategy uses
    generic state initialization and can be slow on larger transpilation stacks;
    random one-hot strategies are preferred for lightweight multi-start tests.
    """
    QuantumCircuit = qiskit_modules["QuantumCircuit"]
    Parameter = qiskit_modules["Parameter"]

    variable_names = [variable.name for variable in qubo.variables]
    variable_to_qubit = {name: index for index, name in enumerate(variable_names)}
    beta = Parameter("beta")

    mixer = QuantumCircuit(len(variable_names), name="xy_assignment_rx_facility_mixer")
    initial_state = QuantumCircuit(len(variable_names), name="feasible_initial_state")

    # Facility-open variables remain freely mixable.
    for name, qubit in variable_to_qubit.items():
        if name.startswith("x_"):
            mixer.rx(2 * beta, qubit)
            if initial_strategy == "uniform":
                initial_state.h(qubit)

    opened_initial_facilities: set[int] = set()
    current_loads = {
        int(facility_id): 0.0 for facility_id in facilities["facility_id"].astype(int)
    }
    capacity_by_facility = facilities.set_index("facility_id")["capacity"].to_dict()

    for cluster_id in sorted(clusters["cluster_id"].astype(int).tolist()):
        candidates = topk[topk["cluster_id"] == cluster_id].copy()
        y_qubits = [
            variable_to_qubit[y_var(cluster_id, int(row["facility_id"]))]
            for _, row in candidates.iterrows()
        ]

        # Complete-graph XY mixer within this cluster's one-hot subspace.
        for left, right in itertools.combinations(y_qubits, 2):
            mixer.rxx(2 * beta, left, right)
            mixer.ryy(2 * beta, left, right)

        if initial_strategy == "uniform":
            state = np.zeros(2 ** len(y_qubits), dtype=complex)
            for basis_index in [1 << index for index in range(len(y_qubits))]:
                state[basis_index] = 1 / np.sqrt(len(y_qubits))
            initial_state.initialize(state, y_qubits)
            continue
        elif initial_strategy.startswith("random"):
            suffix = initial_strategy.removeprefix("random")
            offset = int(suffix) if suffix else 0
            rng = np.random.default_rng(SEED + offset + cluster_id)
            initial_choice = candidates.iloc[int(rng.integers(0, len(candidates)))]
        elif initial_strategy == "nearest":
            initial_choice = candidates.sort_values("distance").iloc[0]
        elif initial_strategy == "capacity_slack":
            initial_choice = candidates.sort_values(
                ["capacity_gap", "service_cost"],
                ascending=[False, True],
            ).iloc[0]
        elif initial_strategy == "load_aware":
            scored_candidates = []
            for _, row in candidates.iterrows():
                facility_id = int(row["facility_id"])
                projected_load = current_loads[facility_id] + float(row["total_demand"])
                utilization = projected_load / float(capacity_by_facility[facility_id])
                score = float(row["service_cost"]) + 1500.0 * utilization**2
                scored_candidates.append((score, row))
            initial_choice = min(scored_candidates, key=lambda item: item[0])[1]
        elif initial_strategy == "ml_score":
            initial_choice = candidates.sort_values(
                ["ml_score", "service_cost"],
                ascending=[False, True],
            ).iloc[0]
        else:
            raise ValueError(f"Unknown initial strategy: {initial_strategy}")

        initial_facility = int(initial_choice["facility_id"])
        initial_state.x(variable_to_qubit[y_var(cluster_id, initial_facility)])
        opened_initial_facilities.add(initial_facility)
        current_loads[initial_facility] += float(initial_choice["total_demand"])

    if initial_strategy != "uniform":
        for facility_id in opened_initial_facilities:
            initial_state.x(variable_to_qubit[x_var(facility_id)])

    return mixer, initial_state, variable_to_qubit


def make_initial_points(reps: int) -> list[tuple[str, list[float]]]:
    """Return a small deterministic multi-start set for QAOA angles."""
    return [
        ("warm_0p1", [0.1] * (2 * reps)),
        ("balanced_0p4_0p2", [0.4, 0.2] * reps),
    ]


def decode_qaoa_result_pair(
    qaoa_result: Any,
    qubo: Any,
    problem: Any,
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    method_prefix: str,
) -> list[dict[str, Any]]:
    """Decode raw and repaired variants of one QAOA optimization result."""
    qaoa_values = result_to_variable_dict(qaoa_result, qubo)
    raw_decoded = decode_solution_vector(
        qaoa_values,
        clusters,
        facilities,
        topk,
        method=f"{method_prefix}_raw",
        objective_value=float(qaoa_result.fval),
    )

    original_variable_names = [variable.name for variable in problem.variables]
    repaired_values = repair_solution_values(qaoa_values, clusters, topk)
    repaired_vector = np.array(
        [repaired_values.get(name, 0.0) for name in original_variable_names],
        dtype=float,
    )
    repaired_objective = float(problem.objective.evaluate(repaired_vector))
    repaired_decoded = decode_solution_vector(
        repaired_values,
        clusters,
        facilities,
        topk,
        method=f"{method_prefix}_repaired",
        objective_value=repaired_objective,
    )

    return [raw_decoded, repaired_decoded]


def decode_solution_vector(
    values: dict[str, float],
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    method: str,
    objective_value: float | None = None,
) -> dict[str, Any]:
    """Decode binary x/y values into facility-location metrics."""
    facility_ids = sorted(facilities["facility_id"].astype(int).tolist())
    cluster_ids = sorted(clusters["cluster_id"].astype(int).tolist())
    opened_facilities = [
        facility_id for facility_id in facility_ids if values.get(x_var(facility_id), 0) >= 0.5
    ]

    cluster_assignments = []
    assigned_once = True
    assigned_to_open = True

    for cluster_id in cluster_ids:
        candidates = topk[topk["cluster_id"] == cluster_id]
        selected = []
        for _, row in candidates.iterrows():
            facility_id = int(row["facility_id"])
            if values.get(y_var(cluster_id, facility_id), 0) >= 0.5:
                selected.append(row)

        if len(selected) != 1:
            assigned_once = False
            continue

        row = selected[0]
        facility_id = int(row["facility_id"])
        if facility_id not in opened_facilities:
            assigned_to_open = False

        cluster_assignments.append(
            {
                "method": method,
                "cluster_id": cluster_id,
                "facility_id": facility_id,
                "service_cost": float(row["service_cost"]),
                "total_demand": float(row["total_demand"]),
                "x_facility_open": int(facility_id in opened_facilities),
            }
        )

    assignments_df = pd.DataFrame(cluster_assignments)
    service_cost = float(assignments_df["service_cost"].sum()) if not assignments_df.empty else 0.0
    opening_cost = float(
        facilities[facilities["facility_id"].isin(opened_facilities)]["opening_cost"].sum()
    )
    total_cost = service_cost + opening_cost

    loads = facilities[["facility_id", "capacity"]].copy()
    if assignments_df.empty:
        loads["load"] = 0.0
    else:
        demand_by_facility = (
            assignments_df.groupby("facility_id", as_index=False)["total_demand"].sum()
        )
        loads = loads.merge(demand_by_facility, on="facility_id", how="left")
        loads = loads.rename(columns={"total_demand": "load"})
        loads["load"] = loads["load"].fillna(0.0)

    loads["method"] = method
    loads["is_open"] = loads["facility_id"].isin(opened_facilities)
    loads["unused_capacity"] = loads["capacity"] - loads["load"]
    loads["utilization"] = loads["load"] / loads["capacity"]
    loads["is_overloaded"] = loads["load"] > loads["capacity"]

    feasible = bool(assigned_once and assigned_to_open)

    return {
        "method": method,
        "objective_value": objective_value,
        "opened_facilities": opened_facilities,
        "assignments": assignments_df,
        "facility_loads": loads,
        "service_cost": service_cost,
        "opening_cost": opening_cost,
        "total_cost": total_cost,
        "load_variance": float(np.var(loads["load"], ddof=0)),
        "feasible": feasible,
        "assigned_once": bool(assigned_once),
        "assigned_to_open": bool(assigned_to_open),
    }


def save_qaoa_outputs(
    decoded_results: list[dict[str, Any]],
    greedy: pd.DataFrame,
    data_dir: Path,
) -> None:
    """Save QAOA result tables and comparison with greedy ML Top-K."""
    result_rows = []
    assignment_tables = []
    load_tables = []

    for decoded in decoded_results:
        result_rows.append(
            {
                "method": decoded["method"],
                "objective_value": decoded["objective_value"],
                "opened_facilities": " ".join(map(str, decoded["opened_facilities"])),
                "total_service_cost": decoded["service_cost"],
                "total_opening_cost": decoded["opening_cost"],
                "total_cost": decoded["total_cost"],
                "load_variance": decoded["load_variance"],
                "feasible": decoded["feasible"],
                "assigned_once": decoded["assigned_once"],
                "assigned_to_open": decoded["assigned_to_open"],
            }
        )
        assignment_tables.append(decoded["assignments"])
        load_tables.append(decoded["facility_loads"])

    result_df = pd.DataFrame(result_rows)
    result_df.to_csv(data_dir / "qaoa_result.csv", index=False)
    pd.concat(assignment_tables, ignore_index=True).to_csv(
        data_dir / "qaoa_assignments.csv",
        index=False,
    )
    pd.concat(load_tables, ignore_index=True).to_csv(
        data_dir / "qaoa_facility_loads.csv",
        index=False,
    )

    greedy_row = greedy.iloc[0]
    comparison_rows = [
        {
            "method": decoded["method"],
            "total_cost": decoded["total_cost"],
            "service_cost": decoded["service_cost"],
            "opening_cost": decoded["opening_cost"],
            "load_variance": decoded["load_variance"],
            "feasible": decoded["feasible"],
        }
        for decoded in decoded_results
    ]
    comparison_rows.append(
        {
            "method": "greedy_ml_topk",
            "total_cost": greedy_row["total_cost"],
            "service_cost": greedy_row["total_service_cost"],
            "opening_cost": greedy_row["total_opening_cost"],
            "load_variance": greedy_row["load_variance"],
            "feasible": True,
        }
    )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(data_dir / "qaoa_vs_greedy_comparison.csv", index=False)

    qaoa_rows = result_df[result_df["method"].str.startswith("qaoa_")].copy()
    raw_rows = qaoa_rows[qaoa_rows["method"].str.endswith("_raw")].copy()
    repaired_rows = qaoa_rows[qaoa_rows["method"].str.endswith("_repaired")].copy()

    feasibility_rows = []
    for family, prefix in [
        ("standard", "qaoa_standard"),
        ("feasible_xy", "qaoa_feasible_xy"),
    ]:
        family_raw = raw_rows[raw_rows["method"].str.startswith(prefix)]
        family_repaired = repaired_rows[repaired_rows["method"].str.startswith(prefix)]
        feasible_raw = family_raw[family_raw["feasible"]]
        feasible_repaired = family_repaired[family_repaired["feasible"]]

        feasibility_rows.append(
            {
                "qaoa_family": family,
                "raw_runs": len(family_raw),
                "raw_feasible_runs": len(feasible_raw),
                "raw_feasibility_ratio": (
                    len(feasible_raw) / len(family_raw) if len(family_raw) else 0.0
                ),
                "best_raw_feasible_method": (
                    feasible_raw.sort_values("total_cost").iloc[0]["method"]
                    if len(feasible_raw)
                    else ""
                ),
                "best_raw_feasible_total_cost": (
                    feasible_raw["total_cost"].min() if len(feasible_raw) else np.nan
                ),
                "best_repaired_feasible_total_cost": (
                    feasible_repaired["total_cost"].min()
                    if len(feasible_repaired)
                    else np.nan
                ),
            }
        )

    summary_df = pd.DataFrame(feasibility_rows)
    summary_df.to_csv(
        data_dir / "qaoa_feasibility_summary.csv",
        index=False,
    )

    feasible_qaoa = qaoa_rows[qaoa_rows["feasible"]].copy()
    feasible_qaoa.sort_values("total_cost").to_csv(
        data_dir / "qaoa_best_feasible_rankings.csv",
        index=False,
    )


def main() -> None:
    """Run the Qiskit QAOA experiment for small_qaoa_demo only."""
    args = parse_args()
    data_dir = Path("outputs") / args.dataset
    print(f"Using dataset: {args.dataset}")
    print(f"Data directory: {data_dir}")

    qiskit_modules = import_qiskit_dependencies()
    clusters, facilities, topk, greedy = load_inputs(data_dir)

    # Keep one standard penalty-based QAOA run as the baseline/debug reference.
    baseline_problem, baseline_metadata = build_quadratic_program(
        clusters,
        facilities,
        topk,
        qiskit_modules,
        include_load_balance=INCLUDE_LOAD_BALANCE,
        mu_load_balance=MU_LOAD_BALANCE,
    )
    print_problem_summary(baseline_problem, baseline_metadata)

    converter = qiskit_modules["QuadraticProgramToQubo"](penalty=ASSIGNMENT_PENALTY)
    baseline_qubo = converter.convert(baseline_problem)
    print("\nQUBO conversion")
    print(f"  QUBO binary variables: {baseline_qubo.get_num_vars()}")
    print(f"  QUBO constraints:      {baseline_qubo.get_num_linear_constraints()}")

    classical_result = solve_exact_with_qiskit_or_enumeration(
        baseline_problem,
        baseline_qubo,
        qiskit_modules,
        clusters,
        facilities,
        topk,
    )

    decoded_results: list[dict[str, Any]] = []
    if isinstance(classical_result["result"], dict):
        decoded_results.append(classical_result["result"])

    try:
        standard_result = solve_with_qaoa(
            baseline_qubo,
            qiskit_modules,
            reps=1,
            label="standard_baseline",
            initial_point=[0.1, 0.1],
        )
        decoded_results.extend(
            decode_qaoa_result_pair(
                standard_result,
                baseline_qubo,
                baseline_problem,
                clusters,
                facilities,
                topk,
                method_prefix="qaoa_standard_p1",
            )
        )
    except Exception as exc:
        print("\nStandard QAOA baseline failed.")
        print(f"  reason: {exc}")

    initial_strategies = [
        strategy.strip() for strategy in args.strategies.split(",") if strategy.strip()
    ]
    mu_values = [float(value.strip()) for value in args.mu_values.split(",") if value.strip()]

    for mu_value in mu_values:
        print(f"\n=== Feasible-XY sweep for mu={mu_value} ===")
        problem, metadata = build_quadratic_program(
            clusters,
            facilities,
            topk,
            qiskit_modules,
            include_load_balance=INCLUDE_LOAD_BALANCE,
            mu_load_balance=mu_value,
        )
        qubo = converter.convert(problem)

        for strategy in initial_strategies:
            feasible_mixer, feasible_initial_state, _ = (
                build_feasible_mixer_and_initial_state(
                    qubo,
                    clusters,
                    facilities,
                    topk,
                    qiskit_modules,
                    initial_strategy=strategy,
                )
            )

            for reps in [1]:
                for point_name, initial_point in make_initial_points(reps):
                    label = (
                        f"feasible_xy_mu{str(mu_value).replace('.', 'p')}_"
                        f"{strategy}_{point_name}"
                    )
                    try:
                        qaoa_result = solve_with_qaoa(
                            qubo,
                            qiskit_modules,
                            reps=reps,
                            mixer=feasible_mixer,
                            initial_state=feasible_initial_state,
                            initial_point=initial_point,
                            label=label,
                        )
                    except Exception as exc:
                        print(f"\nQAOA {label} p={reps} failed.")
                        print(f"  reason: {exc}")
                        continue

                    pair = decode_qaoa_result_pair(
                        qaoa_result,
                        qubo,
                        problem,
                        clusters,
                        facilities,
                        topk,
                        method_prefix=f"qaoa_{label}_p{reps}",
                    )
                    decoded_results.extend(pair)

                    raw_decoded, repaired_decoded = pair
                    print(f"\nDecoded QAOA {label} p={reps}")
                    print(
                        "  raw total / feasible:      "
                        f"{raw_decoded['total_cost']:.3f} / {raw_decoded['feasible']}"
                    )
                    print(
                        "  repaired total / feasible: "
                        f"{repaired_decoded['total_cost']:.3f} / "
                        f"{repaired_decoded['feasible']}"
                    )

    if not decoded_results:
        print("\nNo QAOA or classical decoded results were available to save.")
        sys.exit(1)

    save_qaoa_outputs(decoded_results, greedy, data_dir)
    print("\nSaved QAOA outputs")
    print(f"  {data_dir / 'qaoa_result.csv'}")
    print(f"  {data_dir / 'qaoa_assignments.csv'}")
    print(f"  {data_dir / 'qaoa_facility_loads.csv'}")
    print(f"  {data_dir / 'qaoa_vs_greedy_comparison.csv'}")


if __name__ == "__main__":
    main()
