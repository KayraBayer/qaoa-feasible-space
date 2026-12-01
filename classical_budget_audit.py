"""Audit QAOA results against increasing classical sampling budgets.

This script reuses saved feasible-subspace QAOA summaries, regenerates the same
synthetic instances, and recomputes strong classical baselines with larger
random-sampling budgets. It avoids rerunning QAOA while testing whether the
observed QAOA advantage survives stronger classical baselines.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from feasible_subspace_benchmark import (
    classical_local_search_cost,
    generate_shared_opening_trap_instance,
)
from hard_instance_benchmark import (
    generate_deceptive_instance,
    random_feasible_sampling_baseline,
    values_from_strategy,
)
from assignment_only_qaoa import decode_assignment, make_assignment_variables


SEED = 321


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Audit classical sampling budgets.")
    parser.add_argument("--source-run", default="feasible_subspace_shared_trap_c10_uniform_n5")
    parser.add_argument("--output-name", default="classical_budget_audit")
    parser.add_argument("--instances", type=int, default=5)
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--facilities", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--instance-family", choices=["deceptive", "shared_opening_trap"], default="shared_opening_trap")
    parser.add_argument("--strategies", default="nearest,cheap,load_aware")
    parser.add_argument("--sample-budgets", default="128,512,1024,4096,8192")
    return parser.parse_args()


def generate_instance(args: argparse.Namespace, instance_id: int, output_dir: Path):
    """Regenerate the requested benchmark instance."""
    if args.instance_family == "shared_opening_trap":
        return generate_shared_opening_trap_instance(
            instance_id,
            args.clusters,
            args.top_k,
            output_dir,
        )
    return generate_deceptive_instance(
        instance_id,
        args.clusters,
        args.facilities,
        args.top_k,
    )


def greedy_cost(
    strategy: str,
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
) -> float:
    """Evaluate one greedy strategy's true total cost."""
    values = values_from_strategy(
        clusters,
        facilities,
        topk,
        make_assignment_variables(topk)[0],
        strategy,
    )
    return float(
        decode_assignment(
            values,
            clusters,
            facilities,
            topk,
            method=strategy,
            objective_value=None,
        )[0]["total_cost"]
    )


def main() -> None:
    """Run the audit."""
    args = parse_args()
    output_dir = Path("outputs") / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path("outputs") / args.source_run / "feasible_subspace_summary.csv"
    qaoa_summary = pd.read_csv(source_path)

    strategies = [item.strip() for item in args.strategies.split(",") if item.strip()]
    sample_budgets = [
        int(item.strip()) for item in args.sample_budgets.split(",") if item.strip()
    ]

    rows = []
    for instance_id in range(args.instances):
        clusters, facilities, topk = generate_instance(args, instance_id, output_dir)
        qaoa_row = qaoa_summary[qaoa_summary["instance_id"] == instance_id].iloc[0]
        exact_cost = float(qaoa_row["exact_cost"])
        qaoa_cost = float(qaoa_row["qaoa_sample_cost"])

        greedy_best = min(
            greedy_cost(strategy, clusters, facilities, topk) for strategy in strategies
        )
        local_best = min(
            classical_local_search_cost(strategy, clusters, facilities, topk)
            for strategy in strategies
        )

        for budget in sample_budgets:
            random_best = float(
                random_feasible_sampling_baseline(
                    clusters,
                    facilities,
                    topk,
                    budget,
                    SEED + 50_000 + 997 * instance_id + budget,
                )["total_cost"]
            )
            strong_best = min(greedy_best, local_best, random_best)
            rows.append(
                {
                    "source_run": args.source_run,
                    "instance_id": instance_id,
                    "sample_budget": budget,
                    "exact_cost": exact_cost,
                    "qaoa_sample_cost": qaoa_cost,
                    "greedy_best_cost": greedy_best,
                    "local_search_best_cost": local_best,
                    "random_sampling_best_cost": random_best,
                    "strong_classical_best_cost": strong_best,
                    "qaoa_gap_to_exact": qaoa_cost - exact_cost,
                    "strong_classical_gap_to_exact": strong_best - exact_cost,
                    "qaoa_beats_strong_classical": qaoa_cost < strong_best - 1e-9,
                    "qaoa_matches_strong_classical": abs(qaoa_cost - strong_best) <= 1e-9,
                    "qaoa_matches_exact": abs(qaoa_cost - exact_cost) <= 1e-9,
                }
            )

    detail = pd.DataFrame(rows)
    detail.to_csv(output_dir / "classical_budget_audit_detail.csv", index=False)
    aggregate = (
        detail.groupby("sample_budget", as_index=False)
        .agg(
            instances=("instance_id", "count"),
            qaoa_beat_strong_classical_rate=("qaoa_beats_strong_classical", "mean"),
            qaoa_match_strong_classical_rate=("qaoa_matches_strong_classical", "mean"),
            qaoa_match_exact_rate=("qaoa_matches_exact", "mean"),
            mean_qaoa_gap_to_exact=("qaoa_gap_to_exact", "mean"),
            mean_strong_classical_gap_to_exact=("strong_classical_gap_to_exact", "mean"),
        )
    )
    aggregate.to_csv(output_dir / "classical_budget_audit_aggregate.csv", index=False)
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
