"""Run the classical ML-assisted preprocessing proof-of-concept.

The pipeline intentionally stops before QAOA. It prepares reduced feasible
spaces that can later be encoded into a QAOA Hamiltonian.
"""

from __future__ import annotations

import pandas as pd

from baselines import run_greedy_baseline, run_load_aware_greedy_baseline
from clustering import cluster_customers
from data_generation import generate_synthetic_data, save_raw_data
from feature_engineering import add_pseudo_labels, create_cluster_facility_pairs
from ml_scoring import train_candidate_scoring_model
from plotting import (
    plot_clustered_customers,
    plot_customers_and_facilities,
    plot_facility_load_comparison,
    plot_topk_connections,
)
from topk_filtering import compare_topk_sets, create_ml_topk, create_nearest_topk
from utils import DATASETS, OUTPUT_ROOT, DatasetConfig, compute_variable_counts, prepare_output_dir


def save_qubit_reduction(
    config: DatasetConfig,
    counts: dict[str, float | int],
    output_dir,
) -> pd.DataFrame:
    """Save variable-count reduction metrics for a dataset."""
    qubit_reduction = pd.DataFrame(
        [
            {
                "dataset": config.name,
                "m": config.num_customers,
                "n": config.num_facilities,
                "c": config.num_clusters,
                "K": config.top_k,
                **counts,
            }
        ]
    )
    qubit_reduction.to_csv(output_dir / "qubit_reduction.csv", index=False)
    return qubit_reduction


def print_dataset_counts(config: DatasetConfig, counts: dict[str, float | int]) -> None:
    """Print the key qubit/variable-count reduction values."""
    print(f"\nDataset: {config.name}")
    print(f"  m = {config.num_customers}")
    print(f"  n = {config.num_facilities}")
    print(f"  c = {config.num_clusters}")
    print(f"  K = {config.top_k}")
    print(f"  N_base = {counts['N_base']}")
    print(f"  N_clustered = {counts['N_clustered']}")
    print(f"  N_reduced_ml_topk = {counts['N_reduced_ml_topk']}")
    print(f"  reduction_percentage = {counts['reduction_percentage']:.2f}%")


def run_dataset(config: DatasetConfig) -> dict[str, float | int | str]:
    """Run the complete classical preprocessing pipeline for one dataset."""
    output_dir = prepare_output_dir(config.name)

    customers, facilities = generate_synthetic_data(config)
    save_raw_data(customers, facilities, output_dir)

    clustered_customers, clusters = cluster_customers(
        customers,
        config.num_clusters,
        config.seed,
        output_dir,
    )

    pairs = create_cluster_facility_pairs(clusters, facilities, output_dir)
    labeled_pairs = add_pseudo_labels(pairs, output_dir)
    _, scored_pairs, ml_metrics, _ = train_candidate_scoring_model(
        labeled_pairs,
        config.seed,
        output_dir,
    )

    ml_topk = create_ml_topk(scored_pairs, config.top_k, output_dir)
    nearest_topk = create_nearest_topk(scored_pairs, config.top_k, output_dir)
    compare_topk_sets(ml_topk, nearest_topk, config.top_k, output_dir)

    counts = compute_variable_counts(
        config.num_customers,
        config.num_facilities,
        config.num_clusters,
        config.top_k,
    )
    save_qubit_reduction(config, counts, output_dir)
    print_dataset_counts(config, counts)

    ml_summary, ml_loads = run_greedy_baseline(
        ml_topk,
        facilities,
        output_dir,
        method_name="ml_topk",
        score_column="ml_score",
        prefer_high_score=True,
    )
    nearest_summary, nearest_loads = run_greedy_baseline(
        nearest_topk,
        facilities,
        output_dir,
        method_name="nearest_topk",
        score_column="distance",
        prefer_high_score=False,
    )
    load_aware_summary, load_aware_loads = run_load_aware_greedy_baseline(
        ml_topk,
        facilities,
        output_dir,
    )
    greedy_comparison = pd.concat(
        [ml_summary, nearest_summary, load_aware_summary],
        ignore_index=True,
    )
    greedy_comparison.to_csv(output_dir / "greedy_baseline_comparison.csv", index=False)

    plot_customers_and_facilities(customers, facilities, output_dir)
    plot_clustered_customers(clustered_customers, clusters, output_dir)
    plot_topk_connections(
        clusters,
        facilities,
        ml_topk,
        output_dir,
        filename="ml_topk_connections.png",
        title="ML-Selected Top-K Cluster-to-Facility Connections",
    )
    plot_topk_connections(
        clusters,
        facilities,
        nearest_topk,
        output_dir,
        filename="nearest_topk_connections.png",
        title="Nearest Top-K Cluster-to-Facility Connections",
    )
    plot_facility_load_comparison(ml_loads, nearest_loads, load_aware_loads, output_dir)

    return {
        "dataset": config.name,
        "num_customers": config.num_customers,
        "num_facilities": config.num_facilities,
        "num_clusters": config.num_clusters,
        "K": config.top_k,
        "N_base": counts["N_base"],
        "N_clustered": counts["N_clustered"],
        "N_reduced": counts["N_reduced_ml_topk"],
        "percentage_reduction": counts["reduction_percentage"],
        "ml_topk_greedy_total_cost": ml_summary.loc[0, "total_cost"],
        "nearest_topk_greedy_total_cost": nearest_summary.loc[0, "total_cost"],
        "load_aware_ml_topk_greedy_total_cost": load_aware_summary.loc[0, "total_cost"],
        "ml_topk_load_variance": ml_summary.loc[0, "load_variance"],
        "nearest_topk_load_variance": nearest_summary.loc[0, "load_variance"],
        "load_aware_ml_topk_load_variance": load_aware_summary.loc[0, "load_variance"],
        "ml_topk_overloaded_facilities": ml_summary.loc[0, "overloaded_facilities"],
        "nearest_topk_overloaded_facilities": nearest_summary.loc[
            0,
            "overloaded_facilities",
        ],
        "load_aware_ml_topk_overloaded_facilities": load_aware_summary.loc[
            0,
            "overloaded_facilities",
        ],
        "ml_model_f1_score": ml_metrics.loc[0, "f1_score"],
    }


def print_final_summary(summaries: list[dict[str, float | int | str]]) -> None:
    """Print final compact summaries for all datasets."""
    print("\nFinal summary for all datasets")
    for summary in summaries:
        print(f"\n{summary['dataset']}")
        print(f"  Number of customers:              {summary['num_customers']}")
        print(f"  Number of facilities:             {summary['num_facilities']}")
        print(f"  Number of clusters:               {summary['num_clusters']}")
        print(f"  K value:                          {summary['K']}")
        print(f"  N_base:                           {summary['N_base']}")
        print(f"  N_clustered:                      {summary['N_clustered']}")
        print(f"  N_reduced:                        {summary['N_reduced']}")
        print(f"  Percentage reduction:             {summary['percentage_reduction']:.2f}%")
        print(
            "  ML Top-K greedy total cost:       "
            f"{summary['ml_topk_greedy_total_cost']:.2f}"
        )
        print(
            "  Nearest Top-K greedy total cost:  "
            f"{summary['nearest_topk_greedy_total_cost']:.2f}"
        )
        print(
            "  Load-aware ML Top-K total cost:   "
            f"{summary['load_aware_ml_topk_greedy_total_cost']:.2f}"
        )
        print(
            "  ML Top-K load variance:           "
            f"{summary['ml_topk_load_variance']:.2f}"
        )
        print(
            "  Nearest Top-K load variance:      "
            f"{summary['nearest_topk_load_variance']:.2f}"
        )
        print(
            "  Load-aware ML Top-K variance:     "
            f"{summary['load_aware_ml_topk_load_variance']:.2f}"
        )
        print(
            "  ML / nearest / load-aware overloads: "
            f"{summary['ml_topk_overloaded_facilities']} / "
            f"{summary['nearest_topk_overloaded_facilities']} / "
            f"{summary['load_aware_ml_topk_overloaded_facilities']}"
        )
        print(f"  ML model F1 score:                {summary['ml_model_f1_score']:.3f}")


def main() -> None:
    """Run both configured datasets and save an aggregate summary."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries = [run_dataset(config) for config in DATASETS]
    pd.DataFrame(summaries).to_csv(OUTPUT_ROOT / "dataset_summaries.csv", index=False)
    print_final_summary(summaries)


if __name__ == "__main__":
    main()
