"""Matplotlib visualizations for generated datasets and reduced candidates."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from utils import AREA_SIZE


def plot_customers_and_facilities(
    customers: pd.DataFrame,
    facilities: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Show generated customers and candidate facilities."""
    plt.figure(figsize=(8, 6))
    plt.scatter(
        customers["x"],
        customers["y"],
        s=customers["demand"] * 2.5,
        c="#2f80ed",
        alpha=0.6,
        label="Customers",
    )
    plt.scatter(
        facilities["x"],
        facilities["y"],
        marker="^",
        s=120,
        c="#d64545",
        edgecolor="black",
        linewidth=0.7,
        label="Candidate facilities",
    )
    plt.title("Customers and Candidate Facilities")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim(0, AREA_SIZE)
    plt.ylim(0, AREA_SIZE)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "customers_and_facilities.png", dpi=180)
    plt.close()


def plot_clustered_customers(
    clustered_customers: pd.DataFrame,
    clusters: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Show customers colored by cluster and demand-weighted cluster centers."""
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        clustered_customers["x"],
        clustered_customers["y"],
        c=clustered_customers["cluster_id"],
        cmap="tab20",
        s=clustered_customers["demand"] * 2.5,
        alpha=0.7,
    )
    plt.scatter(
        clusters["center_x"],
        clusters["center_y"],
        marker="X",
        s=170,
        c="black",
        edgecolor="white",
        linewidth=0.8,
        label="Cluster centers",
    )
    plt.title("Demand-Weighted Customer Clusters")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim(0, AREA_SIZE)
    plt.ylim(0, AREA_SIZE)
    plt.grid(alpha=0.25)
    plt.colorbar(scatter, label="Cluster ID")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "clustered_customers.png", dpi=180)
    plt.close()


def plot_topk_connections(
    clusters: pd.DataFrame,
    facilities: pd.DataFrame,
    topk: pd.DataFrame,
    output_dir: Path,
    filename: str,
    title: str,
) -> None:
    """Show links from cluster centers to selected Top-K facilities."""
    facility_lookup = facilities.set_index("facility_id")
    cluster_lookup = clusters.set_index("cluster_id")

    plt.figure(figsize=(8, 6))
    for _, edge in topk.iterrows():
        cluster = cluster_lookup.loc[edge["cluster_id"]]
        facility = facility_lookup.loc[edge["facility_id"]]
        plt.plot(
            [cluster["center_x"], facility["x"]],
            [cluster["center_y"], facility["y"]],
            color="#6b7280",
            alpha=0.42,
            linewidth=1.0,
        )

    plt.scatter(
        clusters["center_x"],
        clusters["center_y"],
        marker="X",
        s=170,
        c="#1f2937",
        edgecolor="white",
        linewidth=0.8,
        label="Cluster centers",
    )
    plt.scatter(
        facilities["x"],
        facilities["y"],
        marker="^",
        s=120,
        c="#d64545",
        edgecolor="black",
        linewidth=0.7,
        label="Candidate facilities",
    )
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim(0, AREA_SIZE)
    plt.ylim(0, AREA_SIZE)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=180)
    plt.close()


def plot_facility_load_comparison(
    ml_loads: pd.DataFrame,
    nearest_loads: pd.DataFrame,
    load_aware_loads: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Compare facility loads under the greedy baseline variants."""
    comparison = ml_loads[["facility_id", "load"]].merge(
        nearest_loads[["facility_id", "load"]],
        on="facility_id",
        suffixes=("_ml_topk", "_nearest_topk"),
    )
    comparison = comparison.merge(
        load_aware_loads[["facility_id", "load"]],
        on="facility_id",
        how="left",
    ).rename(columns={"load": "load_load_aware_ml_topk"})

    x_positions = range(len(comparison))
    width = 0.26

    plt.figure(figsize=(10, 5.5))
    plt.bar(
        [x - width for x in x_positions],
        comparison["load_ml_topk"],
        width=width,
        label="ML Top-K",
        color="#2f80ed",
        alpha=0.82,
    )
    plt.bar(
        list(x_positions),
        comparison["load_nearest_topk"],
        width=width,
        label="Nearest Top-K",
        color="#d64545",
        alpha=0.78,
    )
    plt.bar(
        [x + width for x in x_positions],
        comparison["load_load_aware_ml_topk"],
        width=width,
        label="Load-aware ML Top-K",
        color="#2f9e44",
        alpha=0.82,
    )
    plt.xticks(list(x_positions), comparison["facility_id"])
    plt.title("Facility Load Comparison")
    plt.xlabel("Facility ID")
    plt.ylabel("Assigned demand")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "facility_loads_comparison.png", dpi=180)
    plt.close()
