"""Synthetic supply-chain data generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils import AREA_SIZE, DatasetConfig


def generate_synthetic_data(config: DatasetConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate reproducible customer and facility tables for one dataset."""
    if config.name == "qaoa_hard_demo":
        return generate_qaoa_hard_demo_data(config)

    rng = np.random.default_rng(config.seed)

    customers = pd.DataFrame(
        {
            "customer_id": np.arange(config.num_customers),
            "x": rng.uniform(0, AREA_SIZE, config.num_customers),
            "y": rng.uniform(0, AREA_SIZE, config.num_customers),
            "demand": rng.integers(5, 31, config.num_customers),
            "delivery_frequency": rng.integers(1, 8, config.num_customers),
            "service_priority": rng.integers(1, 4, config.num_customers),
        }
    )

    facilities = pd.DataFrame(
        {
            "facility_id": np.arange(config.num_facilities),
            "x": rng.uniform(0, AREA_SIZE, config.num_facilities),
            "y": rng.uniform(0, AREA_SIZE, config.num_facilities),
            "opening_cost": rng.integers(100, 501, config.num_facilities),
            "capacity": rng.integers(150, 701, config.num_facilities),
        }
    )

    return customers, facilities


def generate_qaoa_hard_demo_data(
    config: DatasetConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a small structured instance with real cost/load trade-offs.

    There are six customer demand regions and six nearby-but-expensive local
    facilities. Two central facilities are cheaper and more capacitated but not
    always nearest. This makes nearest assignment less trivially optimal while
    keeping the instance small enough for QAOA simulation.
    """
    rng = np.random.default_rng(config.seed)

    cluster_centers = np.array(
        [
            [18, 18],
            [82, 18],
            [18, 82],
            [82, 82],
            [50, 22],
            [50, 78],
        ],
        dtype=float,
    )
    cluster_demands = [80, 92, 86, 90, 78, 84]
    customers_per_cluster = [5, 5, 5, 5, 5, 5]

    customer_rows = []
    customer_id = 0
    for cluster_id, (center, total_demand, count) in enumerate(
        zip(cluster_centers, cluster_demands, customers_per_cluster)
    ):
        base_demand = total_demand // count
        demands = [base_demand] * count
        demands[-1] += total_demand - sum(demands)

        for demand in demands:
            point = center + rng.normal(0, 2.0, size=2)
            point = np.clip(point, 0, 100)
            customer_rows.append(
                {
                    "customer_id": customer_id,
                    "x": point[0],
                    "y": point[1],
                    "demand": demand,
                    "delivery_frequency": int(rng.integers(3, 8)),
                    "service_priority": int(rng.integers(1, 4)),
                }
            )
            customer_id += 1

    customers = pd.DataFrame(customer_rows)

    facilities = pd.DataFrame(
        [
            # Local facilities: near demand but expensive and smaller.
            {
                "facility_id": 0,
                "x": 14,
                "y": 14,
                "opening_cost": 720,
                "capacity": 115,
            },
            {
                "facility_id": 1,
                "x": 86,
                "y": 14,
                "opening_cost": 720,
                "capacity": 115,
            },
            {
                "facility_id": 2,
                "x": 14,
                "y": 86,
                "opening_cost": 720,
                "capacity": 115,
            },
            {
                "facility_id": 3,
                "x": 86,
                "y": 86,
                "opening_cost": 720,
                "capacity": 115,
            },
            # Central facilities: farther but cheap and high-capacity.
            {
                "facility_id": 4,
                "x": 50,
                "y": 40,
                "opening_cost": 120,
                "capacity": 320,
            },
            {
                "facility_id": 5,
                "x": 50,
                "y": 60,
                "opening_cost": 120,
                "capacity": 320,
            },
        ]
    )

    return customers, facilities


def save_raw_data(
    customers: pd.DataFrame,
    facilities: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save generated customers and facilities."""
    customers.to_csv(output_dir / "customers.csv", index=False)
    facilities.to_csv(output_dir / "facilities.csv", index=False)
