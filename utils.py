"""Shared configuration and small helpers for the preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


SEED = 42
AREA_SIZE = 100
OUTPUT_ROOT = Path("outputs")


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for one synthetic supply-chain dataset."""

    name: str
    purpose: str
    num_customers: int
    num_facilities: int
    num_clusters: int
    top_k: int
    seed: int


DATASETS = [
    DatasetConfig(
        name="small_qaoa_demo",
        purpose="Small enough for later QAOA testing.",
        num_customers=30,
        num_facilities=6,
        num_clusters=6,
        top_k=3,
        seed=SEED,
    ),
    DatasetConfig(
        name="medium_scalability_demo",
        purpose="Demonstrate scalability and qubit reduction.",
        num_customers=300,
        num_facilities=30,
        num_clusters=30,
        top_k=5,
        seed=SEED + 1,
    ),
    DatasetConfig(
        name="qaoa_hard_demo",
        purpose="Small structured instance where nearest greedy is not trivially optimal.",
        num_customers=30,
        num_facilities=6,
        num_clusters=6,
        top_k=3,
        seed=SEED + 2,
    ),
]


def prepare_output_dir(dataset_name: str) -> Path:
    """Create and return the output directory for a dataset."""
    output_dir = OUTPUT_ROOT / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def compute_variable_counts(
    num_customers: int,
    num_facilities: int,
    num_clusters: int,
    top_k: int,
) -> dict[str, float | int]:
    """Compute variable/qubit counts for direct and reduced formulations."""
    n_base = num_facilities + num_customers * num_facilities
    n_clustered = num_facilities + num_clusters * num_facilities
    n_reduced = num_facilities + num_clusters * top_k
    reduction_percentage = 100 * (1 - n_reduced / n_base)

    return {
        "N_base": n_base,
        "N_clustered": n_clustered,
        "N_reduced_ml_topk": n_reduced,
        "reduction_percentage": reduction_percentage,
    }
