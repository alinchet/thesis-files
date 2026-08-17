"""
Generate training configs by varying dataset_weights.

Each generated config is a copy of the template config with the dataloader
section replaced. Datasets with weight=0 are omitted entirely.

Usage:
    python generate_configs.py \
        --template_config reproduce_cfgs/configs/run-v0.4.0-ablation/m0/proxy_tunning.py \
        --output_dir ./generated \
        --algorithm dirichlet \
        --num_samples 30 \
        --seed 42
    # staged_feasible

Adding custom algorithms:
    Define a function with signature:
        def my_algo(n: int, rng: random.Random) -> list[float]
    and add it to the ALGORITHMS dict at the bottom of this file. Returned
    values are normalized to percentages that sum to 100. Optional
    per-dataset min/max percentage bounds are used only to reject samples.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Dataset:
    path: str
    dataset_key: str
    dataset: str = "simple_custom"
    inner_name: str = "default"
    split: str = "train"
    min_pct: float | None = None
    max_pct: float | None = None
    comment: str | None = None


@dataclass(frozen=True)
class StagedPriorGroup:
    name: str
    dataset_indices: tuple[int, ...]
    target_pct: float
    lock_macro_pct: bool = False
    frozen_inner_pct: tuple[float, ...] | None = None


# ---------------------------------------------------------------------------
# Dataset pool — edit this list to define all available datasets (N total).
# ---------------------------------------------------------------------------
"""
Given 10-12T token budget, with max of 50-60% budget for english data,
the overall token budget for non-english data is 5-6T. (first pahse is 8-10T tokens)

Note: min_pct / max_pct are interpreted as percentages on a 0-100 scale.
"""
DATASETS = [
    #English
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/Nemotron-CC-v2/Diverse-QA/",
        dataset_key="text",
        comment="REPEAT",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/PleIAs/SYNTH_split/en/",
        dataset_key="text",
        comment="REPEAT",
    ),
    # =============================== 7 FRENCH SOURCES ===============================
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/eurollm-ensemble/en-fr/",
        dataset_key="text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/finetranslations/fra_Latn/",
        dataset_key="translated_text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/finepdfs-edu/fra_Latn/",
        dataset_key="text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/FineWeb2-HQ/fra_Latn/",
        dataset_key="text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/Nemotron-CC-v2/Translated-Diverse-QA-split/fr/",
        dataset_key="text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/raw_data/finewiki/data/frwiki/",
        dataset_key="text",
    ),
    Dataset(
        # Note: Verify if the language subfolder is exactly "language=French" on your server
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/PleIAs/common_corpus_split/open_type=Open%20Science/language=French",
        dataset_key="text",
    ),

    # =============================== 7 GERMAN SOURCES ===============================
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/eurollm-ensemble/de-en/",
        dataset_key="text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/finetranslations/deu_Latn/",
        dataset_key="translated_text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/finepdfs-edu/deu_Latn/",
        dataset_key="text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/FineWeb2-HQ/deu_Latn/",
        dataset_key="text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/Nemotron-CC-v2/Translated-Diverse-QA-split/de/",
        dataset_key="text",
    ),
    Dataset(
        path="/e/scratch/dachsador-1/wang55/raw_data/finewiki/data/dewiki/",
        dataset_key="text",
    ),
    Dataset(
        # Note: Verify if the language subfolder is exactly "language=German" on your server
        path="/e/scratch/dachsador-1/wang55/REFACOTR_DATA/PleIAs/common_corpus_split/open_type=Open%20Science/language=German",
        dataset_key="text",
    ),
]


running_on_jupyter = os.environ.get("SYSTEMNAME").lower() == "jupiter"
if not running_on_jupyter:
    # we repalce /e/scratch/dachsador-1/wang55/REFACOTR_DATA to /p/data1/trustllmd/wang55/REFACOTR_DATA
    for ds in DATASETS:
        ds.path = ds.path.replace(
            "/e/scratch/dachsador-1/wang55/REFACOTR_DATA/",
            "/p/data1/trustllmd/wang55/REFACOTR_DATA/",
        )

# ---------------------------------------------------------------------------
# Sampling algorithms
# ------- --------------------------------------------------------------------m
EPS = 1e-9
MIN_PARQUET_FILES = 1
DIRICHLET_ALPHA = 1.0

# ---------------------------------------------------------------------------
# Language-grouped Dirichlet
# ---------------------------------------------------------------------------
# Under a flat Dirichlet, a group of k datasets out of n receives an expected
# weight of k/n. With 2 EN, 7 FR and 7 DE sources that gives an implicit macro
# prior of 12.5 / 43.75 / 43.75 -- a consequence of the directory count, not a
# design choice. The grouped sampler below sets per-dataset alphas so that each
# language group's alphas sum to the same value, making the expected macro
# share independent of how many sources a language happens to have.
#
# This is a sampling PRIOR, not a constraint: no sample is rejected and no
# floor is enforced.

# Indices into DATASETS, grouped by language.
# Must cover every dataset exactly once; validated at call time.
LANGUAGE_GROUPS = {
    "en": (0, 1),
    "fr": (2, 3, 4, 5, 6, 7, 8),
    "de": (9, 10, 11, 12, 13, 14, 15),
}

# Expected macro share per language. Must sum to 1.0.
GROUP_TARGET_SHARE = {"en": 1 / 3, "fr": 1 / 3, "de": 1 / 3}

# Sum of all alphas at concentration 1.0. Higher = tighter around the targets.
GROUPED_TOTAL_ALPHA = 21.0

# Per-sample concentration multiplier, drawn log-uniform on this range.
# Low values give mixtures spread widely over the simplex, high values give
# mixtures clustered near the target shares. Sweeping both regimes across the
# swarm is what lets the regression fit the trade-off rather than one point.
GROUPED_CONCENTRATION_RANGE = (0.2, 4.0)

# ---------------------------------------------------------------------------
# DEAD CODE: the STAGED_* settings below refer to the old 40-dataset D4 pool,
# not the 16 multilingual sources in DATASETS. The group indices are out of
# range and STAGED_ACTIVE_GROUP resolves to an empty group. This is only
# reachable via --algorithm staged_prior / staged_feasible, which this project
# does not use. Do not enable without rewriting the groups by language first.
# ---------------------------------------------------------------------------
# High enough to keep coarse group totals close to target once you split
# into SET_A / SET_B / SET_C, while the active group's inner mix still varies.
STAGED_GROUP_TOTAL_STRENGTH = 300.0
STAGED_ACTIVE_GROUP = "wiki_and_reasoning"
STAGED_PRIOR_GROUPS = (
    StagedPriorGroup(
        name="cc",
        dataset_indices=tuple(range(14)),
        target_pct=50.0,
        frozen_inner_pct=[
            0.1100,
            0.2420,
            0.3540,
            0.0900,
            0.0290,
            0.0600,
            0.0020,
            0.0050,
            0.0020,
            0.0590,
            0.0070,
            0.0080,
            0.0110,
            0.0210,
        ],
        lock_macro_pct=False,
    ),
    StagedPriorGroup(
        name="code",
        dataset_indices=tuple(range(14, 23)),
        target_pct=20.0,
        frozen_inner_pct=[
            0.39,
            0.18,
            0.083,
            0.065,
            0.18,
            0.0308,
            0.0158,
            0.0173,
            0.040,
        ],
        lock_macro_pct=False,
    ),
    StagedPriorGroup(
        name="math_and_sft_like",
        dataset_indices=tuple(range(23, 31)),
        target_pct=15.0,
        frozen_inner_pct=[
            0.1350048216,
            0.2478302797,
            0.08968177435,
            0.1899710704,
            0.1253616201,
            0.1639344262,
            0.03857280617,
            0.009643201543,
        ],
        lock_macro_pct=False,
    ),
    StagedPriorGroup(
        name="wiki_and_reasoning",
        dataset_indices=tuple(range(31, len(DATASETS))),
        target_pct=15.0,
        frozen_inner_pct=[
            0.0241,
            0.1795,
            0.1072,
            0.1268,
            0.1679,
            0.1455,
            0.0079,
            0.1848,
            0.0563,
        ],
        lock_macro_pct=False,
    ),
)


def format_weight(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def sample_dirichlet(
    num_weights: int, rng: random.Random, alpha: float = DIRICHLET_ALPHA
) -> list[float]:
    if num_weights <= 0:
        return []
    draws = [rng.gammavariate(alpha, 1.0) for _ in range(num_weights)]
    if sum(draws) <= 0:
        return [1.0 / num_weights] * num_weights
    return draws


def normalize_distribution(values: list[float], label: str) -> list[float]:
    if not values:
        raise ValueError(f"{label} cannot be empty")
    if any(value < 0 for value in values):
        raise ValueError(f"{label} cannot contain negative values")

    total = sum(values)
    if total <= 0:
        raise ValueError(f"{label} must sum to a positive value")

    return [value / total for value in values]


def sample_centered_dirichlet(
    target_values: list[float],
    rng: random.Random,
    strength: float | None = None,
) -> list[float]:
    strength = STAGED_GROUP_TOTAL_STRENGTH if strength is None else strength
    if strength <= 0:
        raise ValueError(f"STAGED_GROUP_TOTAL_STRENGTH must be positive: {strength}")

    center = normalize_distribution(target_values, "staged prior targets")
    alphas = [max(value * strength, EPS) for value in center]
    draws = [rng.gammavariate(alpha, 1.0) for alpha in alphas]
    if sum(draws) <= 0:
        return center
    return normalize_distribution(draws, "staged prior draws")


def get_active_staged_prior_groups(
    groups: tuple[StagedPriorGroup, ...], active_group_name: str
) -> tuple[StagedPriorGroup, ...]:
    active_idx = None
    for idx, group in enumerate(groups):
        if group.name == active_group_name:
            active_idx = idx
            break

    if active_idx is None:
        raise ValueError(
            f"STAGED_ACTIVE_GROUP={active_group_name!r} does not match any staged prior group"
        )

    return groups[: active_idx + 1]


def validate_staged_prior_groups(
    groups: tuple[StagedPriorGroup, ...], n_datasets: int
) -> tuple[StagedPriorGroup, ...]:
    if not groups:
        raise ValueError("STAGED_PRIOR_GROUPS cannot be empty")

    seen_names = set()
    seen_indices = set()
    for group in groups:
        if group.name in seen_names:
            raise ValueError(f"Duplicate staged prior group name: {group.name}")
        seen_names.add(group.name)

        if not group.dataset_indices:
            raise ValueError(
                f"Staged prior group {group.name!r} must contain at least one dataset index"
            )
        if group.target_pct <= 0:
            raise ValueError(
                f"Staged prior group {group.name!r} must have target_pct > 0"
            )

        for dataset_idx in group.dataset_indices:
            if dataset_idx < 0 or dataset_idx >= n_datasets:
                raise ValueError(
                    f"Staged prior group {group.name!r} has invalid dataset index {dataset_idx}"
                )
            if dataset_idx in seen_indices:
                raise ValueError(
                    f"Dataset index {dataset_idx} is assigned to multiple staged prior groups"
                )
            seen_indices.add(dataset_idx)

        if group.frozen_inner_pct is not None:
            if len(group.frozen_inner_pct) != len(group.dataset_indices):
                raise ValueError(
                    f"Staged prior group {group.name!r} frozen_inner_pct length must match "
                    f"dataset_indices ({len(group.frozen_inner_pct)} != {len(group.dataset_indices)})"
                )
            normalize_distribution(
                list(group.frozen_inner_pct),
                f"staged prior frozen_inner_pct for {group.name}",
            )

    active_groups = get_active_staged_prior_groups(groups, STAGED_ACTIVE_GROUP)
    for group in active_groups[:-1]:
        if group.frozen_inner_pct is None:
            raise ValueError(
                f"Earlier staged prior group {group.name!r} must set frozen_inner_pct "
                f"before you tune {STAGED_ACTIVE_GROUP!r}"
            )

    return active_groups


def sample_staged_group_totals(
    groups: tuple[StagedPriorGroup, ...],
    rng: random.Random,
) -> list[float]:
    if len(groups) == 1:
        return [100.0]

    locked_indices = [idx for idx, group in enumerate(groups) if group.lock_macro_pct]
    unlocked_indices = [
        idx for idx, group in enumerate(groups) if not group.lock_macro_pct
    ]
    locked_total_pct = sum(groups[idx].target_pct for idx in locked_indices)
    if locked_total_pct > 100.0 + EPS:
        raise RuntimeError(
            f"Locked staged group target_pct sums to more than 100: {locked_total_pct}"
        )
    remaining_total_pct = max(100.0 - locked_total_pct, 0.0)
    if not unlocked_indices and remaining_total_pct > EPS:
        raise RuntimeError(
            "All staged groups are macro-locked but their target_pct does not sum to 100."
        )

    for _ in range(2000):
        sampled_totals = [0.0] * len(groups)
        for idx in locked_indices:
            sampled_totals[idx] = groups[idx].target_pct

        if unlocked_indices:
            if len(unlocked_indices) == 1:
                sampled_totals[unlocked_indices[0]] = remaining_total_pct
            else:
                sampled_shares = sample_centered_dirichlet(
                    [groups[idx].target_pct for idx in unlocked_indices],
                    rng,
                )
                for idx, share in zip(unlocked_indices, sampled_shares):
                    sampled_totals[idx] = share * remaining_total_pct

        feasible = True
        for group, group_total_pct in zip(groups, sampled_totals):
            if group.frozen_inner_pct is not None:
                continue
            group_datasets = [DATASETS[idx] for idx in group.dataset_indices]
            group_min_total = sum(ds.min_pct or 0.0 for ds in group_datasets)
            group_max_total = sum(
                ds.max_pct if ds.max_pct is not None else 100.0 for ds in group_datasets
            )
            if (
                group_total_pct + EPS < group_min_total
                or group_total_pct - EPS > group_max_total
            ):
                feasible = False
                break
        if feasible:
            return sampled_totals

    raise RuntimeError(
        "Could not sample staged group totals that satisfy dataset min/max constraints. "
        "Lower target_pct for the constrained group or relax dataset max_pct."
    )


def get_group_inner_prior_targets(group: StagedPriorGroup) -> list[float]:
    targets = []
    for dataset_idx in group.dataset_indices:
        ds = DATASETS[dataset_idx]
        if ds.max_pct is not None and ds.max_pct > 0:
            targets.append(ds.max_pct)
        else:
            targets.append(1.0)
    return targets


def sample_feasible_group_weights(
    group: StagedPriorGroup, group_total_pct: float, rng: random.Random
) -> list[float]:
    if group_total_pct < 0:
        raise ValueError(f"group_total_pct must be non-negative: {group_total_pct}")

    group_datasets = [DATASETS[idx] for idx in group.dataset_indices]
    group_min_total = sum(ds.min_pct or 0.0 for ds in group_datasets)
    group_max_total = sum(
        ds.max_pct if ds.max_pct is not None else group_total_pct
        for ds in group_datasets
    )
    if group_min_total > group_total_pct + EPS:
        raise ValueError(
            f"Group {group.name!r} min_pct sum exceeds available total: "
            f"{group_min_total} > {group_total_pct}"
        )
    if group_max_total + EPS < group_total_pct:
        raise ValueError(
            f"Group {group.name!r} max_pct sum is too small for total: "
            f"{group_max_total} < {group_total_pct}"
        )

    order = list(range(len(group.dataset_indices)))
    rng.shuffle(order)
    sampled = [0.0] * len(group.dataset_indices)
    remaining_total = group_total_pct

    for order_idx, local_idx in enumerate(order):
        ds = group_datasets[local_idx]
        remaining_indices = order[order_idx + 1 :]

        current_min = ds.min_pct or 0.0
        current_max = ds.max_pct if ds.max_pct is not None else group_total_pct

        remaining_min = sum(
            (group_datasets[idx].min_pct or 0.0) for idx in remaining_indices
        )
        remaining_max = sum(
            (
                group_datasets[idx].max_pct
                if group_datasets[idx].max_pct is not None
                else group_total_pct
            )
            for idx in remaining_indices
        )

        lower = max(current_min, remaining_total - remaining_max, 0.0)
        upper = min(current_max, remaining_total - remaining_min)

        if lower > upper + EPS:
            raise ValueError(
                f"Group {group.name!r} constraints are infeasible while sampling "
                f"(dataset index {group.dataset_indices[local_idx]}: {lower} > {upper})"
            )

        if order_idx == len(order) - 1:
            value = remaining_total
        else:
            value = rng.uniform(lower, upper)

        sampled[local_idx] = value
        remaining_total -= value

    if abs(sum(sampled) - group_total_pct) > 1e-6:
        raise ValueError(
            f"Group {group.name!r} sampled total drifted from target: "
            f"{sum(sampled)} != {group_total_pct}"
        )

    return sampled


def normalize_to_percentages(weights: list[float]) -> list[float]:
    if len(weights) != len(DATASETS):
        raise ValueError(
            f"Algorithm returned {len(weights)} weights but expected {len(DATASETS)}"
        )
    if any(weight < 0 for weight in weights):
        raise ValueError("Algorithm returned a negative weight, which is not allowed")

    total = sum(weights)
    if total <= 0:
        return [0.0] * len(weights)

    return [(weight / total) * 100.0 for weight in weights]


def validate_dataset_constraints(datasets: list[Dataset]) -> None:
    for ds in datasets:
        if ds.min_pct is not None and not (0.0 <= ds.min_pct <= 100.0):
            raise ValueError(
                f"Dataset min_pct must be in [0, 100]: {ds.path} -> {ds.min_pct}"
            )
        if ds.max_pct is not None and not (0.0 <= ds.max_pct <= 100.0):
            raise ValueError(
                f"Dataset max_pct must be in [0, 100]: {ds.path} -> {ds.max_pct}"
            )
        if (
            ds.min_pct is not None
            and ds.max_pct is not None
            and ds.min_pct > ds.max_pct
        ):
            raise ValueError(
                f"Dataset min_pct cannot exceed max_pct: {ds.path} -> "
                f"{ds.min_pct} > {ds.max_pct}"
            )


def sample_satisfies_dataset_constraints(
    weights_pct: list[float],
    datasets: list[Dataset],
    ignored_dataset_indices: set[int] | None = None,
) -> bool:
    ignored_dataset_indices = ignored_dataset_indices or set()
    for dataset_idx, (weight, ds) in enumerate(zip(weights_pct, datasets)):
        if dataset_idx in ignored_dataset_indices:
            continue
        if ds.min_pct is not None and weight + EPS < ds.min_pct:
            return False
        if ds.max_pct is not None and weight - EPS > ds.max_pct:
            return False
    return True


def get_frozen_staged_dataset_indices(
    groups: tuple[StagedPriorGroup, ...], active_group_name: str
) -> set[int]:
    active_groups = get_active_staged_prior_groups(groups, active_group_name)
    frozen_indices = set()
    for group in active_groups:
        if group.frozen_inner_pct is not None:
            frozen_indices.update(group.dataset_indices)
    return frozen_indices


def finalize_weights(raw_weights: list[float]) -> list[float]:
    return normalize_to_percentages(raw_weights)


def inspect_parquet_files(
    dataset_dir: Path, stop_after: int | None = None
) -> tuple[int, Path | None]:
    count = 0
    first_parquet: Path | None = None
    for parquet_path in dataset_dir.rglob("*.parquet"):
        if parquet_path.is_file():
            if first_parquet is None:
                first_parquet = parquet_path
            count += 1
            if stop_after is not None and count >= stop_after:
                break
    return count, first_parquet


def read_parquet_columns(parquet_path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to validate parquet schema metadata. "
            "Use the project Python environment before running this script."
        ) from exc

    return list(pq.ParquetFile(parquet_path).schema_arrow.names)


def validate_dataset_paths(
    datasets: list[Dataset], min_parquet_files: int = MIN_PARQUET_FILES
) -> list[tuple[Path, int, Path, str]]:
    validated = []
    errors = []

    for ds in datasets:
        dataset_dir = Path(ds.path).expanduser()
        if not dataset_dir.exists():
            errors.append(f"Dataset path does not exist: {dataset_dir}")
            continue
        if not dataset_dir.is_dir():
            errors.append(f"Dataset path is not a directory: {dataset_dir}")
            continue

        parquet_count, first_parquet = inspect_parquet_files(
            dataset_dir, stop_after=min_parquet_files
        )
        if parquet_count < min_parquet_files:
            errors.append(
                f"Dataset path must contain more than 5 parquet files: "
                f"{dataset_dir} (found {parquet_count})"
            )
            continue
        if first_parquet is None:
            errors.append(
                f"Dataset path does not contain any parquet files: {dataset_dir}"
            )
            continue

        try:
            parquet_columns = read_parquet_columns(first_parquet)
        except Exception as exc:
            errors.append(
                f"Could not read parquet metadata from {first_parquet}: {exc}"
            )
            continue

        if ds.dataset_key not in parquet_columns:
            errors.append(
                f"Dataset key '{ds.dataset_key}' not found in first parquet file schema: "
                f"{first_parquet} (columns: {parquet_columns})"
            )
            continue

        validated.append(
            (
                dataset_dir.resolve(),
                parquet_count,
                first_parquet.resolve(),
                ds.dataset_key,
            )
        )

    if errors:
        raise ValueError("\n".join(errors))

    return validated


def random_algorithm(n: int, rng: random.Random) -> list[float]:
    """
    Default random algorithm:
    - Pick a random subset size k in [1, n]
    - Pick k dataset indices without replacement
    - Assign each a random positive score
    - Remaining datasets get weight 0.0

    The generator later normalizes these scores into percentages and applies
    dataset-level min/max percentage constraints.
    """
    k = rng.randint(1, n)
    chosen = rng.sample(range(n), k)
    weights = [0.0] * n
    for idx in chosen:
        weights[idx] = rng.uniform(1.0, 10.0)
    return weights


def dirichlet_algorithm(n: int, rng: random.Random) -> list[float]:
    """Dense Dirichlet proposal over all datasets."""
    return sample_dirichlet(n, rng)


def build_language_alpha_vector(n: int, concentration: float) -> list[float]:
    """
    Per-dataset Dirichlet alphas giving each language its target macro share.

    If x ~ Dirichlet(a_1 ... a_n), the sum over any subset S is
    Beta(A_S, A_total - A_S) with mean A_S / A_total. Making each language
    group's alphas sum to the same value therefore gives every language the
    same expected share, regardless of how many datasets it contains.
    """
    covered = sorted(idx for indices in LANGUAGE_GROUPS.values() for idx in indices)
    if covered != list(range(n)):
        raise ValueError(
            f"LANGUAGE_GROUPS must cover dataset indices 0..{n - 1} exactly once; "
            f"got {covered}"
        )
    if abs(sum(GROUP_TARGET_SHARE.values()) - 1.0) > 1e-6:
        raise ValueError(
            f"GROUP_TARGET_SHARE must sum to 1.0; got {sum(GROUP_TARGET_SHARE.values())}"
        )
    missing = set(LANGUAGE_GROUPS) - set(GROUP_TARGET_SHARE)
    if missing:
        raise ValueError(f"GROUP_TARGET_SHARE is missing entries for: {sorted(missing)}")

    alphas = [0.0] * n
    for name, indices in LANGUAGE_GROUPS.items():
        per_dataset = (
            concentration * GROUPED_TOTAL_ALPHA * GROUP_TARGET_SHARE[name] / len(indices)
        )
        for idx in indices:
            alphas[idx] = max(per_dataset, EPS)
    return alphas


def grouped_dirichlet_algorithm(n: int, rng: random.Random) -> list[float]:
    """
    Dense Dirichlet with per-dataset alphas grouped by language.

    Each language group's alphas sum to the same value, so EN, FR and DE all
    have the same expected macro share even though EN has 2 sources and FR/DE
    have 7 each. A per-sample concentration factor, drawn log-uniform over
    GROUPED_CONCENTRATION_RANGE, varies how tightly each mixture clusters
    around those targets, so the swarm covers both diffuse and concentrated
    regimes in one pass.

    This is a sampling prior, not a constraint: no sample is rejected and no
    floor is enforced. Individual mixtures still range roughly 5%-65% for any
    single language.
    """
    low, high = GROUPED_CONCENTRATION_RANGE
    concentration = math.exp(rng.uniform(math.log(low), math.log(high)))
    alphas = build_language_alpha_vector(n, concentration)
    draws = [rng.gammavariate(alpha, 1.0) for alpha in alphas]
    total = sum(draws)
    if total <= 0:
        return [1.0 / n] * n
    return draws


def sparse_dirichlet_algorithm(n: int, rng: random.Random) -> list[float]:
    """
    Sparse Dirichlet proposal:
    - Pick a random subset size k in [1, n]
    - Sample a Dirichlet vector only on that subset
    - Keep the remaining datasets at 0
    """
    k = rng.randint(1, n)
    chosen = rng.sample(range(n), k)
    weights = [0.0] * n
    subset_weights = sample_dirichlet(k, rng)
    for idx, weight in zip(chosen, subset_weights):
        weights[idx] = weight
    return weights


def staged_prior_algorithm(n: int, rng: random.Random) -> list[float]:
    """
    Hard-coded staged prior sampler.

    Example workflow:
    - Start with all datasets in SET_A and tune the full pool
    - After you find a good SET_A inner mix, split the remaining datasets into
      SET_B / SET_C blocks
    - Paste the best SET_A inner mix into frozen_inner_pct
    - Move STAGED_ACTIVE_GROUP forward to tune the next block while keeping
      earlier blocks fixed
    """
    if n != len(DATASETS):
        raise ValueError(
            f"staged_prior_algorithm expected {len(DATASETS)} datasets but got {n}"
        )

    active_groups = validate_staged_prior_groups(STAGED_PRIOR_GROUPS, n)
    group_totals = sample_staged_group_totals(active_groups, rng)

    weights = [0.0] * n
    for group, group_total_pct in zip(active_groups, group_totals):
        if group.frozen_inner_pct is not None:
            inner_distribution = normalize_distribution(
                list(group.frozen_inner_pct),
                f"staged prior frozen_inner_pct for {group.name}",
            )
        else:
            if len(active_groups) == 1:
                inner_distribution = sample_centered_dirichlet(
                    get_group_inner_prior_targets(group),
                    rng,
                    strength=100.0,
                )
            else:
                inner_distribution = normalize_distribution(
                    sample_dirichlet(len(group.dataset_indices), rng),
                    f"staged prior sampled inner mix for {group.name}",
                )

        for dataset_idx, inner_share in zip(group.dataset_indices, inner_distribution):
            weights[dataset_idx] = group_total_pct * inner_share

    return weights


def staged_feasible_algorithm(n: int, rng: random.Random) -> list[float]:
    """
    Staged sampler that keeps min/max constraints as feasibility rules.

    When there is only one active group, sample directly inside the feasible
    region instead of centering on a prior. Earlier frozen groups and later
    multi-group active sampling still follow the staged structure.
    """
    if n != len(DATASETS):
        raise ValueError(
            f"staged_feasible_algorithm expected {len(DATASETS)} datasets but got {n}"
        )

    active_groups = validate_staged_prior_groups(STAGED_PRIOR_GROUPS, n)
    group_totals = sample_staged_group_totals(active_groups, rng)

    weights = [0.0] * n
    for group, group_total_pct in zip(active_groups, group_totals):
        if group.frozen_inner_pct is not None:
            inner_distribution = normalize_distribution(
                list(group.frozen_inner_pct),
                f"staged feasible frozen_inner_pct for {group.name}",
            )
            for dataset_idx, inner_share in zip(
                group.dataset_indices, inner_distribution
            ):
                weights[dataset_idx] = group_total_pct * inner_share
            continue

        sampled_weights = sample_feasible_group_weights(group, group_total_pct, rng)
        for dataset_idx, dataset_weight in zip(group.dataset_indices, sampled_weights):
            weights[dataset_idx] = dataset_weight

    return weights


# ---------------------------------------------------------------------------
# Algorithm registry — add your custom algorithms here
# ---------------------------------------------------------------------------
ALGORITHMS = {
    "random": random_algorithm,
    "dirichlet": dirichlet_algorithm,
    "grouped_dirichlet": grouped_dirichlet_algorithm,
    "sparse_dirichlet": sparse_dirichlet_algorithm,
    "staged_prior": staged_prior_algorithm,
    "staged_feasible": staged_feasible_algorithm,
    # "my_algo": my_algorithm,
}


# ---------------------------------------------------------------------------
# Config generation helpers
# ---------------------------------------------------------------------------


def build_dataloader_block(
    active_datasets, active_weights, algorithm, sample_idx, gen_seed
):
    """Return the replacement dataloader block as a string (indented with 4 spaces)."""
    indent = "    "
    lines = []

    lines.append(
        f"{indent}# dataloader"
        f"  (auto-generated | algorithm={algorithm} | sample={sample_idx} | gen_seed={gen_seed})"
    )

    # dataset list
    lines.append(f"{indent}config.dataloader.dataset = [")
    for ds in active_datasets:
        lines.append(f'{indent}    "{ds.dataset}",')
    lines.append(f"{indent}]")
    lines.append("")

    # dataset_path tuple
    lines.append(f"{indent}config.dataloader.dataset_path = (")
    for ds in active_datasets:
        lines.append(f'{indent}    "{ds.path}",')
    lines.append(f"{indent})")
    lines.append("")

    # inner_name
    inner = ", ".join(f'"{ds.inner_name}"' for ds in active_datasets)
    lines.append(f"{indent}config.dataloader.dataset_inner_name = [{inner}]")

    # split
    splits = ", ".join(f'"{ds.split}"' for ds in active_datasets)
    lines.append(f"{indent}config.dataloader.dataset_split = [{splits}]")

    # dataset_key
    keys = ", ".join(f'"{ds.dataset_key}"' for ds in active_datasets)
    lines.append(f"{indent}config.dataloader.dataset_key = [{keys}]")

    # weights (only non-zero)
    weights_str = ", ".join(format_weight(w) for w in active_weights)
    lines.append(f"{indent}config.dataloader.dataset_weights = [{weights_str}]")

    return "\n".join(lines)


def replace_dataloader_block(template_text, new_block):
    """
    Find the dataloader section (starts at '    # dataloader', ends just before
    '    # training') and replace it with new_block.

    The lines after dataset_weights (shuffle_buffer_size, mix_in_seq, streaming,
    num_workers, etc.) are preserved from the template.
    """
    # Match from the dataloader comment through dataset_weights assignment,
    # capturing everything after dataset_weights up to (but not including)
    # the '# training' comment.
    pattern = re.compile(
        r"(    # dataloader.*?)"  # opening comment (group 1 — replaced)
        r"config\.dataloader\.dataset_weights\s*=\s*\[.*?\]"  # weights line (replaced)
        r"(.*?)"  # lines after weights (group 2 — kept)
        r"(?=\n    # training)",  # lookahead: stop before # training
        re.DOTALL,
    )

    def replacer(m):
        return new_block + m.group(2)

    result, count = pattern.subn(replacer, template_text)
    if count == 0:
        raise ValueError(
            "Could not locate the dataloader block in the template. "
            "Make sure the template has '    # dataloader' and '    # training' comments "
            "and a 'config.dataloader.dataset_weights = [...]' assignment."
        )
    return result


def replace_seed(text, new_seed):
    """Replace config.debug.seed = <N> with new_seed."""
    pattern = re.compile(r"(config\.debug\.seed\s*=\s*)\d+")
    result, count = pattern.subn(lambda m: m.group(1) + str(new_seed), text)
    if count == 0:
        # Not fatal — just warn
        print(
            f"  [warn] config.debug.seed not found in template; skipping seed replacement"
        )
    return result


def prepend_autogen_comment(text, algorithm, sample_idx, gen_seed):
    comment = (
        f"# Auto-generated by generate_configs.py"
        f" | algorithm={algorithm} | sample={sample_idx} | gen_seed={gen_seed}\n"
    )
    return comment + text


def get_dataset_display_lines(ds: Dataset, dataset_idx: int) -> tuple[str, str]:
    dataset_path = Path(ds.path)
    parts = [
        part for part in dataset_path.parts if part and part != dataset_path.anchor
    ]

    if len(parts) >= 2:
        return f"{dataset_idx:02d} {parts[-2]}", parts[-1]
    if len(parts) == 1:
        return f"{dataset_idx:02d} {parts[-1]}", ""

    fallback = ds.inner_name or ds.dataset or f"dataset_{dataset_idx:02d}"
    return f"{dataset_idx:02d} {fallback}", ""


def get_dataset_display_name(ds: Dataset, dataset_idx: int) -> str:
    label_top, label_bottom = get_dataset_display_lines(ds, dataset_idx)
    return f"{label_top} / {label_bottom}" if label_bottom else label_top


def compute_quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]

    position = (len(sorted_values) - 1) * q
    lower_idx = int(position)
    upper_idx = min(lower_idx + 1, len(sorted_values) - 1)
    blend = position - lower_idx
    lower_value = sorted_values[lower_idx]
    upper_value = sorted_values[upper_idx]
    return lower_value * (1.0 - blend) + upper_value * blend


def summarize_generated_weights(
    sample_weights: list[list[float]],
) -> list[dict[str, object]]:
    if not sample_weights:
        return []

    num_samples = len(sample_weights)
    summary = []
    for dataset_idx, ds in enumerate(DATASETS):
        values = [weights[dataset_idx] for weights in sample_weights]
        label_top, label_bottom = get_dataset_display_lines(ds, dataset_idx)
        summary.append(
            build_distribution_summary_row(
                index=dataset_idx,
                label=get_dataset_display_name(ds, dataset_idx),
                label_top=label_top,
                label_bottom=label_bottom,
                path=ds.path,
                min_pct_constraint=ds.min_pct,
                max_pct_constraint=ds.max_pct,
                values=values,
                num_samples=num_samples,
            )
        )

    return summary


def build_distribution_summary_row(
    *,
    index: int | str,
    label: str,
    label_top: str,
    label_bottom: str,
    path: str,
    min_pct_constraint: float | None,
    max_pct_constraint: float | None,
    values: list[float],
    num_samples: int,
) -> dict[str, object]:
    sorted_values = sorted(values)
    nonzero_count = sum(value > EPS for value in values)
    return {
        "index": index,
        "label": label,
        "label_top": label_top,
        "label_bottom": label_bottom,
        "path": path,
        "min_pct_constraint": min_pct_constraint,
        "max_pct_constraint": max_pct_constraint,
        "count_nonzero": nonzero_count,
        "nonzero_fraction": nonzero_count / num_samples,
        "min": sorted_values[0],
        "p25": compute_quantile(sorted_values, 0.25),
        "median": compute_quantile(sorted_values, 0.50),
        "mean": sum(sorted_values) / num_samples,
        "p75": compute_quantile(sorted_values, 0.75),
        "max": sorted_values[-1],
    }


def summarize_staged_focus_weights(
    sample_weights: list[list[float]],
    groups: tuple[StagedPriorGroup, ...],
    active_group_name: str,
) -> list[dict[str, object]]:
    if not sample_weights:
        return []

    num_samples = len(sample_weights)
    active_groups = get_active_staged_prior_groups(groups, active_group_name)
    summary = []

    for group in active_groups[:-1]:
        values = [
            sum(weights[idx] for idx in group.dataset_indices)
            for weights in sample_weights
        ]
        summary.append(
            build_distribution_summary_row(
                index=f"group:{group.name}",
                label=f"group {group.name}",
                label_top=f"group {group.name}",
                label_bottom="macro total",
                path=f"group:{group.name}",
                min_pct_constraint=None,
                max_pct_constraint=None,
                values=values,
                num_samples=num_samples,
            )
        )

    active_group = active_groups[-1]
    for dataset_idx in active_group.dataset_indices:
        ds = DATASETS[dataset_idx]
        values = [weights[dataset_idx] for weights in sample_weights]
        label_top, label_bottom = get_dataset_display_lines(ds, dataset_idx)
        summary.append(
            build_distribution_summary_row(
                index=dataset_idx,
                label=get_dataset_display_name(ds, dataset_idx),
                label_top=label_top,
                label_bottom=label_bottom,
                path=ds.path,
                min_pct_constraint=ds.min_pct,
                max_pct_constraint=ds.max_pct,
                values=values,
                num_samples=num_samples,
            )
        )

    return summary


def build_staged_group_manifest_entry(
    groups: tuple[StagedPriorGroup, ...],
    weights: list[float],
    active_group_name: str,
) -> list[dict[str, object]]:
    payload = []
    active_groups = get_active_staged_prior_groups(groups, active_group_name)
    frozen_group_names = {group.name for group in active_groups[:-1]}

    for group in groups:
        group_weights = [weights[idx] for idx in group.dataset_indices]
        is_active_group = group.name == active_group_name
        is_frozen_group = group.name in frozen_group_names
        payload.append(
            {
                "name": group.name,
                "role": (
                    "active"
                    if is_active_group
                    else "frozen"
                    if is_frozen_group
                    else "inactive"
                ),
                "is_active_group": is_active_group,
                "is_frozen_group": is_frozen_group,
                "inner_behavior": (
                    "frozen"
                    if (is_active_group or is_frozen_group)
                    and group.frozen_inner_pct is not None
                    else "sampled"
                    if is_active_group
                    else "frozen"
                    if is_frozen_group
                    else "unused"
                ),
                "macro_behavior": "locked" if group.lock_macro_pct else "sampled",
                "is_macro_locked": group.lock_macro_pct,
                "target_pct": group.target_pct,
                "dataset_indices": list(group.dataset_indices),
                "total_weight": sum(group_weights),
                "dataset_weights": group_weights,
                "dataset_paths": [DATASETS[idx].path for idx in group.dataset_indices],
                "frozen_inner_pct": (
                    list(group.frozen_inner_pct)
                    if group.frozen_inner_pct is not None
                    else None
                ),
            }
        )
    return payload


def write_dataset_distribution_svg(
    output_path: Path,
    distribution_summary: list[dict[str, object]],
    algorithm: str,
    sample_count: int,
    attempt_count: int,
    title: str = "Dataset Weight Distribution",
) -> Path:
    if not distribution_summary:
        raise ValueError("distribution_summary cannot be empty")

    label_width = 340
    plot_width = 720
    stats_width = 190
    left_margin = 24
    top_margin = 96
    row_height = 36
    footer_height = 44
    width = left_margin + label_width + plot_width + stats_width + 24
    height = top_margin + len(distribution_summary) * row_height + footer_height
    plot_left = left_margin + label_width
    plot_right = plot_left + plot_width

    def x_pos(value: float) -> float:
        clipped = min(max(value, 0.0), 100.0)
        return plot_left + (clipped / 100.0) * plot_width

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: monospace; fill: #1f2933; }",
        ".title { font-size: 18px; font-weight: 700; }",
        ".subtitle { font-size: 12px; fill: #52606d; }",
        ".label { font-size: 11px; }",
        ".label-sub { font-size: 10px; fill: #334e68; }",
        ".stat { font-size: 10px; fill: #52606d; }",
        ".grid { stroke: #d9e2ec; stroke-width: 1; }",
        ".axis { stroke: #7b8794; stroke-width: 1.2; }",
        ".whisker { stroke: #486581; stroke-width: 1.4; }",
        ".box { fill: #9fb3c8; stroke: #334e68; stroke-width: 1; }",
        ".median { stroke: #102a43; stroke-width: 1.8; }",
        ".mean { fill: #d64545; }",
        ".maxcap { stroke: #d64545; stroke-width: 1.2; stroke-dasharray: 3 3; }",
        ".mincap { stroke: #2f6fed; stroke-width: 1.2; stroke-dasharray: 3 3; }",
        "</style>",
        f'<text x="{left_margin}" y="30" class="title">{html.escape(title)}</text>',
        f'<text x="{left_margin}" y="50" class="subtitle">algorithm={html.escape(algorithm)} | samples={sample_count} | attempts={attempt_count} | box=q25-q75, whisker=min-max, red dot=mean</text>',
        '<text x="24" y="68" class="subtitle">blue dashed=min_pct, red dashed=max_pct</text>',
    ]

    axis_y = top_margin - 18
    for tick in range(0, 101, 10):
        x = x_pos(float(tick))
        parts.append(
            f'<line x1="{x:.2f}" y1="{axis_y:.2f}" x2="{x:.2f}" y2="{height - footer_height + 10:.2f}" class="grid" />'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{axis_y - 8:.2f}" text-anchor="middle" class="label">{tick}%</text>'
        )
    parts.append(
        f'<line x1="{plot_left:.2f}" y1="{axis_y:.2f}" x2="{plot_right:.2f}" y2="{axis_y:.2f}" class="axis" />'
    )

    for row_idx, stats in enumerate(distribution_summary):
        y_center = top_margin + row_idx * row_height + row_height / 2
        box_top = y_center - 7
        label_top = html.escape(str(stats["label_top"]))
        label_bottom = html.escape(str(stats["label_bottom"]))
        mean = float(stats["mean"])
        min_value = float(stats["min"])
        q1 = float(stats["p25"])
        median = float(stats["median"])
        q3 = float(stats["p75"])
        max_value = float(stats["max"])
        min_cap = stats["min_pct_constraint"]
        max_cap = stats["max_pct_constraint"]
        nonzero_pct = float(stats["nonzero_fraction"]) * 100.0

        parts.append(
            f'<text x="{left_margin}" y="{y_center - 2:.2f}" class="label">{label_top}</text>'
        )
        if label_bottom:
            parts.append(
                f'<text x="{left_margin}" y="{y_center + 10:.2f}" class="label-sub">{label_bottom}</text>'
            )
        if min_cap is not None:
            x = x_pos(float(min_cap))
            parts.append(
                f'<line x1="{x:.2f}" y1="{y_center - 9:.2f}" x2="{x:.2f}" y2="{y_center + 9:.2f}" class="mincap" />'
            )
        if max_cap is not None:
            x = x_pos(float(max_cap))
            parts.append(
                f'<line x1="{x:.2f}" y1="{y_center - 9:.2f}" x2="{x:.2f}" y2="{y_center + 9:.2f}" class="maxcap" />'
            )

        parts.append(
            f'<line x1="{x_pos(min_value):.2f}" y1="{y_center:.2f}" x2="{x_pos(max_value):.2f}" y2="{y_center:.2f}" class="whisker" />'
        )
        parts.append(
            f'<rect x="{x_pos(q1):.2f}" y="{box_top:.2f}" width="{max(x_pos(q3) - x_pos(q1), 1.5):.2f}" height="14" class="box" />'
        )
        parts.append(
            f'<line x1="{x_pos(median):.2f}" y1="{box_top:.2f}" x2="{x_pos(median):.2f}" y2="{box_top + 14:.2f}" class="median" />'
        )
        parts.append(
            f'<circle cx="{x_pos(mean):.2f}" cy="{y_center:.2f}" r="3" class="mean" />'
        )
        parts.append(
            f'<text x="{plot_right + 14:.2f}" y="{y_center + 4:.2f}" class="stat">mean={mean:.2f}% | nz={nonzero_pct:.0f}%</text>'
        )

    parts.append("</svg>")
    output_path.write_text("\n".join(parts))
    return output_path


def escape_pdf_text(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_simple_pdf(page_width: float, page_height: float, content: str) -> bytes:
    content_bytes = content.encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width:.2f} {page_height:.2f}] "
            "/Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
        ).encode("latin-1"),
        b"<< /Length "
        + str(len(content_bytes)).encode("ascii")
        + b" >>\nstream\n"
        + content_bytes
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
    ]

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj_id, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def write_dataset_distribution_pdf(
    output_path: Path,
    distribution_summary: list[dict[str, object]],
    algorithm: str,
    sample_count: int,
    attempt_count: int,
    title: str = "Dataset Weight Distribution",
) -> Path:
    if not distribution_summary:
        raise ValueError("distribution_summary cannot be empty")

    label_width = 340
    plot_width = 720
    stats_width = 190
    left_margin = 24
    top_margin = 96
    row_height = 36
    footer_height = 44
    width = left_margin + label_width + plot_width + stats_width + 24
    height = top_margin + len(distribution_summary) * row_height + footer_height
    plot_left = left_margin + label_width
    plot_right = plot_left + plot_width

    def x_pos(value: float) -> float:
        clipped = min(max(value, 0.0), 100.0)
        return plot_left + (clipped / 100.0) * plot_width

    def pdf_y(top_y: float) -> float:
        return height - top_y

    commands = []

    def add_text(x: float, top_y: float, text: str, font: str = "F2", size: int = 11):
        commands.append(
            f"BT /{font} {size} Tf 1 0 0 1 {x:.2f} {pdf_y(top_y):.2f} Tm ({escape_pdf_text(text)}) Tj ET"
        )

    def add_line(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke_rgb: tuple[float, float, float],
        width_pt: float = 1.0,
        dash: tuple[float, float] | None = None,
    ):
        dash_cmd = "[] 0 d" if dash is None else f"[{dash[0]:.2f} {dash[1]:.2f}] 0 d"
        commands.append(
            "q "
            f"{width_pt:.2f} w {stroke_rgb[0]:.3f} {stroke_rgb[1]:.3f} {stroke_rgb[2]:.3f} RG "
            f"{dash_cmd} {x1:.2f} {pdf_y(y1):.2f} m {x2:.2f} {pdf_y(y2):.2f} l S Q"
        )

    def add_rect(
        x: float,
        top_y: float,
        rect_width: float,
        rect_height: float,
        *,
        fill_rgb: tuple[float, float, float],
        stroke_rgb: tuple[float, float, float],
        width_pt: float = 1.0,
    ):
        bottom_y = pdf_y(top_y + rect_height)
        commands.append(
            "q "
            f"{width_pt:.2f} w {stroke_rgb[0]:.3f} {stroke_rgb[1]:.3f} {stroke_rgb[2]:.3f} RG "
            f"{fill_rgb[0]:.3f} {fill_rgb[1]:.3f} {fill_rgb[2]:.3f} rg "
            f"{x:.2f} {bottom_y:.2f} {rect_width:.2f} {rect_height:.2f} re B Q"
        )

    def add_dot(x: float, top_y: float, radius: float = 2.5):
        bottom_y = pdf_y(top_y + radius)
        commands.append(
            "q 0.839 0.271 0.271 rg "
            f"{x - radius:.2f} {bottom_y - radius:.2f} {radius * 2:.2f} {radius * 2:.2f} re f Q"
        )

    add_text(left_margin, 30, title, font="F1", size=18)
    add_text(
        left_margin,
        50,
        f"algorithm={algorithm} | samples={sample_count} | attempts={attempt_count} | box=q25-q75, whisker=min-max, red dot=mean",
        font="F1",
        size=12,
    )
    add_text(
        left_margin, 68, "blue dashed=min_pct, red dashed=max_pct", font="F1", size=12
    )

    axis_y = top_margin - 18
    for tick in range(0, 101, 10):
        x = x_pos(float(tick))
        add_line(
            x, axis_y, x, height - footer_height + 10, stroke_rgb=(0.851, 0.886, 0.925)
        )
        add_text(x - 10, axis_y - 8, f"{tick}%", size=10)
    add_line(
        plot_left,
        axis_y,
        plot_right,
        axis_y,
        stroke_rgb=(0.482, 0.529, 0.580),
        width_pt=1.2,
    )

    for row_idx, stats in enumerate(distribution_summary):
        y_center = top_margin + row_idx * row_height + row_height / 2
        box_top = y_center - 7
        label_top = str(stats["label_top"])
        label_bottom = str(stats["label_bottom"])
        mean = float(stats["mean"])
        min_value = float(stats["min"])
        q1 = float(stats["p25"])
        median = float(stats["median"])
        q3 = float(stats["p75"])
        max_value = float(stats["max"])
        min_cap = stats["min_pct_constraint"]
        max_cap = stats["max_pct_constraint"]
        nonzero_pct = float(stats["nonzero_fraction"]) * 100.0

        add_text(left_margin, y_center - 2, label_top, size=11)
        if label_bottom:
            add_text(left_margin, y_center + 10, label_bottom, size=10)
        if min_cap is not None:
            x = x_pos(float(min_cap))
            add_line(
                x,
                y_center - 9,
                x,
                y_center + 9,
                stroke_rgb=(0.184, 0.435, 0.929),
                width_pt=1.2,
                dash=(3, 3),
            )
        if max_cap is not None:
            x = x_pos(float(max_cap))
            add_line(
                x,
                y_center - 9,
                x,
                y_center + 9,
                stroke_rgb=(0.839, 0.271, 0.271),
                width_pt=1.2,
                dash=(3, 3),
            )

        add_line(
            x_pos(min_value),
            y_center,
            x_pos(max_value),
            y_center,
            stroke_rgb=(0.282, 0.396, 0.506),
            width_pt=1.4,
        )
        add_rect(
            x_pos(q1),
            box_top,
            max(x_pos(q3) - x_pos(q1), 1.5),
            14,
            fill_rgb=(0.624, 0.702, 0.784),
            stroke_rgb=(0.204, 0.306, 0.408),
        )
        add_line(
            x_pos(median),
            box_top,
            x_pos(median),
            box_top + 14,
            stroke_rgb=(0.063, 0.165, 0.263),
            width_pt=1.8,
        )
        add_dot(x_pos(mean), y_center)
        add_text(
            plot_right + 14,
            y_center + 4,
            f"mean={mean:.2f}% | nz={nonzero_pct:.0f}%",
            size=10,
        )

    output_path.write_bytes(build_simple_pdf(width, height, "\n".join(commands)))
    return output_path


def serialize_staged_prior_groups(
    groups: tuple[StagedPriorGroup, ...],
) -> list[dict[str, object]]:
    return [
        {
            "name": group.name,
            "dataset_indices": list(group.dataset_indices),
            "target_pct": group.target_pct,
            "lock_macro_pct": group.lock_macro_pct,
            "frozen_inner_pct": list(group.frozen_inner_pct)
            if group.frozen_inner_pct is not None
            else None,
        }
        for group in groups
    ]


def write_generation_config(
    output_dir: Path,
    args: argparse.Namespace,
    template_path: Path,
    validated_dataset_paths: list[tuple[Path, int, Path, str]],
    staged_prior_groups: tuple[StagedPriorGroup, ...] | None,
    attempt_count: int,
    max_attempts: int,
    accepted_samples: int,
    manifest_path: Path,
    distribution_svg_path: Path,
    distribution_pdf_path: Path,
    distribution_summary: list[dict[str, object]],
    staged_focus_svg_path: Path | None = None,
    staged_focus_pdf_path: Path | None = None,
    staged_focus_summary: list[dict[str, object]] | None = None,
) -> Path:
    datasets_payload = []
    for dataset_idx, (ds, validated_info, stats) in enumerate(
        zip(DATASETS, validated_dataset_paths, distribution_summary)
    ):
        dataset_dir, parquet_count, first_parquet, dataset_key = validated_info
        datasets_payload.append(
            {
                "index": dataset_idx,
                "label": get_dataset_display_name(ds, dataset_idx),
                "path": ds.path,
                "dataset_key": ds.dataset_key,
                "dataset": ds.dataset,
                "inner_name": ds.inner_name,
                "split": ds.split,
                "min_pct": ds.min_pct,
                "max_pct": ds.max_pct,
                "comment": ds.comment,
                "validated_dataset_dir": str(dataset_dir),
                "validated_parquet_count": parquet_count,
                "validated_first_parquet": str(first_parquet),
                "validated_dataset_key": dataset_key,
                "distribution": stats,
            }
        )

    staged_payload = None
    if args.algorithm in {"staged_prior", "staged_feasible"}:
        staged_payload = {
            "active_group": STAGED_ACTIVE_GROUP,
            "group_total_strength": args.staged_group_total_strength,
            "configured_groups": serialize_staged_prior_groups(STAGED_PRIOR_GROUPS),
            "validated_active_groups": serialize_staged_prior_groups(
                staged_prior_groups or ()
            ),
            "focus_distribution_svg_path": (
                str(staged_focus_svg_path.resolve())
                if staged_focus_svg_path is not None
                else None
            ),
            "focus_distribution_pdf_path": (
                str(staged_focus_pdf_path.resolve())
                if staged_focus_pdf_path is not None
                else None
            ),
            "focus_distribution": staged_focus_summary,
        }

    payload = {
        "script_path": str(Path(__file__).resolve()),
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "cli_args": vars(args),
        "template_config": str(template_path),
        "output_dir": str(output_dir.resolve()),
        "algorithm": args.algorithm,
        "num_samples": args.num_samples,
        "seed": args.seed,
        "dirichlet_alpha": DIRICHLET_ALPHA,
        "language_groups": {
            name: list(indices) for name, indices in LANGUAGE_GROUPS.items()
        },
        "group_target_share": dict(GROUP_TARGET_SHARE),
        "grouped_total_alpha": GROUPED_TOTAL_ALPHA,
        "grouped_concentration_range": list(GROUPED_CONCENTRATION_RANGE),
        "min_parquet_files": MIN_PARQUET_FILES,
        "attempts_used": attempt_count,
        "max_attempts": max_attempts,
        "accepted_samples": accepted_samples,
        "manifest_path": str(manifest_path.resolve()),
        "distribution_svg_path": str(distribution_svg_path.resolve()),
        "distribution_pdf_path": str(distribution_pdf_path.resolve()),
        "staged": staged_payload,
        "datasets": datasets_payload,
    }

    config_path = output_dir / "generation_config.json"
    config_path.write_text(json.dumps(payload, indent=2))
    return config_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    global STAGED_GROUP_TOTAL_STRENGTH

    parser = argparse.ArgumentParser(
        description="Generate training configs with varied dataset weights."
    )
    parser.add_argument(
        "--template_config",
        required=True,
        help="Path to the template config Python file (e.g. ../m3/moe_100Bt.py)",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write generated configs into",
    )
    parser.add_argument(
        "--algorithm",
        default="dirichlet",
        choices=list(ALGORITHMS.keys()),
        help="Sampling algorithm to use (default: dirichlet)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of configs to generate (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global RNG seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--staged_group_total_strength",
        type=float,
        default=STAGED_GROUP_TOTAL_STRENGTH,
        help=(
            "Dirichlet concentration for staged macro group totals "
            f"(default: {STAGED_GROUP_TOTAL_STRENGTH})"
        ),
    )
    args = parser.parse_args()
    STAGED_GROUP_TOTAL_STRENGTH = args.staged_group_total_strength

    template_path = Path(args.template_config).resolve()
    output_dir = Path(args.output_dir)

    if not template_path.exists():
        print(f"Error: template config not found: {template_path}", file=sys.stderr)
        sys.exit(1)

    validate_dataset_constraints(DATASETS)
    validated_dataset_paths = validate_dataset_paths(DATASETS)

    output_dir.mkdir(parents=True, exist_ok=True)

    template_text = template_path.read_text()
    algo_fn = ALGORITHMS[args.algorithm]
    n_datasets = len(DATASETS)
    staged_prior_groups = None
    ignored_dataset_indices = set()
    if args.algorithm in {"staged_prior", "staged_feasible"}:
        staged_prior_groups = validate_staged_prior_groups(
            STAGED_PRIOR_GROUPS, n_datasets
        )
        ignored_dataset_indices = get_frozen_staged_dataset_indices(
            staged_prior_groups, STAGED_ACTIVE_GROUP
        )
    rng = random.Random(args.seed)
    manifest = []
    generated_weights = []

    print(f"Template : {template_path}")
    print(f"Output   : {output_dir.resolve()}")
    print(f"Algorithm: {args.algorithm}")
    print(f"Datasets : {n_datasets}")
    print(f"Samples  : {args.num_samples}")
    print(f"Seed     : {args.seed}")
    if args.algorithm in {"staged_prior", "staged_feasible"}:
        print(f"Macro Dir: {args.staged_group_total_strength}")
    if staged_prior_groups is not None:
        target_msg = ", ".join(
            f"{group.name}~{format_weight(group.target_pct)}%"
            for group in staged_prior_groups
        )
        frozen_msg = (
            ", ".join(group.name for group in staged_prior_groups[:-1]) or "none"
        )
        print(f"Stage    : {STAGED_ACTIVE_GROUP}")
        print(f"Prior    : {target_msg}")
        print(f"Frozen   : {frozen_msg}")
    print("Parquet  : each dataset path must be a directory with >5 parquet files")
    for (
        dataset_dir,
        parquet_count,
        first_parquet,
        dataset_key,
    ) in validated_dataset_paths:
        parquet_msg = (
            f">={MIN_PARQUET_FILES}"
            if parquet_count >= MIN_PARQUET_FILES
            else str(parquet_count)
        )
        print(
            f"  [ok] {dataset_dir} ({parquet_msg} parquet files found, "
            f"checked key '{dataset_key}' in {first_parquet.name})"
        )
    print()

    attempt_idx = 0
    max_attempts = max(args.num_samples * 100, 1000)

    while len(manifest) < args.num_samples:
        if attempt_idx >= max_attempts:
            raise RuntimeError(
                f"Only generated {len(manifest)} valid samples after {attempt_idx} attempts. "
                "Relax dataset min/max constraints or change the sampling algorithm."
            )

        attempt_idx += 1
        sample_idx = len(manifest)

        raw_weights = algo_fn(n_datasets, rng)
        weights = finalize_weights(raw_weights)

        if not sample_satisfies_dataset_constraints(
            weights,
            DATASETS,
            ignored_dataset_indices=ignored_dataset_indices,
        ):
            print(
                f"  [warn] attempt {attempt_idx}: rejected by dataset min/max constraints"
            )
            continue

        # Filter out zero-weight datasets
        active = [
            (DATASETS[j], weights[j]) for j in range(n_datasets) if weights[j] > EPS
        ]
        if not active:
            print(f"  [warn] attempt {attempt_idx}: all weights are 0 — skipping")
            continue

        active_datasets = [a[0] for a in active]
        active_weights = [a[1] for a in active]

        # Build replacement block
        new_block = build_dataloader_block(
            active_datasets, active_weights, args.algorithm, sample_idx, args.seed
        )

        # Substitute into template
        output_text = replace_dataloader_block(template_text, new_block)

        # Replace seed (per-config deterministic: base_seed * 10000 + sample_idx)
        per_config_seed = args.seed * 10000 + sample_idx
        output_text = replace_seed(output_text, per_config_seed)

        # Prepend auto-gen comment
        output_text = prepend_autogen_comment(
            output_text, args.algorithm, sample_idx, args.seed
        )

        # Write file
        out_file = output_dir / f"{sample_idx:04d}.py"
        out_file.write_text(output_text)

        manifest.append(
            {
                "id": f"{sample_idx:04d}",
                "algorithm": args.algorithm,
                "gen_seed": args.seed,
                "per_config_seed": per_config_seed,
                "active_datasets": [ds.path for ds in active_datasets],
                "active_dataset_keys": [ds.dataset_key for ds in active_datasets],
                "weights": active_weights,
                "staged_active_group": (
                    STAGED_ACTIVE_GROUP if staged_prior_groups is not None else None
                ),
                "staged_frozen_groups": (
                    [group.name for group in staged_prior_groups[:-1]]
                    if staged_prior_groups is not None
                    else None
                ),
                "staged_groups": (
                    build_staged_group_manifest_entry(
                        staged_prior_groups,
                        weights,
                        STAGED_ACTIVE_GROUP,
                    )
                    if staged_prior_groups is not None
                    else None
                ),
            }
        )
        generated_weights.append(list(weights))

        active_names = [Path(ds.path).name for ds in active_datasets]
        active_weights_fmt = [format_weight(weight) for weight in active_weights]
        print(f"  [{sample_idx:04d}] {active_names} -> {active_weights_fmt}")

    # Write manifest
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    distribution_summary = summarize_generated_weights(generated_weights)
    distribution_svg_path = write_dataset_distribution_svg(
        output_dir / "dataset_weight_distribution.svg",
        distribution_summary,
        args.algorithm,
        len(manifest),
        attempt_idx,
    )
    distribution_pdf_path = write_dataset_distribution_pdf(
        output_dir / "dataset_weight_distribution.pdf",
        distribution_summary,
        args.algorithm,
        len(manifest),
        attempt_idx,
    )
    staged_focus_summary = None
    staged_focus_svg_path = None
    staged_focus_pdf_path = None
    if staged_prior_groups is not None and len(staged_prior_groups) > 1:
        staged_focus_summary = summarize_staged_focus_weights(
            generated_weights, staged_prior_groups, STAGED_ACTIVE_GROUP
        )
        staged_focus_svg_path = write_dataset_distribution_svg(
            output_dir / "staged_focus_distribution.svg",
            staged_focus_summary,
            args.algorithm,
            len(manifest),
            attempt_idx,
            title="Staged Group Focus Distribution",
        )
        staged_focus_pdf_path = write_dataset_distribution_pdf(
            output_dir / "staged_focus_distribution.pdf",
            staged_focus_summary,
            args.algorithm,
            len(manifest),
            attempt_idx,
            title="Staged Group Focus Distribution",
        )
    generation_config_path = write_generation_config(
        output_dir,
        args,
        template_path,
        validated_dataset_paths,
        staged_prior_groups,
        attempt_idx,
        max_attempts,
        len(manifest),
        manifest_path,
        distribution_svg_path,
        distribution_pdf_path,
        distribution_summary,
        staged_focus_svg_path,
        staged_focus_pdf_path,
        staged_focus_summary,
    )

    print(f"\nWrote {len(manifest)} configs to {output_dir.resolve()}")
    print(f"Manifest: {manifest_path.resolve()}")
    print(f"Run cfg : {generation_config_path.resolve()}")
    print(f"Plot svg: {distribution_svg_path.resolve()}")
    print(f"Plot pdf: {distribution_pdf_path.resolve()}")
    if staged_focus_svg_path is not None and staged_focus_pdf_path is not None:
        print(f"Stage svg: {staged_focus_svg_path.resolve()}")
        print(f"Stage pdf: {staged_focus_pdf_path.resolve()}")


if __name__ == "__main__":
    main()
