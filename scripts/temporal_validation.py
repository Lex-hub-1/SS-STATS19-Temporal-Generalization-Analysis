#!/usr/bin/env python3
"""Leakage-safe temporal validation on raw STATS19 casualty records."""

import json
from pathlib import Path
import platform

import lightgbm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.model_selection import GroupShuffleSplit

from validation_common import (
    FEATURES,
    RANDOM_STATE,
    compare_rankings,
    evaluate,
    file_sha256,
    fit_model,
    ranking_dict,
    shap_ranking,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "stats19_escooter_temporal.csv"
RESULT_PATH = ROOT / "results" / "temporal_validation_results.json"
FIGURE_DIR = ROOT / "figures"
N_RANDOM_REPEATS = 20


def mean_sd(records, key):
    values = np.array([record[key] for record in records], dtype=float)
    return {"mean": round(float(values.mean()), 4), "sd": round(float(values.std(ddof=1)), 4)}


def vehicle_rate(frame, value):
    subset = frame[frame["NumVehicles"].eq(value)]
    severe = int(subset["Class"].eq(0).sum())
    return {"n": int(len(subset)), "serious_fatal_n": severe,
            "serious_fatal_rate": round(severe / len(subset), 4) if len(subset) else None}


df = pd.read_csv(DATA_PATH, dtype={"collision_index": str})
train = df[df["year"].le(2022)].copy()
test = df[df["year"].ge(2023)].copy()
train_groups = set(train["collision_index"])
test_groups = set(test["collision_index"])
temporal_overlap = len(train_groups & test_groups)
if temporal_overlap:
    raise RuntimeError("A collision appears in both temporal partitions")

temporal_model = fit_model(train[FEATURES], train["Class"])
temporal_metrics = evaluate(temporal_model, test[FEATURES], test["Class"])
temporal_rank = shap_ranking(temporal_model, test[FEATURES])

# A group-aware random benchmark with the same approximate train/test fraction.
# Repeated splits quantify how much a single random partition can vary.
test_group_fraction = len(test_groups) / df["collision_index"].nunique()
random_runs = []
representative = None
random_ranks = []
for repeat in range(N_RANDOM_REPEATS):
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_group_fraction, random_state=RANDOM_STATE + repeat
    )
    train_idx, test_idx = next(splitter.split(df, df["Class"], df["collision_index"]))
    random_train = df.iloc[train_idx]
    random_test = df.iloc[test_idx]
    fitted = fit_model(random_train[FEATURES], random_train["Class"])
    metrics = evaluate(fitted, random_test[FEATURES], random_test["Class"])
    metrics["n_train"] = int(len(random_train))
    metrics["n_test"] = int(len(random_test))
    metrics["group_overlap"] = len(
        set(random_train["collision_index"]) & set(random_test["collision_index"])
    )
    if metrics["group_overlap"]:
        raise RuntimeError(f"Group-aware random benchmark {repeat} contains collision overlap")
    rank = shap_ranking(fitted, random_test[FEATURES])
    random_ranks.append(rank)
    random_runs.append(metrics)
    if repeat == 0:
        representative = (fitted, random_train, random_test, metrics, rank)

random_model, random_train, random_test, random_metrics, representative_rank = representative
if random_metrics["group_overlap"]:
    raise RuntimeError("Group-aware random benchmark contains collision overlap")
random_importance_frame = pd.DataFrame(random_ranks).reindex(columns=FEATURES)
random_rank = random_importance_frame.mean().sort_values(ascending=False)
rank_comparison = compare_rankings(temporal_rank, random_rank)
random_shap_comparisons = [compare_rankings(temporal_rank, rank) for rank in random_ranks]
pairwise_random_comparisons = [
    compare_rankings(random_ranks[first], random_ranks[second])
    for first in range(len(random_ranks))
    for second in range(first + 1, len(random_ranks))
]
top5_frequency = {
    feature: sum(feature in rank.head(5).index for rank in random_ranks)
    for feature in FEATURES
}

per_test_year = {}
for year in sorted(test["year"].unique()):
    subset = test[test["year"].eq(year)]
    per_test_year[str(year)] = evaluate(
        temporal_model, subset[FEATURES], subset["Class"]
    )

results = {
    "protocol": {
        "data_source": "Raw STATS19 collision, vehicle, and casualty tables",
        "coverage": "2020-01-01 through 2024-11-30",
        "unit_of_analysis": "one row per casualty in an e-scooter-involved collision",
        "preprocessing": "train-fitted field-specific missing handling, imputation, continuous scaling, SMOTENC, and LightGBM native categorical features on training only",
        "random_benchmark": "20 group-aware random splits matched to the temporal test-group fraction",
        "random_state_first_split": RANDOM_STATE,
        "data_sha256": file_sha256(DATA_PATH),
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "shap": shap.__version__,
        },
    },
    "n_total": int(len(df)),
    "n_collisions": int(df["collision_index"].nunique()),
    "class_distribution": {str(k): int(v) for k, v in df["Class"].value_counts().items()},
    "year_distribution": {str(k): int(v) for k, v in df["year"].value_counts().sort_index().items()},
    "temporal_split": {
        "train_years": "2020-2022",
        "test_years": "2023-2024",
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_train_groups": len(train_groups),
        "n_test_groups": len(test_groups),
        "group_overlap": temporal_overlap,
        "train_class_counts": {str(k): int(v) for k, v in train["Class"].value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in test["Class"].value_counts().items()},
        **temporal_metrics,
    },
    "group_aware_random_benchmark": {
        "representative_split": random_metrics,
        "n_repeats": N_RANDOM_REPEATS,
        "f1_weighted": mean_sd(random_runs, "f1_weighted"),
        "auc_roc": mean_sd(random_runs, "auc_roc"),
        "recall_minority": mean_sd(random_runs, "recall_minority"),
        "f1_per_repeat": [record["f1_weighted"] for record in random_runs],
    },
    "shap_comparison": {
        "temporal_top5": list(temporal_rank.head(5).index),
        "random_top5": list(random_rank.head(5).index),
        "temporal_importance": ranking_dict(temporal_rank),
        "random_importance": ranking_dict(random_rank),
        "random_importance_definition": "feature-wise mean across all 20 group-aware random benchmarks",
        "representative_first_split_importance": ranking_dict(representative_rank),
        "random_benchmark_distribution": {
            "n_repeats": len(random_ranks),
            "spearman_rho": {
                **mean_sd(random_shap_comparisons, "spearman_rho"),
                "values": [record["spearman_rho"] for record in random_shap_comparisons],
            },
            "top5_overlap": {
                **mean_sd(random_shap_comparisons, "top5_overlap"),
                "values": [record["top5_overlap"] for record in random_shap_comparisons],
            },
            "pairwise_random_stability": {
                "n_pairs": len(pairwise_random_comparisons),
                "spearman_rho": {
                    **mean_sd(pairwise_random_comparisons, "spearman_rho"),
                    "values": [record["spearman_rho"] for record in pairwise_random_comparisons],
                },
                "top5_overlap": {
                    **mean_sd(pairwise_random_comparisons, "top5_overlap"),
                    "values": [record["top5_overlap"] for record in pairwise_random_comparisons],
                },
            },
            "top5_selection_frequency": dict(
                sorted(top5_frequency.items(), key=lambda item: (-item[1], item[0]))
            ),
            "feature_importance_mean": ranking_dict(random_rank),
            "feature_importance_sd": {
                feature: round(float(random_importance_frame[feature].std(ddof=1)), 8)
                for feature in FEATURES
            },
            "importance_per_repeat": [ranking_dict(rank) for rank in random_ranks],
        },
        **rank_comparison,
    },
    "numvehicles_descriptive_check": {
        "train_2020_2022": {"one_vehicle": vehicle_rate(train, 1), "two_vehicle": vehicle_rate(train, 2)},
        "test_2023_2024": {"one_vehicle": vehicle_rate(test, 1), "two_vehicle": vehicle_rate(test, 2)},
    },
    "held_out_per_year": per_test_year,
    "interpretation": (
        "The temporal estimate is compared with a size-matched, collision-group-aware random "
        "benchmark. The comparison is descriptive rather than a causal estimate of temporal drift."
    ),
}

RESULT_PATH.parent.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)
RESULT_PATH.write_text(json.dumps(results, indent=2) + "\n")

metrics = ["f1_weighted", "auc_roc", "recall_minority"]
labels = ["Weighted F1", "AUC-ROC", "Serious/fatal-class recall"]
random_means = [results["group_aware_random_benchmark"][metric]["mean"] for metric in metrics]
random_sds = [results["group_aware_random_benchmark"][metric]["sd"] for metric in metrics]
temporal_values = [results["temporal_split"][metric] for metric in metrics]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for axis, label, random_mean, random_sd, temporal_value in zip(
    axes, labels, random_means, random_sds, temporal_values
):
    axis.bar(["Random grouped\nmean (20 splits)", "Temporal\n2023-2024"],
             [random_mean, temporal_value], yerr=[random_sd, 0], color=["#4C72B0", "#DD8452"])
    axis.set_ylabel(label)
    axis.set_ylim(0, max(random_mean + random_sd, temporal_value) * 1.25)
fig.suptitle("Temporal Hold-out vs Size-Matched Group-Aware Random Benchmark")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig_temporal_vs_random.png", dpi=150, bbox_inches="tight")
plt.close()

top10 = temporal_rank.head(10)
fig, axis = plt.subplots(figsize=(8, 6))
x = np.arange(len(top10))
width = 0.35
axis.barh(x - width / 2, top10.values, width, label="Temporal", color="#DD8452")
axis.barh(x + width / 2, [random_rank[f] for f in top10.index], width,
          label="Group-aware random mean (20)", color="#4C72B0")
axis.set_yticks(x, top10.index)
axis.invert_yaxis()
axis.set_xlabel("Mean |SHAP|")
axis.set_title("SHAP Ranking: Temporal vs Group-Aware Random")
axis.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig_shap_temporal_vs_random.png", dpi=150, bbox_inches="tight")
plt.close()

years = list(per_test_year)
fig, axis = plt.subplots(figsize=(7, 4))
axis.plot(years, [per_test_year[y]["f1_weighted"] for y in years], "o-", label="Weighted F1")
axis.plot(years, [per_test_year[y]["auc_roc"] for y in years], "s--", label="AUC-ROC")
axis.set_ylim(0, 1)
axis.set_ylabel("Held-out score")
axis.set_xlabel("Test year")
axis.set_title("Held-Out Performance by Test Year")
axis.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig_per_year_performance.png", dpi=150, bbox_inches="tight")
plt.close()

print(json.dumps({
    "temporal": temporal_metrics,
    "random_mean": {metric: results["group_aware_random_benchmark"][metric] for metric in metrics},
    "shap": results["shap_comparison"],
}, indent=2))
