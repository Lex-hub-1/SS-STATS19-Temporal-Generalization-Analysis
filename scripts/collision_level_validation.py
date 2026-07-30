#!/usr/bin/env python3
"""Collision-level validation using the true STATS19 collision identifier."""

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
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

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
RESULT_PATH = ROOT / "results" / "collision_level_results.json"
FIGURE_DIR = ROOT / "figures"

df = pd.read_csv(DATA_PATH, dtype={"collision_index": str})
groups = df["collision_index"]
target = df["Class"]

# Leakage-prone row-random baseline, retained specifically to measure its
# collision overlap and contrast it with collision-grouped evaluation.
row_train_idx, row_test_idx = train_test_split(
    np.arange(len(df)), test_size=0.2, stratify=target, random_state=RANDOM_STATE
)
row_train = df.iloc[row_train_idx]
row_test = df.iloc[row_test_idx]
row_overlap_ids = set(row_train["collision_index"]) & set(row_test["collision_index"])
row_overlap_test_records = int(row_test["collision_index"].isin(row_overlap_ids).sum())
row_model = fit_model(row_train[FEATURES], row_train["Class"])
row_metrics = evaluate(row_model, row_test[FEATURES], row_test["Class"])
row_rank = shap_ranking(row_model, row_test[FEATURES])

# The first fold is the reported grouped hold-out. All five folds are retained
# as grouped CV, and every fold is checked for exact collision disjointness.
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
fold_results = []
grouped_model = None
grouped_test = None
grouped_metrics = None
for fold, (train_idx, test_idx) in enumerate(splitter.split(df[FEATURES], target, groups), start=1):
    fold_train = df.iloc[train_idx]
    fold_test = df.iloc[test_idx]
    overlap_ids = set(fold_train["collision_index"]) & set(fold_test["collision_index"])
    if overlap_ids:
        raise RuntimeError(f"Collision overlap in grouped fold {fold}")
    fitted = fit_model(fold_train[FEATURES], fold_train["Class"])
    metrics = evaluate(fitted, fold_test[FEATURES], fold_test["Class"])
    fold_results.append({
        "fold": fold,
        "n_train": int(len(fold_train)),
        "n_test": int(len(fold_test)),
        "n_train_groups": int(fold_train["collision_index"].nunique()),
        "n_test_groups": int(fold_test["collision_index"].nunique()),
        "group_overlap": len(overlap_ids),
        **metrics,
    })
    if fold == 1:
        grouped_model = fitted
        grouped_test = fold_test
        grouped_metrics = fold_results[-1]

grouped_rank = shap_ranking(grouped_model, grouped_test[FEATURES])
rank_comparison = compare_rankings(grouped_rank, row_rank)
f1_scores = np.array([record["f1_weighted"] for record in fold_results])
auc_scores = np.array([record["auc_roc"] for record in fold_results])
recall_scores = np.array([record["recall_minority"] for record in fold_results])

collision_sizes = df.groupby("collision_index").size()
reported_casualties = df.groupby("collision_index")["NumCasualties"].first()
if not collision_sizes.eq(reported_casualties).all():
    raise RuntimeError("Dataset is not one row per reported casualty")
multi_ids = reported_casualties[reported_casualties.gt(1)].index
n_multi_records = int(df["collision_index"].isin(multi_ids).sum())

results = {
    "protocol": {
        "data_source": "Raw STATS19 tables with true collision_index",
        "unit_of_analysis": "one row per casualty",
        "preprocessing": "fold-fitted field-specific missing handling, imputation, continuous scaling, SMOTENC, and LightGBM native categorical features on training only",
        "grouped_holdout": "first fold of shuffled StratifiedGroupKFold",
        "random_state": RANDOM_STATE,
        "data_sha256": file_sha256(DATA_PATH),
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "shap": shap.__version__,
        },
    },
    "n_records": int(len(df)),
    "n_collisions": int(groups.nunique()),
    "n_multi_casualty_collisions": int(len(multi_ids)),
    "n_records_in_multi_casualty": n_multi_records,
    "pct_records_in_multi_casualty": round(100 * n_multi_records / len(df), 1),
    "row_random_split": {
        "n_train": int(len(row_train)),
        "n_test": int(len(row_test)),
        "train_class_counts": {str(k): int(v) for k, v in row_train["Class"].value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in row_test["Class"].value_counts().items()},
        "overlapping_collision_ids": len(row_overlap_ids),
        "test_records_from_overlapping_collisions": row_overlap_test_records,
        **row_metrics,
    },
    "grouped_split": grouped_metrics,
    "stratified_group_kfold_cv": {
        "n_folds": 5,
        "f1_weighted_mean": round(float(f1_scores.mean()), 4),
        "f1_weighted_sd": round(float(f1_scores.std(ddof=1)), 4),
        "auc_roc_mean": round(float(auc_scores.mean()), 4),
        "auc_roc_sd": round(float(auc_scores.std(ddof=1)), 4),
        "recall_minority_mean": round(float(recall_scores.mean()), 4),
        "recall_minority_sd": round(float(recall_scores.std(ddof=1)), 4),
        "folds": fold_results,
    },
    "shap_comparison": {
        "grouped_top5": list(grouped_rank.head(5).index),
        "row_random_top5": list(row_rank.head(5).index),
        "grouped_importance": ranking_dict(grouped_rank),
        "row_random_importance": ranking_dict(row_rank),
        **rank_comparison,
    },
    "interpretation": (
        "The row-random split contains measured collision overlap, whereas every grouped fold "
        "has zero overlap. Performance differences are descriptive and are not treated as proof "
        "that collision leakage has no effect."
    ),
}

RESULT_PATH.parent.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)
RESULT_PATH.write_text(json.dumps(results, indent=2) + "\n")

metrics = ["f1_weighted", "auc_roc", "recall_minority"]
labels = ["Weighted F1", "AUC-ROC", "Serious/fatal-class recall"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for axis, metric, label in zip(axes, metrics, labels):
    values = [row_metrics[metric], grouped_metrics[metric]]
    axis.bar(["Row-random", "Grouped\nzero overlap"], values, color=["#4C72B0", "#DD8452"])
    axis.set_ylabel(label)
    axis.set_ylim(0, max(values) * 1.25)
fig.suptitle("Collision-Level Grouping Validation")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig_collision_level_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

top10 = grouped_rank.head(10)
fig, axis = plt.subplots(figsize=(8, 6))
x = np.arange(len(top10))
width = 0.35
axis.barh(x - width / 2, top10.values, width, label="Grouped", color="#DD8452")
axis.barh(x + width / 2, [row_rank[f] for f in top10.index], width,
          label="Row-random", color="#4C72B0")
axis.set_yticks(x, top10.index)
axis.invert_yaxis()
axis.set_xlabel("Mean |SHAP|")
axis.set_title("SHAP Ranking: Grouped vs Row-Random")
axis.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fig_shap_grouped_vs_random.png", dpi=150, bbox_inches="tight")
plt.close()

print(json.dumps({
    "row_random": results["row_random_split"],
    "grouped": results["grouped_split"],
    "grouped_cv": results["stratified_group_kfold_cv"],
    "shap": results["shap_comparison"],
}, indent=2))
