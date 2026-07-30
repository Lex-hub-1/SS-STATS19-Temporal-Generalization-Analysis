#!/usr/bin/env python3
"""Assert dataset, split, metric, and SHAP-result invariants."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from build_dataset import (
    MISSING_SENTINELS,
    PED_CROSS_ALLOWED,
    physical_crossing_facility,
    read_yearly,
    type_of_casualty_vehicle,
)
from validation_common import FEATURES, RANDOM_STATE, file_sha256

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "stats19_escooter_temporal.csv"
TEMPORAL_PATH = ROOT / "results" / "temporal_validation_results.json"
COLLISION_PATH = ROOT / "results" / "collision_level_results.json"
BUILD_AUDIT_PATH = ROOT / "results" / "dataset_build_audit.json"

df = pd.read_csv(DATA_PATH, dtype={"collision_index": str})
temporal = json.loads(TEMPORAL_PATH.read_text())
collision = json.loads(COLLISION_PATH.read_text())
build_audit = json.loads(BUILD_AUDIT_PATH.read_text())
data_hash = file_sha256(DATA_PATH)

assert not df.duplicated(["collision_index", "casualty_reference"]).any()
assert len(df) == 6121
assert df["collision_index"].nunique() == 5752
assert df.groupby("collision_index").size().eq(
    df.groupby("collision_index")["NumCasualties"].first()
).all()
assert list(df.columns[:len(FEATURES)]) == FEATURES
assert build_audit["n_records"] == len(df)
assert build_audit["n_collisions"] == df["collision_index"].nunique()
assert temporal["protocol"]["data_sha256"] == data_hash
assert collision["protocol"]["data_sha256"] == data_hash

# Field domains and field-specific missing rules.
categorical_domains = {
    "PedCrossFacilities": PED_CROSS_ALLOWED,
    "RiderIMD": set(range(1, 11)),
    "JourneyPurpose": {1, 2, 6, 7, 9},
    "CasualtySex": {1, 2, 9},
    "SiteCondition": {0, 1, 2, 3, 4, 5, 6, 7, 9},
    "SpeedLimit": {20, 30, 40, 50, 60, 70},
    "CasualtyIMD": set(range(1, 11)),
    "TypeVehCasualty": {0, 1, 2, 3, 4, 5, 8, 9, 11, 19, 22, 23, 90, 97},
    "JunctionLoc": set(range(10)),
    "LightCondition": {1, 4, 5, 6, 7},
    "Month": set(range(1, 13)),
    "DayWeek": set(range(1, 8)),
    "RiderSex": {1, 2, 3},
    "RoadCondition": {1, 2, 3, 4, 5, 9},
    "DayTime": set(range(4)),
    "ImpactPoint": {0, 1, 2, 3, 4, 9},
    "Weather": set(range(1, 10)),
    "AreaType": {1, 2, 3},
    "RoleCasualty": {1, 2, 3},
}
for feature, allowed in categorical_domains.items():
    observed = set(df[feature].dropna().astype(int).unique())
    assert observed <= allowed, f"Unexpected {feature} domain: {observed - allowed}"
for feature, sentinels in MISSING_SENTINELS.items():
    assert not df[feature].isin(sentinels).any(), f"Unconverted sentinel in {feature}"
assert df["NumCasualties"].between(1, 99).all()
assert df["NumVehicles"].between(1, 99).all()
assert df["CasualtyAge"].dropna().between(0, 120).all()
assert df["RiderAge"].dropna().between(0, 120).all()
assert df["Longitude"].dropna().between(-9, 3).all()
assert df["Latitude"].dropna().between(49, 61).all()

# Recompute the three critical mappings from raw official tables.
raw_casualties = read_yearly("casualty")
raw_collisions = read_yearly("collision")
raw_vehicles = read_yearly("vehicle")
keys = df[["collision_index", "casualty_reference"]].copy()
mapped = keys.merge(
    raw_casualties.drop(columns=["source_year"]),
    on=["collision_index", "casualty_reference"],
    how="left",
    validate="one_to_one",
)
mapped = mapped.merge(
    raw_collisions.drop(columns=["source_year"]),
    on="collision_index",
    how="left",
    validate="many_to_one",
    suffixes=("", "_collision"),
)
exact_keys = raw_vehicles.loc[
    raw_vehicles["escooter_flag"].eq(1), ["collision_index", "vehicle_reference"]
].drop_duplicates()
mapped = mapped.merge(
    exact_keys.assign(exact_vehicle_match=True),
    on=["collision_index", "vehicle_reference"],
    how="left",
    validate="many_to_one",
)
expected_site = mapped["special_conditions_at_site"].replace(-1, np.nan)
expected_crossing = physical_crossing_facility(mapped)
expected_type = type_of_casualty_vehicle(mapped).replace(-1, np.nan)
pd.testing.assert_series_equal(
    df["SiteCondition"].reset_index(drop=True), expected_site.reset_index(drop=True),
    check_names=False, check_dtype=False,
)
pd.testing.assert_series_equal(
    df["PedCrossFacilities"].reset_index(drop=True), expected_crossing.reset_index(drop=True),
    check_names=False, check_dtype=False,
)
pd.testing.assert_series_equal(
    df["TypeVehCasualty"].reset_index(drop=True), expected_type.reset_index(drop=True),
    check_names=False, check_dtype=False,
)
exact_occupants = mapped["exact_vehicle_match"].fillna(False) & mapped["casualty_class"].isin([1, 2])
assert df.loc[exact_occupants, "TypeVehCasualty"].eq(90).all()

train = df[df["year"].le(2022)]
test = df[df["year"].ge(2023)]
assert not (set(train["collision_index"]) & set(test["collision_index"]))
assert temporal["temporal_split"]["n_train"] == len(train)
assert temporal["temporal_split"]["n_test"] == len(test)
assert temporal["temporal_split"]["group_overlap"] == 0

row_train_idx, row_test_idx = train_test_split(
    np.arange(len(df)), test_size=0.2, stratify=df["Class"], random_state=RANDOM_STATE
)
row_train = df.iloc[row_train_idx]
row_test = df.iloc[row_test_idx]
overlap = set(row_train["collision_index"]) & set(row_test["collision_index"])
assert collision["row_random_split"]["overlapping_collision_ids"] == len(overlap)
assert collision["row_random_split"]["test_records_from_overlapping_collisions"] == int(
    row_test["collision_index"].isin(overlap).sum()
)
assert all(fold["group_overlap"] == 0 for fold in collision["stratified_group_kfold_cv"]["folds"])


def audit_metric_block(block):
    matrix = np.asarray(block["confusion_matrix"])
    assert matrix.shape == (2, 2)
    assert int(matrix.sum()) == block["n"]
    accuracy = (matrix[0, 0] + matrix[1, 1]) / matrix.sum()
    recall_minority = matrix[0, 0] / matrix[0].sum()
    specificity = matrix[1, 1] / matrix[1].sum()
    assert abs(accuracy - block["accuracy"]) < 5e-5
    assert abs(recall_minority - block["recall_minority"]) < 5e-5
    assert abs(specificity - block["specificity"]) < 5e-5


audit_metric_block(temporal["temporal_split"])
audit_metric_block(collision["row_random_split"])
for fold in collision["stratified_group_kfold_cv"]["folds"]:
    audit_metric_block(fold)


def audit_shap(block, first_key, second_key, first_top, second_top):
    first = pd.Series(block[first_key]).reindex(FEATURES)
    second = pd.Series(block[second_key]).reindex(FEATURES)
    first_order = list(first.sort_values(ascending=False).head(5).index)
    second_order = list(second.sort_values(ascending=False).head(5).index)
    assert first_order == block[first_top]
    assert second_order == block[second_top]
    rho, _ = spearmanr(first.rank(ascending=False), second.rank(ascending=False))
    assert abs(float(rho) - block["spearman_rho"]) < 5e-5
    assert len(set(first_order) & set(second_order)) == block["top5_overlap"]


audit_shap(
    temporal["shap_comparison"], "temporal_importance", "random_importance",
    "temporal_top5", "random_top5",
)
audit_shap(
    collision["shap_comparison"], "grouped_importance", "row_random_importance",
    "grouped_top5", "row_random_top5",
)

distribution = temporal["shap_comparison"]["random_benchmark_distribution"]
assert distribution["n_repeats"] == 20
assert len(distribution["importance_per_repeat"]) == 20
assert len(distribution["spearman_rho"]["values"]) == 20
assert len(distribution["top5_overlap"]["values"]) == 20
pairwise = distribution["pairwise_random_stability"]
assert pairwise["n_pairs"] == 190
assert len(pairwise["spearman_rho"]["values"]) == 190
assert len(pairwise["top5_overlap"]["values"]) == 190
temporal_importance = pd.Series(temporal["shap_comparison"]["temporal_importance"]).reindex(FEATURES)
random_importances = [
    pd.Series(importance).reindex(FEATURES)
    for importance in distribution["importance_per_repeat"]
]
for repeat, random_importance in enumerate(random_importances):
    comparison_rho, _ = spearmanr(
        temporal_importance.rank(ascending=False), random_importance.rank(ascending=False)
    )
    overlap = len(
        set(temporal_importance.nlargest(5).index) & set(random_importance.nlargest(5).index)
    )
    assert abs(float(comparison_rho) - distribution["spearman_rho"]["values"][repeat]) < 5e-5
    assert overlap == distribution["top5_overlap"]["values"][repeat]
pair_index = 0
for first in range(20):
    for second in range(first + 1, 20):
        rho, _ = spearmanr(
            random_importances[first].rank(ascending=False),
            random_importances[second].rank(ascending=False),
        )
        overlap = len(
            set(random_importances[first].nlargest(5).index)
            & set(random_importances[second].nlargest(5).index)
        )
        assert abs(float(rho) - pairwise["spearman_rho"]["values"][pair_index]) < 5e-5
        assert overlap == pairwise["top5_overlap"]["values"][pair_index]
        pair_index += 1

print(
    "Audit passed: raw mappings, field domains, casualty uniqueness, split "
    "disjointness, selected confusion-matrix arithmetic, analysis-CSV hash, "
    "and invariants of all 20 archived random-benchmark SHAP rankings."
)
