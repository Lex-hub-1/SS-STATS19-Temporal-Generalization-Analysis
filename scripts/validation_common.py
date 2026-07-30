"""Shared leakage-safe preprocessing and evaluation helpers."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTENC
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURES = [
    "PedCrossFacilities", "RiderIMD", "NumCasualties", "JourneyPurpose",
    "Longitude", "Latitude", "NumVehicles", "CasualtySex", "CasualtyAge",
    "SiteCondition", "SpeedLimit", "RiderAge", "CasualtyIMD",
    "TypeVehCasualty", "JunctionLoc", "LightCondition", "Month", "DayWeek",
    "RiderSex", "RoadCondition", "DayTime", "ImpactPoint", "Weather",
    "AreaType", "RoleCasualty",
]
CONTINUOUS = ["Longitude", "Latitude", "CasualtyAge", "RiderAge"]
CATEGORICAL = [column for column in FEATURES if column not in CONTINUOUS]
CATEGORICAL_INDICES = [FEATURES.index(column) for column in CATEGORICAL]


@dataclass
class FittedModel:
    model: lgb.LGBMClassifier
    continuous_imputer: SimpleImputer
    categorical_imputer: SimpleImputer
    continuous_scaler: StandardScaler
    categorical_levels: dict

    def transform(self, frame):
        result = frame[FEATURES].copy()
        result[CONTINUOUS] = self.continuous_imputer.transform(result[CONTINUOUS])
        result[CATEGORICAL] = self.categorical_imputer.transform(result[CATEGORICAL])
        result[CONTINUOUS] = self.continuous_scaler.transform(result[CONTINUOUS])
        result[CONTINUOUS] = result[CONTINUOUS].astype(float)
        for column in CATEGORICAL:
            result[column] = pd.Categorical(
                result[column], categories=self.categorical_levels[column]
            )
        return result

    def predict(self, frame):
        return self.model.predict(self.transform(frame))

    def predict_proba(self, frame):
        return self.model.predict_proba(self.transform(frame))


def fit_model(frame, target):
    continuous_imputer = SimpleImputer(strategy="median")
    categorical_imputer = SimpleImputer(strategy="most_frequent")
    clean = frame[FEATURES].copy()
    clean[CONTINUOUS] = continuous_imputer.fit_transform(clean[CONTINUOUS])
    clean[CATEGORICAL] = categorical_imputer.fit_transform(clean[CATEGORICAL])
    continuous_scaler = StandardScaler()
    clean[CONTINUOUS] = continuous_scaler.fit_transform(clean[CONTINUOUS])
    clean = clean.astype(float)
    sampler = SMOTENC(categorical_features=CATEGORICAL_INDICES, random_state=RANDOM_STATE)
    resampled_x, resampled_y = sampler.fit_resample(clean, target)
    resampled_x = pd.DataFrame(resampled_x, columns=FEATURES)
    categorical_levels = {}
    for column in CATEGORICAL:
        categorical_levels[column] = sorted(resampled_x[column].dropna().unique().tolist())
        resampled_x[column] = pd.Categorical(
            resampled_x[column], categories=categorical_levels[column]
        )
    model = lgb.LGBMClassifier(
        subsample=0.8, reg_lambda=5.0, reg_alpha=1.0, num_leaves=8,
        n_estimators=200, min_child_samples=30, max_depth=5,
        learning_rate=0.05, colsample_bytree=0.3,
        random_state=RANDOM_STATE, verbose=-1,
    )
    model.fit(resampled_x, resampled_y, categorical_feature=CATEGORICAL)
    return FittedModel(
        model,
        continuous_imputer,
        categorical_imputer,
        continuous_scaler,
        categorical_levels,
    )


def evaluate(fitted, frame, target):
    prediction = fitted.predict(frame)
    probability_minor = fitted.predict_proba(frame)[:, 0]
    matrix = confusion_matrix(target, prediction, labels=[0, 1])
    minority_true = (np.asarray(target) == 0).astype(int)
    return {
        "n": int(len(target)),
        "class_counts": {str(k): int(v) for k, v in pd.Series(target).value_counts().items()},
        "accuracy": round(float(accuracy_score(target, prediction)), 4),
        "f1_weighted": round(float(f1_score(target, prediction, average="weighted")), 4),
        "auc_roc": round(float(roc_auc_score(minority_true, probability_minor)), 4),
        "recall_minority": round(float(recall_score(target, prediction, pos_label=0)), 4),
        "pr_auc_minority": round(float(average_precision_score(minority_true, probability_minor)), 4),
        "specificity": round(float(recall_score(target, prediction, pos_label=1)), 4),
        "mcc": round(float(matthews_corrcoef(target, prediction)), 4),
        "confusion_matrix": matrix.tolist(),
    }


def shap_ranking(fitted, frame):
    transformed = fitted.transform(frame)
    values = shap.TreeExplainer(fitted.model).shap_values(transformed)
    if isinstance(values, list):
        values = values[1]
    elif np.asarray(values).ndim == 3:
        values = np.asarray(values)[:, :, 1]
    return pd.Series(np.abs(values).mean(axis=0), index=FEATURES).sort_values(ascending=False)


def compare_rankings(first, second):
    first_ranks = first.rank(ascending=False, method="average").reindex(FEATURES)
    second_ranks = second.rank(ascending=False, method="average").reindex(FEATURES)
    rho, p_value = spearmanr(first_ranks, second_ranks)
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_value),
        "top5_overlap": len(set(first.head(5).index) & set(second.head(5).index)),
    }


def ranking_dict(ranking):
    return {feature: round(float(value), 8) for feature, value in ranking.items()}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
