from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass(frozen=True)
class PriceModelArtifacts:
    preprocess: ColumnTransformer
    model: RandomForestRegressor


@dataclass(frozen=True)
class RecoModelArtifacts:
    preprocess: ColumnTransformer
    model: RandomForestClassifier


def _read_sales_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def _read_reco_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def train_price_model(sales: pd.DataFrame, seed: int = 22357) -> tuple[Pipeline, dict[str, float]]:
    features = [
        "region",
        "sales_channel",
        "category",
        "base_unit_price",
        "discount_pct",
        "marketing_scheme",
        "demand_density",
        "units_sold",
        "unit_price",
    ]
    target = "total_selling_price"

    X = sales[features].copy()
    y = sales[target].astype(float).copy()

    cat = [
        "region",
        "sales_channel",
        "category",
        "marketing_scheme",
        "demand_density",
    ]
    num = [c for c in features if c not in cat]

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
            ("num", "passthrough", num),
        ],
        remainder="drop",
    )

    model = RandomForestRegressor(
        n_estimators=350,
        max_depth=None,
        random_state=seed,
        n_jobs=-1,
    )

    pipe = Pipeline([("preprocess", preprocess), ("model", model)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    mae = float(mean_absolute_error(y_test, pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = float(r2_score(y_test, pred))

    return pipe, {"mae": mae, "rmse": rmse, "r2": r2}


def train_reco_model(reco: pd.DataFrame, seed: int = 22357) -> tuple[Pipeline, dict[str, float]]:
    features = ["age_group", "skin_type", "hair_type", "gender", "problem"]
    target = "recommended_herb"

    X = reco[features].copy()
    y = reco[target].astype(str).copy()

    cat = features
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ],
        remainder="drop",
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    pipe = Pipeline([("preprocess", preprocess), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    acc = float(accuracy_score(y_test, pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, average="weighted", zero_division=0
    )

    return pipe, {
        "accuracy": acc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def save_joblib(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: Path) -> Any:
    return joblib.load(path)


def train_all(raw_dir: Path, models_dir: Path, seed: int = 22357) -> dict[str, dict[str, float]]:
    sales = _read_sales_csv(raw_dir / "sales.csv")
    reco = _read_reco_csv(raw_dir / "recommendations.csv")

    price_pipe, price_metrics = train_price_model(sales, seed=seed)
    reco_pipe, reco_metrics = train_reco_model(reco, seed=seed)

    save_joblib(price_pipe, models_dir / "rf_price_pipeline.joblib")
    save_joblib(reco_pipe, models_dir / "rf_reco_pipeline.joblib")

    return {"price": price_metrics, "reco": reco_metrics}

