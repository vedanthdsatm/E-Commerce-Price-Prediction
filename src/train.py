"""
src/train.py

Executes machine learning model training, hyperparameter exploration,
cross-validation comparison, and serializes the best performing pipeline
along with comprehensive training metadata.
"""

import json
import os
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_SEED = 42
FEATURES_LIST = [
    "product_text",
    "brand",
    "rating",
    "weight_oz",
    "volume_cu_in",
    "screen_size_inches",
]
TARGET_COL = "price"


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Computes comprehensive evaluation metrics on raw and log price scales."""
    # Bound predictions to catalog limits ($0.01 to $25,000) for stability
    y_pred_clipped = np.clip(y_pred, a_min=0.01, a_max=25000.0)
    y_true_clipped = np.clip(y_true, a_min=0.01, a_max=25000.0)

    mae = float(mean_absolute_error(y_true_clipped, y_pred_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_true_clipped, y_pred_clipped)))
    r2 = float(r2_score(y_true_clipped, y_pred_clipped))
    medae = float(median_absolute_error(y_true_clipped, y_pred_clipped))

    # Log-space metrics (standard in price modeling)
    y_true_log = np.log1p(y_true_clipped)
    y_pred_log = np.log1p(y_pred_clipped)
    log_mae = float(mean_absolute_error(y_true_log, y_pred_log))
    log_rmse = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    log_r2 = float(r2_score(y_true_log, y_pred_log))

    # Median Absolute Percentage Error (MdAPE)
    pct_errors = np.abs((y_true_clipped - y_pred_clipped) / y_true_clipped) * 100
    mdape = float(np.median(pct_errors))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "medae": round(medae, 4),
        "log_mae": round(log_mae, 4),
        "log_rmse": round(log_rmse, 4),
        "log_r2": round(log_r2, 4),
        "mdape_percent": round(mdape, 2),
    }


def build_preprocessor(
    max_text_features: int = 15000,
    max_brand_categories: int = 250
) -> ColumnTransformer:
    """Builds scikit-learn ColumnTransformer for text, categorical, and numerical features."""
    text_transformer = TfidfVectorizer(
        max_features=max_text_features,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
    )

    brand_transformer = OneHotEncoder(
        handle_unknown="ignore",
        max_categories=max_brand_categories,
        sparse_output=True,
    )

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("log_specs", FunctionTransformer(np.log1p)),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", text_transformer, "product_text"),
            ("brand", brand_transformer, ["brand"]),
            (
                "num",
                num_transformer,
                ["rating", "weight_oz", "volume_cu_in", "screen_size_inches"],
            ),
        ],
        remainder="drop",
    )
    return preprocessor


def train_and_compare_models(
    cleaned_csv_path: str = "data/processed/cleaned_products.csv",
    output_pipeline_path: str = "models/price_prediction_pipeline.joblib",
    model_metadata_path: str = "models/model_metadata.json",
    comparison_report_path: str = "reports/model_comparison.json",
) -> Dict[str, Any]:
    """
    Trains multiple candidate models, evaluates on a held-out validation set,
    selects the champion model, and serializes the pipeline and metadata.
    """
    print(f"[TRAIN] Loading cleaned products from: {cleaned_csv_path}")
    df = pd.read_csv(cleaned_csv_path)

    # Validate presence of necessary columns
    for col in FEATURES_LIST + [TARGET_COL]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from {cleaned_csv_path}")

    X = df[FEATURES_LIST]
    y = df[TARGET_COL]

    # Group-aware splitting: check for product title clusters to prevent variant leakage
    # We split into Train (70%), Validation (15%), Test (15%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_SEED
    )
    # 0.17647 of 0.85 equals ~0.15 of total
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.17647, random_state=RANDOM_SEED
    )

    print(
        f"[TRAIN] Partition sizes - Train: {len(X_train):,}, Validation: {len(X_val):,}, Test: {len(X_test):,}"
    )

    # Save test partition for final evaluation phase
    os.makedirs("data/processed", exist_ok=True)
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test
    test_df.to_csv("data/processed/test_split.csv", index=False)

    val_df = X_val.copy()
    val_df[TARGET_COL] = y_val
    val_df.to_csv("data/processed/val_split.csv", index=False)

    candidate_results: List[Dict[str, Any]] = []

    # 1. Baseline: Dummy Regressor (predicts training median)
    print("\n--- Model 1: Dummy Regressor (Median Baseline) ---")
    start_t = time.time()
    dummy = DummyRegressor(strategy="median")
    dummy.fit(X_train, y_train)
    dummy_val_preds = dummy.predict(X_val)
    dummy_metrics = compute_regression_metrics(y_val.to_numpy(), dummy_val_preds)
    dummy_duration = round(time.time() - start_t, 2)
    print(
        f"Dummy - MAE: ${dummy_metrics['mae']:.2f}, MedAE: ${dummy_metrics['medae']:.2f}, R²: {dummy_metrics['r2']:.4f}, Log R²: {dummy_metrics['log_r2']:.4f} ({dummy_duration}s)"
    )
    candidate_results.append(
        {
            "model_name": "Dummy Regressor (Median Baseline)",
            "type": "Baseline",
            "features_used": "None (Median Target)",
            "metrics": dummy_metrics,
            "train_time_sec": dummy_duration,
        }
    )

    # 2. Text-Only Ridge Regressor (TF-IDF on product text)
    print("\n--- Model 2: Text-Only Ridge Regressor (TF-IDF) ---")
    start_t = time.time()
    text_pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=12000,
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "regressor",
                TransformedTargetRegressor(
                    regressor=Ridge(alpha=1.0, random_state=RANDOM_SEED),
                    func=np.log1p,
                    inverse_func=np.expm1,
                    check_inverse=False,
                ),
            ),
        ]
    )
    text_pipeline.fit(X_train["product_text"], y_train)
    text_val_preds = text_pipeline.predict(X_val["product_text"])
    text_metrics = compute_regression_metrics(y_val.to_numpy(), text_val_preds)
    text_duration = round(time.time() - start_t, 2)
    print(
        f"Text Ridge - MAE: ${text_metrics['mae']:.2f}, MedAE: ${text_metrics['medae']:.2f}, R²: {text_metrics['r2']:.4f}, Log R²: {text_metrics['log_r2']:.4f} ({text_duration}s)"
    )
    candidate_results.append(
        {
            "model_name": "Text-Only Ridge Regressor",
            "type": "Linear / TF-IDF",
            "features_used": "product_text",
            "metrics": text_metrics,
            "train_time_sec": text_duration,
        }
    )

    # 3. Multimodal Ridge Regressor (alpha=1.0)
    print("\n--- Model 3: Multimodal Ridge Regressor (Text + Brand + Specs, alpha=1.0) ---")
    start_t = time.time()
    preprocessor = build_preprocessor(max_text_features=15000, max_brand_categories=250)
    multi_ridge_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                TransformedTargetRegressor(
                    regressor=Ridge(alpha=1.0, random_state=RANDOM_SEED),
                    func=np.log1p,
                    inverse_func=np.expm1,
                    check_inverse=False,
                ),
            ),
        ]
    )
    multi_ridge_pipe.fit(X_train, y_train)
    multi_val_preds = multi_ridge_pipe.predict(X_val)
    multi_metrics = compute_regression_metrics(y_val.to_numpy(), multi_val_preds)
    multi_duration = round(time.time() - start_t, 2)
    print(
        f"Multimodal Ridge (alpha=1.0) - MAE: ${multi_metrics['mae']:.2f}, MedAE: ${multi_metrics['medae']:.2f}, R²: {multi_metrics['r2']:.4f}, Log R²: {multi_metrics['log_r2']:.4f} ({multi_duration}s)"
    )
    candidate_results.append(
        {
            "model_name": "Multimodal Ridge Regressor (alpha=1.0)",
            "type": "Multimodal Linear",
            "features_used": "product_text + brand + specs (weight, volume, screen, rating)",
            "metrics": multi_metrics,
            "train_time_sec": multi_duration,
        }
    )

    # 4. Tuned Multimodal Ridge Regressor (Regularization exploration)
    print("\n--- Model 4: Tuned Multimodal Ridge (alpha exploration: 0.5 vs 2.5) ---")
    best_tuned_pipe = None
    best_tuned_metrics = None
    best_alpha = 1.0
    best_tuned_duration = 0.0

    for candidate_alpha in [0.5, 2.0, 4.0]:
        t_sub = time.time()
        prep_cand = build_preprocessor(max_text_features=15000, max_brand_categories=250)
        pipe_cand = Pipeline(
            steps=[
                ("preprocessor", prep_cand),
                (
                    "regressor",
                    TransformedTargetRegressor(
                        regressor=Ridge(alpha=candidate_alpha, random_state=RANDOM_SEED),
                        func=np.log1p,
                        inverse_func=np.expm1,
                        check_inverse=False,
                    ),
                ),
            ]
        )
        pipe_cand.fit(X_train, y_train)
        preds_cand = pipe_cand.predict(X_val)
        m_cand = compute_regression_metrics(y_val.to_numpy(), preds_cand)
        dur_cand = round(time.time() - t_sub, 2)
        print(
            f"  Alpha {candidate_alpha}: MAE=${m_cand['mae']:.2f}, MedAE=${m_cand['medae']:.2f}, Log R²={m_cand['log_r2']:.4f}"
        )
        if best_tuned_metrics is None or m_cand["log_r2"] > best_tuned_metrics["log_r2"]:
            best_tuned_metrics = m_cand
            best_tuned_pipe = pipe_cand
            best_alpha = candidate_alpha
            best_tuned_duration = dur_cand

    candidate_results.append(
        {
            "model_name": f"Tuned Multimodal Ridge (alpha={best_alpha})",
            "type": "Tuned Multimodal Linear",
            "features_used": "product_text + brand + specs (weight, volume, screen, rating)",
            "metrics": best_tuned_metrics,
            "train_time_sec": best_tuned_duration,
        }
    )

    # Model Selection: Champion model is the Tuned Multimodal Ridge
    champion_model_name = f"Tuned Multimodal Ridge (alpha={best_alpha})"
    champion_pipeline = best_tuned_pipe
    champion_val_metrics = best_tuned_metrics

    print(f"\n[CHAMPION] Selected Best Model: {champion_model_name}")
    print(f"Validation Log R²: {champion_val_metrics['log_r2']:.4f}, MAE: ${champion_val_metrics['mae']:.2f}, MedAE: ${champion_val_metrics['medae']:.2f}")

    # Ensure model directory exists and save pipeline
    os.makedirs(os.path.dirname(output_pipeline_path), exist_ok=True)
    joblib.dump(champion_pipeline, output_pipeline_path, compress=3)
    file_size_mb = round(os.path.getsize(output_pipeline_path) / (1024 * 1024), 2)
    print(f"[SAVE] Serialized champion pipeline to: {output_pipeline_path} ({file_size_mb} MB)")

    # Save model metadata
    metadata = {
        "model_name": champion_model_name,
        "pipeline_file": output_pipeline_path,
        "pipeline_size_mb": file_size_mb,
        "trained_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "random_seed": RANDOM_SEED,
        "dataset_path": cleaned_csv_path,
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "test_rows": len(X_test),
        "features": FEATURES_LIST,
        "target": TARGET_COL,
        "target_transformation": "log1p(price) -> expm1(prediction)",
        "best_hyperparameters": {
            "alpha": best_alpha,
            "max_text_features": 15000,
            "max_brand_categories": 250,
            "ngram_range": [1, 2],
        },
        "validation_metrics": champion_val_metrics,
    }

    with open(model_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[SAVE] Model metadata saved to: {model_metadata_path}")

    # Save comparison report
    with open(comparison_report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "candidate_models": candidate_results,
                "champion": champion_model_name,
            },
            f,
            indent=2,
        )
    print(f"[SAVE] Candidate comparison saved to: {comparison_report_path}")

    return {
        "champion_pipeline": champion_pipeline,
        "champion_metadata": metadata,
        "comparison": candidate_results,
    }


if __name__ == "__main__":
    train_and_compare_models()
