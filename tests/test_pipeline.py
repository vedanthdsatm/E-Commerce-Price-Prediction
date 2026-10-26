"""
tests/test_pipeline.py

Automated tests for machine learning pipeline architecture,
ColumnTransformer compatibility, target log transformations,
and serialization/reloading.
"""

import tempfile
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.train import FEATURES_LIST, TARGET_COL, build_preprocessor, compute_regression_metrics


@pytest.fixture
def synthetic_product_df():
    """Provides a small, controlled fixture of e-commerce products."""
    data = {
        "product_text": [
            "Brand: Apple. Title: Apple iPhone 13 128GB Midnight. Highlights: Super Retina OLED. Specs: Weight: 6.1 oz",
            "Brand: RoadPro. Title: RoadPro Antenna Cable 10ft. Highlights: RG58 Coax Cable. Specs: Weight: 3.2 oz",
            "Brand: Nike. Title: Nike Dri-Fit Running Shorts Men. Highlights: Breathable polyester. Specs: Weight: 5 oz",
            "Brand: Unknown. Title: Generic USB Type-C Charging Cable. Highlights: High speed sync. Specs:",
            "Brand: Sony. Title: Sony WH-1000XM4 Noise Canceling Headphones. Highlights: 30hr battery. Specs: Weight: 8.9 oz",
        ],
        "brand": ["Apple", "RoadPro", "Nike", "Unknown", "Sony"],
        "rating": [4.8, 4.5, 4.2, 3.8, 4.9],
        "weight_oz": [6.1, 3.2, 5.0, np.nan, 8.9],
        "volume_cu_in": [15.2, 125.0, np.nan, np.nan, 45.0],
        "screen_size_inches": [6.1, np.nan, np.nan, np.nan, np.nan],
        "price": [699.99, 12.99, 35.00, 7.99, 348.00],
    }
    return pd.DataFrame(data)


def test_build_preprocessor_and_transform(synthetic_product_df):
    """Verify ColumnTransformer handles multimodal text, brands, and sparse numerical specs."""
    preprocessor = build_preprocessor(max_text_features=100, max_brand_categories=10)
    X = synthetic_product_df[FEATURES_LIST]

    transformed = preprocessor.fit_transform(X)
    assert transformed is not None
    # Check rows match input fixture
    assert transformed.shape[0] == len(synthetic_product_df)
    # Check features expanded
    assert transformed.shape[1] > len(FEATURES_LIST)


def test_pipeline_fit_predict_and_metrics(synthetic_product_df):
    """Verify full end-to-end Pipeline training and metric evaluation on fixture."""
    X = synthetic_product_df[FEATURES_LIST]
    y = synthetic_product_df[TARGET_COL]

    preprocessor = build_preprocessor(max_text_features=100, max_brand_categories=10)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                TransformedTargetRegressor(
                    regressor=Ridge(alpha=1.0),
                    func=np.log1p,
                    inverse_func=np.expm1,
                    check_inverse=False,
                ),
            ),
        ]
    )

    pipeline.fit(X, y)
    preds = pipeline.predict(X)

    assert len(preds) == len(synthetic_product_df)
    assert np.all(preds > 0), "All predicted prices must be strictly positive"

    metrics = compute_regression_metrics(y.to_numpy(), preds)
    assert "mae" in metrics
    assert "rmse" in metrics
    assert "r2" in metrics
    assert "log_r2" in metrics
    assert metrics["mae"] >= 0


def test_model_serialization_and_reloading(synthetic_product_df):
    """Verify pipeline serializes via joblib and reloads with identical predictions."""
    X = synthetic_product_df[FEATURES_LIST]
    y = synthetic_product_df[TARGET_COL]

    preprocessor = build_preprocessor(max_text_features=100, max_brand_categories=10)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                TransformedTargetRegressor(
                    regressor=Ridge(alpha=1.0),
                    func=np.log1p,
                    inverse_func=np.expm1,
                    check_inverse=False,
                ),
            ),
        ]
    )
    pipeline.fit(X, y)
    orig_preds = pipeline.predict(X)

    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=True) as tmp:
        joblib.dump(pipeline, tmp.name)
        reloaded_pipe = joblib.load(tmp.name)
        reloaded_preds = reloaded_pipe.predict(X)
        np.testing.assert_allclose(orig_preds, reloaded_preds, rtol=1e-5)
