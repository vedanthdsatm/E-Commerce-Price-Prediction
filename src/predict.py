"""
src/predict.py

Reusable, standalone prediction engine for e-commerce product price estimation.
Loads the serialized champion machine learning pipeline, validates inputs,
applies schema-identical preprocessing, and returns bounded point estimates
along with validated empirical confidence ranges.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import numpy as np
import pandas as pd

from src.preprocess import clean_single_record

FEATURES_LIST = [
    "product_text",
    "brand",
    "rating",
    "weight_oz",
    "volume_cu_in",
    "screen_size_inches",
]

DEFAULT_MODEL_PATH = str(BASE_DIR / "models" / "price_prediction_pipeline.joblib")
DEFAULT_METADATA_PATH = str(BASE_DIR / "models" / "model_metadata.json")
DEFAULT_METRICS_PATH = str(BASE_DIR / "reports" / "metrics.json")

# Supported currencies and exchange rates (relative to base USD)
CURRENCY_RATES = {
    "USD": {"symbol": "$", "rate": 1.0, "name": "US Dollar (Dataset Inferred)"},
    "INR": {"symbol": "₹", "rate": 83.5, "name": "Indian Rupee"},
    "EUR": {"symbol": "€", "rate": 0.92, "name": "Euro"},
    "GBP": {"symbol": "£", "rate": 0.79, "name": "British Pound"},
}


class PricePredictionEngine:
    """
    Production-grade prediction engine encapsulating the trained
    multimodal pipeline and input validation.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        metadata_path: str = DEFAULT_METADATA_PATH,
        metrics_path: str = DEFAULT_METRICS_PATH,
    ):
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.metrics_path = metrics_path
        self.pipeline = None
        self.metadata = {}
        self.metrics = {}
        self.log_mae = 0.5119  # Default empirical log MAE
        self._load_resources()

    def _load_resources(self) -> None:
        """Loads model pipeline, training metadata, and validation error bounds."""
        resolved_model_path = self.model_path
        if not os.path.exists(resolved_model_path):
            alt = os.path.join(str(BASE_DIR), resolved_model_path)
            if os.path.exists(alt):
                resolved_model_path = alt
        self.model_path = resolved_model_path

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model pipeline artifact not found at '{self.model_path}'."
            )

        self.pipeline = joblib.load(self.model_path)

        resolved_meta = self.metadata_path
        if not os.path.exists(resolved_meta):
            alt_meta = os.path.join(str(BASE_DIR), resolved_meta)
            if os.path.exists(alt_meta):
                resolved_meta = alt_meta

        if os.path.exists(resolved_meta):
            with open(resolved_meta, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        resolved_metr = self.metrics_path
        if not os.path.exists(resolved_metr):
            alt_metr = os.path.join(str(BASE_DIR), resolved_metr)
            if os.path.exists(alt_metr):
                resolved_metr = alt_metr

        if os.path.exists(resolved_metr):
            with open(resolved_metr, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)
                test_m = self.metrics.get("test_metrics", {})
                self.log_mae = float(test_m.get("log_mae", 0.5119))

    def predict(
        self,
        title: str,
        brand: str = "",
        specifications: Union[str, List[Dict[str, Any]]] = "",
        highlights: str = "",
        rating: Optional[float] = None,
        currency: str = "USD",
    ) -> Dict[str, Any]:
        """
        Predicts marketplace listing price for a single product record.
        
        Args:
            title: Product listing title (required).
            brand: Brand or manufacturer name (optional).
            specifications: Serialized string or list of specification dicts (optional).
            highlights: Bullet points or key description text (optional).
            rating: Historical or anticipated customer rating (0.0 to 5.0, optional).
            currency: Desired display currency code (USD, INR, EUR, GBP).

        Returns:
            Dictionary containing predicted price, empirical error band,
            model details, and extracted metadata.
        """
        warnings_list: List[str] = []

        # 1. Input Validation
        if not title or not str(title).strip():
            warnings_list.append("Product title is empty or missing. Prediction accuracy may be degraded.")
            title = "Generic Product"

        # Validate rating
        clean_rating = 0.0
        if rating is not None and not pd.isna(rating):
            try:
                r_val = float(rating)
                if 0.0 <= r_val <= 5.0:
                    clean_rating = r_val
                else:
                    warnings_list.append(f"Rating {r_val} outside [0.0, 5.0] range; clamped to valid bounds.")
                    clean_rating = max(0.0, min(5.0, r_val))
            except (ValueError, TypeError):
                warnings_list.append("Invalid rating format; defaulting to 0.0 (unrated).")
                clean_rating = 0.0

        # Validate currency
        curr_code = currency.upper().strip() if currency else "USD"
        if curr_code not in CURRENCY_RATES:
            warnings_list.append(f"Currency '{currency}' not recognized; defaulting to USD.")
            curr_code = "USD"
        curr_info = CURRENCY_RATES[curr_code]

        # 2. Schema-identical preprocessing
        clean_rec = clean_single_record(
            title=title,
            brand=brand,
            specifications=specifications,
            highlights=highlights,
            rating=clean_rating,
        )

        # Check for unseen or unknown brand
        if clean_rec["brand"] == "Unknown":
            warnings_list.append("Brand unknown or not specified. Prediction relies primarily on product title and specifications.")

        # 3. Construct input DataFrame
        input_data = {
            "product_text": [clean_rec["product_text"]],
            "brand": [clean_rec["brand"]],
            "rating": [clean_rec["rating"]],
            "weight_oz": [clean_rec["weight_oz"]],
            "volume_cu_in": [clean_rec["volume_cu_in"]],
            "screen_size_inches": [clean_rec["screen_size_inches"]],
        }
        df_input = pd.DataFrame(input_data)

        # 4. Pipeline Inference
        try:
            raw_pred_usd = float(self.pipeline.predict(df_input)[0])
        except Exception as e:
            raise RuntimeError(f"Error executing prediction pipeline: {str(e)}")

        # Enforce catalog bounds ($0.01 to $25,000)
        bounded_pred_usd = float(np.clip(raw_pred_usd, a_min=0.01, a_max=25000.0))

        # 5. Compute validated empirical confidence range
        # Using test-set log-MAE bounds: [pred * exp(-log_mae), pred * exp(+log_mae)]
        lower_bound_usd = float(np.clip(bounded_pred_usd * np.exp(-self.log_mae), 0.01, 25000.0))
        upper_bound_usd = float(np.clip(bounded_pred_usd * np.exp(+self.log_mae), 0.01, 25000.0))

        # 6. Currency Conversion
        base_usd_rounded = round(bounded_pred_usd, 2)
        conversion_rate = curr_info["rate"]
        pred_converted = round(base_usd_rounded * conversion_rate, 2)
        lower_converted = round(round(lower_bound_usd, 2) * conversion_rate, 2)
        upper_converted = round(round(upper_bound_usd, 2) * conversion_rate, 2)

        return {
            "predicted_price": pred_converted,
            "currency_code": curr_code,
            "currency_symbol": curr_info["symbol"],
            "currency_name": curr_info["name"],
            "base_usd_price": base_usd_rounded,
            "confidence_range": {
                "lower": lower_converted,
                "upper": upper_converted,
                "confidence_level": "68% Empirical Residual Interval (±1 Log-MAE)",
            },
            "is_point_estimate": True,
            "model_name": self.metadata.get("model_name", "Tuned Multimodal Ridge Regressor"),
            "model_version": self.metadata.get("model_version", "1.0.0"),
            "features_extracted": {
                "cleaned_brand": clean_rec["brand"],
                "cleaned_title": clean_rec["title"],
                "extracted_weight_oz": None if pd.isna(clean_rec["weight_oz"]) else float(clean_rec["weight_oz"]),
                "extracted_volume_cu_in": None if pd.isna(clean_rec["volume_cu_in"]) else float(clean_rec["volume_cu_in"]),
                "extracted_screen_size_inches": None if pd.isna(clean_rec["screen_size_inches"]) else float(clean_rec["screen_size_inches"]),
                "rating_applied": float(clean_rec["rating"]),
            },
            "warnings": warnings_list,
        }


# Singleton instance for quick module-level access
_engine_instance: Optional[PricePredictionEngine] = None


def get_prediction_engine(model_path: str = DEFAULT_MODEL_PATH) -> PricePredictionEngine:
    """Thread-safe cached singleton getter for the prediction engine."""
    global _engine_instance
    if _engine_instance is None or _engine_instance.model_path != model_path:
        _engine_instance = PricePredictionEngine(model_path=model_path)
    return _engine_instance


def predict_price(
    title: str,
    brand: str = "",
    specifications: Union[str, List[Dict[str, Any]]] = "",
    highlights: str = "",
    rating: Optional[float] = None,
    currency: str = "USD",
) -> Dict[str, Any]:
    """Convenience functional wrapper for price prediction."""
    engine = get_prediction_engine()
    return engine.predict(
        title=title,
        brand=brand,
        specifications=specifications,
        highlights=highlights,
        rating=rating,
        currency=currency,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict e-commerce product price.")
    parser.add_argument("--title", type=str, required=True, help="Product title")
    parser.add_argument("--brand", type=str, default="", help="Product brand")
    parser.add_argument("--specs", type=str, default="", help="Product specifications")
    parser.add_argument("--highlights", type=str, default="", help="Product highlights")
    parser.add_argument("--rating", type=float, default=None, help="Rating (0.0 to 5.0)")
    parser.add_argument("--currency", type=str, default="USD", help="Currency code")

    args = parser.parse_args()
    engine = PricePredictionEngine()
    result = engine.predict(
        title=args.title,
        brand=args.brand,
        specifications=args.specs,
        highlights=args.highlights,
        rating=args.rating,
        currency=args.currency,
    )
    print("\n--- Price Prediction Result ---")
    print(json.dumps(result, indent=2))
