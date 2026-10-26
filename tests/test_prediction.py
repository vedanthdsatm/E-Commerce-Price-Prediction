"""
tests/test_prediction.py

Automated tests for PricePredictionEngine: input validation,
unseen brand generalization, currency conversions, and boundary checks.
"""

import math
import numpy as np
import pytest

from src.predict import PricePredictionEngine, get_prediction_engine, predict_price


@pytest.fixture(scope="module")
def prediction_engine():
    """Initializes a shared prediction engine for module tests."""
    return get_prediction_engine()


def test_prediction_known_product(prediction_engine):
    """Verify prediction on a standard e-commerce automotive cable."""
    result = prediction_engine.predict(
        title="RoadPro RP-100C 10' AM/FM Antenna Coaxial Cable",
        brand="RoadPro",
        specifications="[{'Brand': 'RoadPro'}, {'Item Weight': '3.2 ounces'}, {'Dimensions': '5 x 5 x 5 inches'}]",
        highlights="RG-58A/U Coax Cable with PL-259 to Motorola Plug\n10' AM/FM antenna coaxial cable\nBlack",
        rating=4.7,
        currency="USD",
    )

    assert "predicted_price" in result
    assert result["predicted_price"] > 0
    assert result["currency_code"] == "USD"
    assert result["currency_symbol"] == "$"
    assert result["confidence_range"]["lower"] <= result["predicted_price"] <= result["confidence_range"]["upper"]
    assert result["is_point_estimate"] is True


def test_prediction_unseen_brand(prediction_engine):
    """Verify engine handles unfamiliar brands without failing."""
    result = prediction_engine.predict(
        title="QuantumDrive Ultra Fast External SSD 2TB USB 3.2",
        brand="BrandNeverSeenBeforeInHistory123",
        specifications="[{'Capacity': '2TB'}, {'Weight': '1.8 ounces'}]",
        highlights="Read speeds up to 1050 MB/s\nCompact aluminum unibody enclosure",
        rating=4.9,
    )

    assert result["predicted_price"] > 0
    assert not math.isnan(result["predicted_price"])
    assert not math.isinf(result["predicted_price"])


def test_prediction_missing_optional_fields(prediction_engine):
    """Verify engine works when only title is provided."""
    result = prediction_engine.predict(
        title="Generic Microfiber Cleaning Cloth 6-Pack",
        brand="",
        specifications="",
        highlights="",
        rating=None,
    )

    assert result["predicted_price"] > 0
    assert result["features_extracted"]["cleaned_brand"] == "Unknown"
    assert result["features_extracted"]["rating_applied"] == 0.0


def test_prediction_invalid_inputs(prediction_engine):
    """Verify engine handles negative ratings or out-of-bounds ratings gracefully."""
    # Negative rating clamped
    res_neg = prediction_engine.predict(
        title="Test Product With Negative Rating",
        rating=-3.5,
    )
    assert res_neg["features_extracted"]["rating_applied"] == 0.0
    assert any("clamped" in w.lower() for w in res_neg["warnings"])

    # Over 5.0 rating clamped
    res_high = prediction_engine.predict(
        title="Test Product With 10.0 Rating",
        rating=10.0,
    )
    assert res_high["features_extracted"]["rating_applied"] == 5.0

    # Empty title handled
    res_empty = prediction_engine.predict(title="")
    assert res_empty["predicted_price"] > 0
    assert any("empty" in w.lower() for w in res_empty["warnings"])


def test_prediction_prevention_of_negative_outputs(prediction_engine):
    """Verify predicted prices are strictly non-negative and finite."""
    result = prediction_engine.predict(
        title="Penny Candy Single Piece Sample",
        brand="BudgetCo",
        rating=1.0,
    )
    assert result["predicted_price"] >= 0.01
    assert result["confidence_range"]["lower"] >= 0.01


def test_prediction_currency_conversions(prediction_engine):
    """Verify currency conversion applies exchange rates and appropriate symbols."""
    title = "Sony Wireless Bluetooth Over-Ear Headphones"
    res_usd = prediction_engine.predict(title=title, currency="USD")
    res_inr = prediction_engine.predict(title=title, currency="INR")
    res_eur = prediction_engine.predict(title=title, currency="EUR")
    res_gbp = prediction_engine.predict(title=title, currency="GBP")

    assert res_usd["currency_symbol"] == "$"
    assert res_inr["currency_symbol"] == "₹"
    assert res_eur["currency_symbol"] == "€"
    assert res_gbp["currency_symbol"] == "£"

    # INR rate is ~83.5, so price in INR must be significantly larger than USD
    assert res_inr["predicted_price"] > res_usd["predicted_price"] * 50
    # EUR and GBP checks
    assert math.isclose(res_eur["predicted_price"], res_usd["base_usd_price"] * 0.92, abs_tol=0.01)
    assert math.isclose(res_gbp["predicted_price"], res_usd["base_usd_price"] * 0.79, abs_tol=0.01)
