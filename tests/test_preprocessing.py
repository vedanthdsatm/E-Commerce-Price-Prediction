"""
tests/test_preprocessing.py

Automated tests for preprocessing, data sanitization,
safe specification parsing, and numerical feature extraction.
"""

import math
import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    clean_brand,
    clean_single_record,
    clean_text_field,
    format_specifications_as_text,
    parse_screen_size,
    parse_volume_cu_in,
    parse_weight_oz,
    safe_parse_specifications,
)


def test_safe_parse_specifications():
    """Verify specification parsing handles valid lists, malformed strings, and empty objects safely."""
    # 1. Valid list of single-key dicts
    valid_spec = "[{'Brand': 'RoadPro'}, {'Model': 'RP-100C'}]"
    parsed = safe_parse_specifications(valid_spec)
    assert len(parsed) == 2
    assert parsed[0] == {"Brand": "RoadPro"}
    assert parsed[1] == {"Model": "RP-100C"}

    # 2. Empty representations
    assert safe_parse_specifications("[{}]") == []
    assert safe_parse_specifications("[]") == []
    assert safe_parse_specifications("") == []
    assert safe_parse_specifications(None) == []

    # 3. Malformed regex fallback
    malformed = "{'Brand': 'TestBrand', 'Item Weight': '5.5 oz'}"
    parsed_mal = safe_parse_specifications(malformed)
    assert len(parsed_mal) >= 1

    # 4. Attempted malicious injection should never execute
    evil_str = "__import__('os').system('echo pwned')"
    parsed_evil = safe_parse_specifications(evil_str)
    assert parsed_evil == []


def test_clean_brand():
    """Verify brand sanitization strips slashes, 'by ' prefixes, and handles missing fallbacks."""
    assert clean_brand("/Nike") == "Nike"
    assert clean_brand("/Under-Armour") == "Under-Armour"
    assert clean_brand("by Electronic Arts") == "Electronic Arts"
    assert clean_brand("  BY Sony  ") == "Sony"
    assert clean_brand("not_available") == "Unknown"
    assert clean_brand("") == "Unknown"
    assert clean_brand(None) == "Unknown"

    # Fallback to specifications when brand is missing
    spec_fallback = [{"Brand Name": "Logitech"}, {"Color": "Black"}]
    assert clean_brand("not_available", spec_fallback) == "Logitech"


def test_clean_text_field():
    """Verify HTML entities are decoded and placeholders are removed."""
    html_text = "Men&amp;s 100% Cotton T-Shirt &quot;Classic&quot;"
    cleaned = clean_text_field(html_text)
    assert cleaned == 'Men&s 100% Cotton T-Shirt "Classic"'

    assert clean_text_field("not_available") == ""
    assert clean_text_field(None) == ""
    assert clean_text_field("   Multiple    spaces   \n\n and tabs   ") == "Multiple spaces and tabs"


def test_parse_weight_oz():
    """Verify weight conversion to ounces across units."""
    specs_oz = [{"Item Weight": "3.2 ounces"}]
    assert parse_weight_oz(specs_oz) == 3.2

    specs_lbs = [{"Item Weight": "2 pounds"}]
    assert parse_weight_oz(specs_lbs) == 32.0

    specs_grams = [{"Shipping Weight": "500 grams"}]
    assert math.isclose(parse_weight_oz(specs_grams), 17.64, abs_tol=0.1)

    # Missing weight returns None
    assert parse_weight_oz([{"Color": "Red"}]) is None


def test_parse_volume_cu_in():
    """Verify volume calculation in cubic inches and metric unit conversion."""
    # Inches
    specs_in = [{"Product Dimensions": "5 x 5 x 5 inches"}]
    assert parse_volume_cu_in(specs_in) == 125.0

    # Millimeters (400 x 460 x 200 mm)
    specs_mm = [{"Size": "400 x 460 x 200 mm"}]
    vol_mm = parse_volume_cu_in(specs_mm)
    assert vol_mm is not None
    assert 2000.0 < vol_mm < 2500.0  # Approx 2,245 cu in

    # Unreasonable dimensions discarded
    specs_huge = [{"Dimensions": "9999 x 9999 x 9999 inches"}]
    assert parse_volume_cu_in(specs_huge) is None


def test_parse_screen_size():
    """Verify screen size extraction in inches."""
    assert parse_screen_size('Laptop with 15.6 inch Display') == 15.6
    assert parse_screen_size('Tablet 10.1" screen') == 10.1
    assert parse_screen_size('No screen mentioned here') is None


def test_clean_single_record_schema():
    """Verify single record cleaning outputs exact schema expected by inference pipeline."""
    rec = clean_single_record(
        title="RoadPro RP-100C Coax Cable",
        brand="/RoadPro",
        specifications="[{'Brand': 'RoadPro'}, {'Item Weight': '3.2 ounces'}, {'Dimensions': '5 x 5 x 5 inches'}]",
        highlights="10 foot coaxial cable\nHigh durability",
        rating=4.7,
    )

    expected_keys = [
        "brand", "title", "highlights", "specifications_text",
        "product_text", "rating", "weight_oz", "volume_cu_in", "screen_size_inches"
    ]
    for k in expected_keys:
        assert k in rec, f"Missing key '{k}' in cleaned record"

    assert rec["brand"] == "RoadPro"
    assert rec["rating"] == 4.7
    assert rec["weight_oz"] == 3.2
    assert rec["volume_cu_in"] == 125.0
    assert "RoadPro" in rec["product_text"]
