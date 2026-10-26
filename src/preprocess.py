"""
src/preprocess.py

Provides reusable preprocessing utilities for the e-commerce product catalog.
Handles column normalization, missing values, brand sanitization, text normalization,
and safe specifications parsing with numerical attribute extraction.
"""

import ast
import html
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


# Verified dataset currency configuration
DATASET_CURRENCY_CODE = "USD"
DATASET_CURRENCY_SYMBOL = "$"
DATASET_CURRENCY_STATUS = "Unverified / Configurable (Inferred from Amazon US catalog and US imperial units)"


def safe_parse_specifications(spec_str: Any) -> List[Dict[str, Any]]:
    """
    Safely parses specifications into a list of key-value dictionaries.
    STRICTLY NEVER uses eval(). Supports:
    1. Python/JSON serialized dictionaries & lists
    2. Plain English key: value lines (e.g. "Weight: 8 ounces", "Dimensions: 5 x 5 x 5 inches")
    3. Comma-separated pairs (e.g. "Weight: 2 lbs, Color: Black")
    4. Free-form bullet points or specifications text
    """
    if not isinstance(spec_str, str) or not spec_str.strip():
        return []

    cleaned = spec_str.strip()
    if cleaned in ("[{}]", "[]", "{}", "null", "None", "not_available"):
        return []

    # 1. Attempt ast.literal_eval for JSON / Python serialized dicts
    try:
        parsed = ast.literal_eval(cleaned)
        if isinstance(parsed, list):
            valid_dicts = [item for item in parsed if isinstance(item, dict) and item]
            if valid_dicts:
                return valid_dicts
        elif isinstance(parsed, dict) and parsed:
            return [parsed]
    except Exception:
        pass

    # 2. Regex for quoted key-value extraction ('key': 'value')
    try:
        quoted_matches = re.findall(r"['\"]([^'\"]+)['\"]\s*:\s*['\"]([^'\"]+)['\"]", cleaned)
        if quoted_matches:
            return [{k.strip(): v.strip()} for k, v in quoted_matches]
    except Exception:
        pass

    # 3. Plain English line-by-line key: value (e.g. "Weight: 3.2 oz\nDimensions: 5 x 5 x 5 in")
    try:
        line_matches = re.findall(r"(?m)^\s*([^:\n\r]+?)\s*:\s*([^\n\r]+?)\s*$", cleaned)
        if line_matches:
            return [{k.strip(): v.strip()} for k, v in line_matches if k.strip() and v.strip()]
    except Exception:
        pass

    # 4. Plain English comma-separated key: value (e.g. "Weight: 2.5 lbs, Color: Black")
    try:
        comma_matches = re.findall(r"(?:^|,)\s*([^:,]+?)\s*:\s*([^,]+)", cleaned)
        if comma_matches and len(comma_matches) > 1:
            return [{k.strip(): v.strip()} for k, v in comma_matches if k.strip() and v.strip()]
    except Exception:
        pass

    # 5. Free-form bullet points (lines starting with bullet markers •, -, *)
    bullet_lines = [
        re.sub(r"^[•\-\*]\s*", "", line).strip()
        for line in cleaned.splitlines()
        if re.match(r"^\s*[•\-\*]\s+\S", line)
    ]
    if bullet_lines:
        return [{"Specification": line} for line in bullet_lines if line]

    return []


def clean_brand(brand_raw: Any, spec_dicts: Optional[List[Dict[str, Any]]] = None) -> str:
    """
    Sanitizes brand name by stripping leading slashes, 'by ' prefixes, and whitespace.
    If brand is missing or 'not_available', attempts fallback extraction from specifications.
    """
    brand_str = ""
    if brand_raw is not None and not pd.isna(brand_raw):
        brand_str = str(brand_raw).strip()

    # Check for invalid placeholders
    if brand_str.lower() in ("", "not_available", "none", "nan", "null"):
        brand_str = ""

    # Fallback to specifications if brand is empty
    if not brand_str and spec_dicts:
        for item in spec_dicts:
            for k, v in item.items():
                if k.strip().lower() in ("brand", "brand name", "manufacturer"):
                    val = str(v).strip()
                    if val.lower() not in ("", "not_available", "none", "nan"):
                        brand_str = val
                        break
            if brand_str:
                break

    if not brand_str:
        return "Unknown"

    # Clean leading slashes, backslashes, and 'by ' prefix
    brand_str = re.sub(r"^[\\/\s]+", "", brand_str)
    brand_str = re.sub(r"^by\s+", "", brand_str, flags=re.IGNORECASE)
    brand_str = brand_str.strip()

    return brand_str if brand_str else "Unknown"


def clean_text_field(text_raw: Any) -> str:
    """
    Sanitizes title or highlights string by unescaping HTML, removing 'not_available',
    and collapsing whitespace.
    """
    if text_raw is None or pd.isna(text_raw):
        return ""
    text_str = str(text_raw).strip()
    if text_str.lower() in ("not_available", "none", "nan", "null"):
        return ""
    # Unescape HTML entities
    text_str = html.unescape(text_str)
    # Collapse multiple whitespaces/newlines into single space
    text_str = re.sub(r"\s+", " ", text_str).strip()
    return text_str


def parse_weight_oz(spec_dicts: List[Dict[str, Any]], text_context: str = "") -> Optional[float]:
    """
    Extracts weight in ounces from specifications or contextual text.
    Handles ounces, pounds, grams, kilograms.
    """
    # 1. Search in spec_dicts for weight keys
    weight_str = None
    for item in spec_dicts:
        for k, v in item.items():
            if any(term in k.lower() for term in ("weight", "item weight", "shipping weight")):
                weight_str = str(v)
                break
        if weight_str:
            break

    search_target = weight_str if weight_str else text_context
    if not search_target:
        return None

    m = re.search(r"([\d\.]+)\s*(ounces?|oz|pounds?|lbs?|grams?|g|kg|kilograms?)", search_target, re.I)
    if not m:
        return None
    try:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if "pound" in unit or "lb" in unit:
            return round(val * 16.0, 2)
        elif "kg" in unit or "kilo" in unit:
            return round(val * 35.274, 2)
        elif "gram" in unit or unit == "g":
            return round(val / 28.3495, 2)
        return round(val, 2)
    except Exception:
        return None


def parse_volume_cu_in(spec_dicts: List[Dict[str, Any]], text_context: str = "") -> Optional[float]:
    """
    Extracts volume in cubic inches from dimensions (e.g. '5 x 5 x 5 inches', '400 x 460 x 200 mm').
    Converts metric units (mm, cm, m) to inches.
    """
    dim_str = None
    for item in spec_dicts:
        for k, v in item.items():
            if any(term in k.lower() for term in ("dimension", "dimensions", "size")):
                dim_str = str(v)
                break
        if dim_str:
            break

    search_target = dim_str if dim_str else text_context
    if not search_target:
        return None

    # Search for pattern: L x W x H with optional unit
    m = re.search(r"([\d\.]+)\s*x\s*([\d\.]+)\s*x\s*([\d\.]+)\s*([a-zA-Z]+)?", search_target, re.I)
    if not m:
        return None
    try:
        l = float(m.group(1))
        w = float(m.group(2))
        h = float(m.group(3))
        unit = (m.group(4) or "").lower()

        # Check unit and convert to inches
        if "mm" in unit or "milli" in unit:
            l, w, h = l / 25.4, w / 25.4, h / 25.4
        elif "cm" in unit or "centi" in unit:
            l, w, h = l / 2.54, w / 2.54, h / 2.54
        elif unit in ("m", "meter", "meters"):
            l, w, h = l * 39.37, w * 39.37, h * 39.37
        elif not unit:
            # If no unit specified and values are > 100, they are almost certainly mm
            if l >= 100 or w >= 100 or h >= 100:
                l, w, h = l / 25.4, w / 25.4, h / 25.4

        # Discard extreme physical impossibilities
        if 0.01 <= l <= 300 and 0.01 <= w <= 300 and 0.01 <= h <= 300:
            vol = l * w * h
            if 0.001 <= vol <= 50000.0:
                return round(vol, 2)
    except Exception:
        pass
    return None


def parse_screen_size(text: str) -> Optional[float]:
    """Extracts screen size in inches if present (e.g. '15.6 inch', '13.3\"')."""
    if not text:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:inch|inches|\"|\-inch)\s*(?:display|screen|monitor)?", text, re.I)
    if m:
        try:
            val = float(m.group(1))
            if 3.0 <= val <= 100.0:
                return val
        except Exception:
            pass
    return None


def format_specifications_as_text(spec_dicts: List[Dict[str, Any]]) -> str:
    """Formats parsed specifications list into a clean tokenized text string."""
    tokens = []
    for item in spec_dicts:
        for k, v in item.items():
            if k and v:
                tokens.append(f"{str(k).strip()}: {str(v).strip()}")
    return " | ".join(tokens)


def clean_single_record(
    title: str,
    brand: str,
    specifications: Union[str, List[Dict[str, Any]]],
    highlights: str,
    rating: Optional[float] = None
) -> Dict[str, Any]:
    """
    Reusable inference cleaning function for a single product record.
    Returns structured features matching the training pipeline schema.
    """
    if isinstance(specifications, str):
        spec_dicts = safe_parse_specifications(specifications)
    elif isinstance(specifications, list):
        spec_dicts = specifications
    else:
        spec_dicts = []

    clean_b = clean_brand(brand, spec_dicts)
    clean_t = clean_text_field(title)
    clean_h = clean_text_field(highlights)
    spec_text = format_specifications_as_text(spec_dicts)

    combined_context = f"{clean_t} {clean_h} {spec_text}"

    # Extract numerical specifications
    weight_oz = parse_weight_oz(spec_dicts, combined_context)
    volume_cu_in = parse_volume_cu_in(spec_dicts, combined_context)
    screen_size = parse_screen_size(combined_context)

    # Clean rating: if None or out of range, default to 0.0 (unrated)
    clean_r = 0.0
    if rating is not None and not pd.isna(rating):
        try:
            val = float(rating)
            if 0.0 <= val <= 5.0:
                clean_r = val
        except Exception:
            clean_r = 0.0

    # Build combined full text representation for TF-IDF
    product_text = f"Brand: {clean_b}. Title: {clean_t}. Highlights: {clean_h}. Specifications: {spec_text}".strip()

    return {
        "brand": clean_b,
        "title": clean_t,
        "highlights": clean_h,
        "specifications_text": spec_text,
        "product_text": product_text,
        "rating": clean_r,
        "weight_oz": weight_oz if weight_oz is not None else np.nan,
        "volume_cu_in": volume_cu_in if volume_cu_in is not None else np.nan,
        "screen_size_inches": screen_size if screen_size is not None else np.nan,
    }


def preprocess_dataset(
    raw_csv_path: str = "data/dataset.csv",
    output_csv_path: str = "data/processed/cleaned_products.csv",
    summary_path: str = "reports/preprocessing_summary.json"
) -> pd.DataFrame:
    """
    Full pipeline to load raw dataset, sanitize features, clean price target,
    remove duplicates, and export processed data.
    """
    if not os.path.exists(raw_csv_path):
        if os.path.exists("dataset.csv"):
            raw_csv_path = "dataset.csv"
        else:
            raise FileNotFoundError(f"Input dataset not found at {raw_csv_path}")

    print(f"[PREPROCESS] Loading raw data from: {raw_csv_path}")
    df = pd.read_csv(raw_csv_path)
    initial_count = len(df)

    # 1. Normalize column names
    col_map = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=col_map)

    # 2. Convert Price to numeric and filter unlabelled records
    df["price_numeric"] = pd.to_numeric(df["price"], errors="coerce")
    unlabelled_count = int(df["price_numeric"].isna().sum())
    non_positive_count = int((df["price_numeric"] <= 0).sum())

    valid_price_mask = df["price_numeric"].notna() & (df["price_numeric"] > 0)
    df_clean = df[valid_price_mask].copy()

    # 3. Deduplicate exact duplicate rows
    exact_dups = int(df_clean.duplicated().sum())
    df_clean = df_clean.drop_duplicates()

    # 4. Clean each row using robust parsers
    print("[PREPROCESS] Cleaning records and extracting numerical specifications...")
    cleaned_records = []
    for idx, row in df_clean.iterrows():
        rec = clean_single_record(
            title=row.get("title", ""),
            brand=row.get("brand", ""),
            specifications=row.get("specifications", ""),
            highlights=row.get("highlights", ""),
            rating=row.get("rating", 0.0)
        )
        rec["unique_id"] = row.get("unique_id", f"prod_{idx}")
        rec["image"] = row.get("image", "") if pd.notna(row.get("image")) else ""
        rec["price"] = float(row["price_numeric"])
        cleaned_records.append(rec)

    processed_df = pd.DataFrame(cleaned_records)

    # 5. Handle duplicate (title, brand) conflicts - keep first occurrence
    title_brand_dups = int(processed_df.duplicated(subset=["title", "brand"]).sum())
    processed_df = processed_df.drop_duplicates(subset=["title", "brand"], keep="first")

    final_count = len(processed_df)
    retained_pct = round(final_count / initial_count * 100, 2)

    # Ensure output directories exist
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    # Save cleaned dataset
    processed_df.to_csv(output_csv_path, index=False)
    print(f"[PREPROCESS] Cleaned dataset saved to: {output_csv_path} ({final_count:,} rows)")

    # Save summary report
    summary = {
        "raw_csv_path": raw_csv_path,
        "output_csv_path": output_csv_path,
        "initial_rows": initial_count,
        "unlabelled_prices_removed": unlabelled_count,
        "non_positive_prices_removed": non_positive_count,
        "exact_duplicates_removed": exact_dups,
        "duplicate_title_brand_removed": title_brand_dups,
        "final_cleaned_rows": final_count,
        "retained_percentage": retained_pct,
        "currency_code": DATASET_CURRENCY_CODE,
        "currency_symbol": DATASET_CURRENCY_SYMBOL,
        "currency_status": DATASET_CURRENCY_STATUS,
        "features_extracted": [
            "brand", "title", "highlights", "specifications_text",
            "product_text", "rating", "weight_oz", "volume_cu_in", "screen_size_inches"
        ],
        "target": "price",
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[PREPROCESS] Summary saved to: {summary_path}")
    return processed_df


if __name__ == "__main__":
    preprocess_dataset()
