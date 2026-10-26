# Comprehensive Dataset Audit & EDA Report

**Dataset Source:** `data/dataset.csv`  
**Audit Timestamp:** Generated during automated audit execution  
**Dataset Dimensions:** 51,500 rows × 8 columns  

---

## 1. Executive Summary & Key Findings

1. **Volume & Granularity:** The dataset comprises exactly **51,500** product records across **8** columns.
2. **Target Variable (`Price`):**
   - **48,001** products (93.21%) possess valid numeric prices.
   - **3,499** records (6.79%) have `Price = 'not_available'`. These cannot be used for supervised regression training and must be filtered into an unlabelled holdout or excluded from training.
   - Prices exhibit extreme right-skewness (skewness = 25.55). Prices span from **$0.01** up to **$16,239.03**, with median **$19.93** and mean **$57.69**.
   - Target log transformation `log1p(price)` significantly normalizes the distribution (skewness reduced to **1.16**), making linear and gradient-boosted regressors substantially more stable.
3. **Currency Verification:**
   - Image URLs point to Amazon AWS hosting (`images-na.ssl-images-amazon.com` for 47,967 images).
   - Dimension specifications use imperial units (inches, pounds, ounces).
   - Price values align with US marketplace retail pricing (e.g., $12.99, $19.97, $24.99).
   - **Currency Status:** Classified as **USD (Unverified / Configurable)**. The application exposes an interactive currency selector with transparent attribution.
4. **Ratings (`Rating`):**
   - 19,104 products (37.1%) carry a rating of `0.0`. In e-commerce catalogs, `0.0` represents unrated or no reviews rather than a negative score.
   - Active ratings range between `1.0` and `5.0` with median `3.5` and 75th percentile `4.4`.
5. **Brand Quality & Cleaning Required:**
   - Raw unique brands count: **25,740**.
   - Systematic noise observed: **4,910** brands feature leading slashes (e.g. `/Nike`, `/Under-Armour`, `/PUMA`), and **1,448** feature leading `"by "` prefixes (e.g. `"by Electronic Arts"`).
   - 237 records contain the literal string `'not_available'`.
6. **Specifications Structure:**
   - Serialized dictionaries and lists: **30,239** records contain parseable structured attribute dictionaries.
   - Top extracted specification keys: `not_available` (22,631), `Item Weight` (21,707), `Product Dimensions` (16,646), `Item model number` (16,344), `ASIN` (14,592), `Customer Reviews` (14,292).
   - Safe parsing via AST / regex parsing guarantees zero execution of malicious code (strictly avoiding `eval()`).

---

## 2. Column Schema & Data Quality Audit

| Column Name | Data Type | Null Count | Null % | 'not_available' Count | 'not_available' % | Usability in Pipeline |
|---|---|---|---|---|---|---|
| `Unique Id` | `object` | 0 | 0.0% | 0 | 0.0% | Identifier (Exclude) |
| `Image` | `object` | 3,533 | 6.86% | 0 | 0.0% | Display URL |
| `Brand` | `object` | 3 | 0.01% | 237 | 0.46% | Feature |
| `Title` | `object` | 1 | 0.0% | 158 | 0.31% | Feature |
| `Specifications` | `object` | 0 | 0.0% | 0 | 0.0% | Feature |
| `Highlights` | `object` | 2 | 0.0% | 4,342 | 8.43% | Feature |
| `Price` | `object` | 0 | 0.0% | 3,499 | 6.79% | Target |
| `Rating` | `float64` | 0 | 0.0% | 0 | 0.0% | Feature |


---

## 3. Duplicate and Integrity Analysis

- **Full Exact Duplicate Rows:** 0
- **Duplicate `Unique Id`s:** 0 (All unique IDs are distinct across rows).
- **Duplicate (`Title`, `Brand`) Pairs:** 600 records share identical title and brand, representing product revisions, re-listings, or minor packaging variants.
- **Malformed Specification Strings:** 0
- **Empty Specification Records (`[{}]` or `[]`):** 21,261

---

## 4. Price & Rating Distribution Summary

### Target Variable: Price
- **Count:** 48,001
- **Mean:** $57.69
- **Std Dev:** $224.29
- **Min:** $0.01
- **1st Percentile:** $3.94
- **5th Percentile:** $6.00
- **25th Percentile (Q1):** $11.50
- **50th Percentile (Median):** $19.93
- **75th Percentile (Q3):** $40.20
- **95th Percentile:** $188.02
- **99th Percentile:** $647.88
- **Max:** $16,239.03
- **Skewness (Raw):** 25.55
- **Skewness (Log1p):** 1.16

### Feature: Rating
- **Count:** 51,500
- **Mean:** 2.56
- **Std Dev:** 2.08
- **Min:** 0.0
- **Median:** 3.5
- **Max:** 5.0
- **Unrated Count (Rating = 0.0):** 19,104 (37.1%)

---

## 5. Specification Extraction Opportunities

Most frequent extracted metadata keys from specifications:
- **not_available**: 22,631 occurrences
- **Item Weight**: 21,707 occurrences
- **Product Dimensions**: 16,646 occurrences
- **Item model number**: 16,344 occurrences
- **ASIN**: 14,592 occurrences
- **Customer Reviews**: 14,292 occurrences
- **Shipping Weight**: 12,785 occurrences
- **Best Sellers Rank**: 12,772 occurrences
- **Package Dimensions**: 8,404 occurrences
- **Manufacturer**: 6,287 occurrences
- **Date first listed on Amazon**: 5,053 occurrences
- **Manufacturer Part Number**: 4,186 occurrences
- **Brand**: 3,807 occurrences
- **Batteries Required?**: 3,485 occurrences
- **Part Number**: 3,444 occurrences


---

## 6. Visualizations

- **Price Distribution:** `reports/figures/price_distribution.png`
- **Rating Distribution:** `reports/figures/rating_distribution.png`
- **Top Brands Distribution:** `reports/figures/brand_distribution.png`
