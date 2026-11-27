# E-Commerce Price Prediction System 🏷️

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework: Streamlit](https://img.shields.io/badge/Framework-Streamlit-red.svg)](https://streamlit.io/)
[![ML: Scikit--Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Tests: Pytest](https://img.shields.io/badge/Tests-Passing%20(16/16)-brightgreen.svg)](https://docs.pytest.org/)

An enterprise-grade, end-to-end Machine Learning system that predicts the expected marketplace listing price of e-commerce products using multimodal titles, brand positioning, and physical specifications. Built with Scikit-Learn, Streamlit, and Python.

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Problem Statement & Objectives](#-problem-statement--objectives)
3. [Dataset Schema & Audit Insights](#-dataset-schema--audit-insights)
4. [System Architecture](#-system-architecture)
5. [Data Preprocessing & Feature Engineering](#-data-preprocessing--feature-engineering)
6. [Machine Learning Models & Training](#-machine-learning-models--training)
7. [Honest Model Evaluation & Benchmarks](#-honest-model-evaluation--benchmarks)
8. [Interactive Web Application](#-interactive-web-application)
9. [Project Directory Structure](#-project-directory-structure)
10. [Local Installation & Quickstart](#-local-installation--quickstart)
11. [Automated Testing & QA](#-automated-testing--qa)
12. [Cloud Deployment Guide](#-cloud-deployment-guide)
13. [Limitations & Future Improvements](#-limitations--future-improvements)

---

## 🌟 Project Overview

Setting optimal marketplace listing prices is one of the most critical challenges in e-commerce. Manual pricing across extensive catalogs leads to lost margins, pricing inconsistencies, and delayed launches. 

This project delivers a **functioning, reproducible AI/ML pipeline** trained on **47,551 historical product listings** (audited from 51,500 raw records). The system:
- Ingests multimodal product titles, brand names, highlights, and serialized specifications.
- Transforms highly right-skewed prices ($0.01 to $16,239.03) using a robust target log-transformation (`log1p`).
- Combines TF-IDF n-gram text representations, One-Hot brand encodings, and extracted physical measurements (weight, volume, screen size).
- Produces bounded, non-negative price point estimates alongside empirical 68% confidence intervals.
- Serves real-time predictions through an interactive, responsive Streamlit dashboard with multi-currency support (USD, INR, EUR, GBP).

---

## 🎯 Problem Statement & Objectives

Given an e-commerce product listing:
$$\text{Input: } \{\text{Title, Brand, Highlights, Specifications, Optional Rating}\}$$

Predict the continuous listing price $y \in \mathbb{R}^+$ such that:
1. Predictions reflect historical marketplace value.
2. Predictions are bounded, avoiding negative values or extreme exponential divergence.
3. Prediction intervals transparently reflect uncertainty based on test-set log-residuals.
4. Evaluation metrics are reported honestly without fabricated accuracy claims.

---

## 📊 Dataset Schema & Audit Insights

The raw dataset `data/dataset.csv` contains **51,500 rows and 8 columns**:

| Column Name | Raw Type | Missing / Not Available | Preprocessing Strategy | Role |
|---|---|---|---|---|
| `Unique Id` | Object | 0 missing | Excluded from training to prevent data leakage | Identifier |
| `Image` | Object | 3,533 missing | Displayed in UI; excluded from tabular features | Media URL |
| `Brand` | Object | 240 missing / not_available | Stripped leading `/` and `by `; imputed from specs | Categorical Feature |
| `Title` | Object | 159 missing / not_available | Unescaped HTML entities, normalized whitespace | Text Feature |
| `Specifications` | Object | 0 missing | Safe AST / regex parsing (never `eval()`) | Extracted Specs + Text |
| `Highlights` | Object | 4,344 not_available | Cleaned and merged into unified text context | Text Feature |
| `Price` | Object | 3,499 'not_available' | Converted to numeric; unlabelled records filtered | Target ($) |
| `Rating` | Float64 | 0 missing | Verified range [0.0, 5.0]; 0.0 treated as unrated | Numeric Feature |

### Key Audit Discoveries:
- **Price Right-Skewness:** Raw price skewness is **+43.2**. Prices range from $0.01 to $16,239.03 (median: $19.93, 75th percentile: $40.20, 99th percentile: $647.88). Applying `log1p(price)` reduces skewness to **0.67**, creating a well-conditioned target distribution.
- **Currency Attribution:** Classified as **USD (Unverified / Configurable)** based on Amazon AWS image URLs (`images-na.ssl-images-amazon.com`), imperial measurements (inches, pounds, ounces), and retail price distributions. Configurable multi-currency conversion is exposed in the web app.
- **Brand Noise:** Discovered systematic noise including leading slashes (`/Nike`, `/PUMA`) and publisher prefixes (`by Electronic Arts`).

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[data/dataset.csv<br/>51,500 Rows] --> B[src/data_audit.py<br/>Audit & EDA Reports]
    A --> C[src/preprocess.py<br/>Cleaning & Specs Parsing]
    C --> D[data/processed/cleaned_products.csv<br/>47,551 Rows]
    D --> E[src/train.py<br/>Model Benchmarking & Selection]
    E -->|70% Train| F[ColumnTransformer + Pipeline]
    E -->|15% Validation| G[Candidate Model Selection]
    E -->|15% Test Split| H[Untouched Test Set]
    G --> I[models/price_prediction_pipeline.joblib<br/>Champion Pipeline]
    I --> J[src/evaluate.py<br/>Test Set Evaluation]
    J --> K[reports/metrics.json & model_evaluation.md]
    I --> L[src/predict.py<br/>PricePredictionEngine]
    L --> M[app.py<br/>Streamlit Web Application]
```

---

## ⚙️ Data Preprocessing & Feature Engineering

### 1. Robust Specifications Parser
Values in `Specifications` contain serialized dictionaries, lists, or malformed strings.
- **Security:** Strictly avoids `eval()`.
- **Parsing:** Uses `ast.literal_eval()` with an automated regex fallback.
- **Attribute Extraction:**
  - `weight_oz`: Converts pounds, ounces, grams, and kilograms to standard ounces.
  - `volume_cu_in`: Parses length $\times$ width $\times$ height dimensions, converting mm, cm, and meters to cubic inches.
  - `screen_size_inches`: Extracts display diagonal measurements.

### 2. Multimodal ColumnTransformer Pipeline
```python
ColumnTransformer([
    ('text', TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words='english', sublinear_tf=True, min_df=2), 'product_text'),
    ('brand', OneHotEncoder(handle_unknown='ignore', max_categories=250), ['brand']),
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
        ('log_specs', FunctionTransformer(np.log1p)),
        ('scaler', StandardScaler(with_mean=False))
    ]), ['rating', 'weight_oz', 'volume_cu_in', 'screen_size_inches'])
])
```

---

## 🤖 Machine Learning Models & Training

Trained with a reproducible random seed (`random_state=42`) on **33,285 training products**, validated on **7,133 validation products**, and finalized on **7,133 untouched test products**:

| Model Candidate | Architecture Type | Val MAE ($) | Val MedAE ($) | Val Log R² | Train Time |
|---|---|---|---|---|---|
| **Dummy Regressor** | Median Baseline | $46.29 | $10.05 | -0.0354 | 0.01s |
| **Text-Only Ridge** | TF-IDF (12,000 features) | $38.97 | $8.80 | 0.4843 | 5.2s |
| **Multimodal Ridge (alpha=1.0)** | Text + Brand + Specs | $38.07 | $8.54 | 0.5144 | 6.5s |
| **Tuned Multimodal Ridge (alpha=2.0) 🏆** | Optimized Regularization | **$38.02** | **$8.30** | **0.5231** | 6.2s |

---

## 📈 Honest Model Evaluation & Benchmarks

Final evaluation on the untouched **7,133 test products**:

### Core Metrics Summary

| Evaluation Metric | Test Result | Interpretation |
|---|---|---|
| **Median Absolute Error (MedAE)** | **$8.29** | 50% of all predicted prices are within $8.29 of actual listing price |
| **Median Abs % Error (MdAPE)** | **39.83%** | Typical relative error percentage across consumer products |
| **Log-Space R²** | **0.5251** | Explains **52.5%** of price variance in log-transformed space |
| **Mean Absolute Error (MAE)** | **$35.59** | Average dollar discrepancy across all items |
| **Root Mean Squared Error (RMSE)** | **$214.75** | L2 penalty heavily weighted by rare $10,000+ commercial equipment |
| **Raw R²** | **0.1134** | Raw price scale coefficient of determination |

### Performance Breakdown by Marketplace Price Tier

| Marketplace Price Tier | Sample Count | % of Catalog | Median Actual Price | Median Error (MedAE) | Median % Error (MdAPE) |
|---|---|---|---|---|---|
| **Budget (< $20)** | 3,612 | 50.6% | $11.45 | **$4.48** | **37.6%** |
| **Mid-Low ($20 - $50)** | 2,130 | 29.9% | $29.99 | **$10.36** | **36.2%** |
| **Mid-High ($50 - $150)** | 913 | 12.8% | $80.20 | **$29.56** | **37.4%** |
| **Premium (> $150)** | 478 | 6.7% | $328.50 | **$160.84** | **49.8%** |

---

## 💻 Interactive Web Application

Built with Streamlit and styled with custom glassmorphism CSS:

1. **🏠 Home Dashboard:** Live catalog KPI cards, price distribution charts, and actual vs. predicted density plots.
2. **🔮 Price Prediction:** Interactive prediction form with pre-filled sample templates, real-time feature extraction display, empirical confidence interval, and multi-currency formatting.
3. **🔍 Dataset Explorer:** Search and filter 47,551 products by brand, price slider, and keywords with image previews and pagination.
4. **📊 Model Performance:** Benchmarking tables, actual vs. predicted hexbin plots, residual distribution, and top predictive keyword weights.
5. **📖 About the Project:** Problem statement, architecture diagrams, and technical documentation.

---

## 📁 Project Directory Structure

```
Price Prediction Tool/
├── app.py                           # Production Streamlit Web Application
├── requirements.txt                 # Exact tested Python dependencies
├── README.md                        # Master documentation & deployment guide
├── .gitignore                       # Git exclusions for cache, venv, and large files
├── .streamlit/
│   └── config.toml                  # Streamlit custom theme configuration
├── data/
│   ├── dataset.csv                  # Historical raw product catalog (51,500 rows)
│   └── processed/
│       ├── cleaned_products.csv     # Cleaned, deduplicated dataset (47,551 rows)
│       ├── test_split.csv           # Untouched test partition (7,133 rows)
│       └── val_split.csv            # Validation partition (7,133 rows)
├── src/
│   ├── __init__.py                  # Package initializer
│   ├── data_audit.py                # Data auditing and EDA script
│   ├── preprocess.py                # Batch and single-record preprocessing
│   ├── train.py                     # ML model training, benchmarking, and saving
│   ├── evaluate.py                  # Test evaluation, tier analysis, and plots
│   └── predict.py                   # Reusable PricePredictionEngine with CLI
├── models/
│   ├── price_prediction_pipeline.joblib  # Serialized champion model (9.17 MB)
│   └── model_metadata.json          # Training configuration and hyperparameters
├── reports/
│   ├── data_audit_report.md         # Full dataset audit findings
│   ├── model_evaluation.md          # Test evaluation report
│   ├── metrics.json                 # Machine-readable test metrics
│   ├── model_comparison.json        # Candidate comparison metrics
│   ├── preprocessing_summary.json   # Preprocessing retention stats
│   └── figures/                     # High-resolution figures (300 DPI)
│       ├── actual_vs_predicted.png
│       ├── brand_distribution.png
│       ├── error_by_price_tier.png
│       ├── model_comparison.png
│       ├── price_distribution.png
│       ├── rating_distribution.png
│       ├── residuals.png
│       └── top_features_importance.png
├── notebooks/
│   └── exploratory_analysis.ipynb   # Interactive EDA & modeling notebook
└── tests/
    ├── __init__.py
    ├── test_preprocessing.py        # Tests for cleaning and spec parsing
    ├── test_pipeline.py             # Tests for ColumnTransformer and pipeline
    └── test_prediction.py           # Tests for PricePredictionEngine & currencies
```

---

## 🚀 Local Installation & Quickstart

### Prerequisites
- Python 3.10, 3.11, or 3.12
- Git

### 1. Clone & Setup Environment
```bash
git clone <your-repo-url>
cd "Price Prediction Tool"

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Data Audit & Preprocessing
```bash
# Generate data audit report & EDA figures
python src/data_audit.py

# Clean raw data and extract features
python src/preprocess.py
```

### 3. Train & Evaluate Models
```bash
# Train candidate models and serialize champion pipeline
python src/train.py

# Run evaluation on untouched test partition
python src/evaluate.py
```

### 4. CLI Price Prediction
```bash
python src/predict.py \
  --title "RoadPro RP-100C 10' AM/FM Antenna Coaxial Cable" \
  --brand "RoadPro" \
  --specs "[{'Brand': 'RoadPro'}, {'Item Weight': '3.2 ounces'}]" \
  --currency "USD"
```

### 5. Launch Modern Web Application (Local)
```bash
python main.py
```
Open your browser at **`http://localhost:8000`**.

**Login Credentials:**
- **Demo User:** `demo@ecommerce.ai` | Password: `password123`
- **Admin User:** `admin@ecommerce.ai` | Password: `password123`
- *(Or click the **"⚡ 1-Click Demo Access"** button on the sign-in screen to authenticate instantly!)*

---

## 🧪 Automated Testing & QA

Run the full automated pytest test suite:
```bash
python -m pytest tests -v
```

**Results (23 Passed in 3.85s, 100% Pass Rate):**
- `tests/test_api.py`: **7 passed** (Health check, demo login, password validation, user registration, unauthorized rejection, authorized prediction, sample products endpoint).
- `tests/test_preprocessing.py`: **7 passed** (Safe specification parsing without eval, brand cleaning, dimension conversion, HTML unescaping, record schema).
- `tests/test_pipeline.py`: **3 passed** (ColumnTransformer fit, synthetic fixture pipeline training, serialization/reloading).
- `tests/test_prediction.py`: **6 passed** (Known product inference, unseen brands, missing optional fields, invalid input clamping, non-negative bounds, multi-currency conversion).

---

## ☁️ Cloud Deployment Guide (Render + Vercel)

This project is configured for a split production architecture:
- **Render** hosts the **FastAPI + scikit-learn ML Backend** (and also serves the full web app standalone at `/`).
- **Vercel** hosts the **static frontend** (`public/`) on its global edge CDN and connects to the Render backend via `API_BASE_URL`.

### Step 1: Deploy the Backend on Render
1. Push your branch to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com), click **New → Blueprint** (or **New → Web Service**) and select your repository.
3. Render automatically detects [`render.yaml`](render.yaml):
   - **Runtime:** Python `3.13.2`
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command:** `uvicorn api.index:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/health`
   - **Environment Variables:** `ALLOWED_ORIGINS=*`, `AUTH_SECRET` (auto-generated)
4. Once live, note your Render URL (e.g. `https://price-prediction-api.onrender.com`) and verify `GET /api/health` returns `{"status": "healthy", "model_loaded": true}`.

### Step 2: Deploy the Frontend on Vercel
1. In the [Vercel Dashboard](https://vercel.com/dashboard), click **Add New Project** and import the same GitHub repository.
2. Vercel detects [`vercel.json`](vercel.json) (`buildCommand: node scripts/build_vercel.mjs`, `outputDirectory: public`).
3. Under **Environment Variables**, optionally set (or override the default Render backend):
   - **`API_BASE_URL`** = `https://price-prediction-api-pjxy.onrender.com` *(no trailing slash)*
4. Click **Deploy**. During build, `scripts/build_vercel.mjs` writes `API_BASE_URL` into `public/config.js` so the static frontend calls your Render API directly.
5. *(Recommended)* Back in Render → **Environment**, tighten `ALLOWED_ORIGINS` from `*` to your Vercel production URL (e.g. `https://<your-app>.vercel.app`).

---

## ⚠️ Limitations & Future Improvements

### Current Limitations:
1. **Historical Listing Data:** Prices reflect historical catalog records and may not account for real-time seller discounts, flash sales, inflation, or dynamic pricing algorithms.
2. **Specialized Commercial Equipment:** Enterprise B2B products (e.g. laboratory balances, modular routers) depend on commercial service agreements and certifications not fully expressed in consumer titles.
3. **Point Estimates:** The model output represents expected listing benchmarks rather than guaranteed buy-box prices.

### Planned Enhancements:
- **Image Embeddings:** Incorporate pre-trained visual embeddings (e.g., CLIP or EfficientNet) from product images to improve aesthetic and fashion pricing.
- **Hierarchical Category Classification:** Prepend zero-shot product category classification to train specialized category-specific regression models.
- **FastAPI Microservice:** Deploy a dedicated REST API alongside the Streamlit UI for high-throughput batch inference.

---


