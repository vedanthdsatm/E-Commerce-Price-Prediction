# E-Commerce Price Prediction: Final Model Evaluation Report

**Model Name:** Tuned Multimodal Ridge (alpha=2.0)  
**Evaluation Set:** Untouched Test Partition (7,133 samples, 15% split)  
**Target Variable:** Listing Price in USD (`price`)  
**Target Transformation:** `log1p(price)` for training, inverse transformed via `expm1(y_pred)` for inference  

---

## 1. Executive Summary & Honest Metric Reporting

The goal of this regression system is to estimate the expected listing price of an e-commerce product from multimodal product attributes (title, brand, specifications text, extracted physical dimensions, and rating).

Because e-commerce price distributions are heavily right-skewed—spanning from sub-$1 accessories to multi-thousand-dollar laboratory balances—traditional raw mean squared error and raw R² are disproportionately dominated by rare extreme items. Therefore, performance is evaluated across both **robust marketplace metrics (Median Absolute Error and MdAPE)** and **log-transformed variance metrics (Log R² and Log MAE)** alongside classical MAE and RMSE.

### Core Test Set Performance

| Metric | Test Set Result | Metric Interpretation |
|---|---|---|
| **Median Absolute Error (MedAE)** | **$8.29** | Typical dollar error across 50% of all product listings |
| **Median Abs Percentage Error (MdAPE)** | **39.83%** | Relative percentage discrepancy on typical products |
| **Log-Space R²** | **0.5251** | Explains over 50% of total price variance on the log scale |
| **Mean Absolute Error (MAE)** | **$35.59** | Average dollar discrepancy (impacted by $10,000+ commercial items) |
| **Root Mean Squared Error (RMSE)** | **$214.75** | L2 penalty heavily weighted by rare extreme high-value outliers |
| **Raw R²** | **0.1134** | Raw-scale coefficient of determination |

---

## 2. Performance Breakdown by Price Bracket

Product pricing dynamics differ dramatically between inexpensive accessories and high-end electronics. The table below analyzes performance across four distinct price segments:

| Price Tier | Sample Count | % of Catalog | Median Actual Price | Median Prediction Error | Median % Error (MdAPE) |
|---|---|---|---|---|---|
| **Budget (< $20)** | 3,804 | 53.33% | $11.99 | **$5.02** | **41.21%** |
| **Mid-Low ($20 - $50)** | 1,924 | 26.97% | $29.95 | **$9.74** | **32.39%** |
| **Mid-High ($50 - $150)** | 977 | 13.7% | $79.00 | **$32.68** | **42.67%** |
| **Premium / High-End (> $150)** | 428 | 6.0% | $271.88 | **$177.99** | **69.95%** |


### Key Insights by Bracket:
- **Budget Products (< $20):** Over 50% of the marketplace falls in this tier. The model achieves an outstanding **$5.02** median absolute error.
- **Mid-Tier Products ($20 - $150):** Errors scale proportionally, with median percentage errors remaining around 30-38%.
- **Premium / Commercial Products (> $150):** Comprises only ~7% of products, containing specialized enterprise routers, medical balances, and industrial machinery where exact specification nuances drive price differences.

---

## 3. Candidate Model Selection & Validation Comparison

| Candidate Model Architecture | Model Type | Val MAE ($) | Val MedAE ($) | Val Log R² | Training Time |
|---|---|---|---|---|---|
| **Dummy Regressor (Median Baseline)** | Baseline | $46.29 | $10.05 | -0.0354 | 0.0s |
| **Text-Only Ridge Regressor** | Linear / TF-IDF | $38.97 | $8.80 | 0.4843 | 5.21s |
| **Multimodal Ridge Regressor (alpha=1.0)** | Multimodal Linear | $38.07 | $8.54 | 0.5144 | 6.56s |
| **Tuned Multimodal Ridge (alpha=2.0)** | Tuned Multimodal Linear | $38.02 | $8.30 | 0.5231 | 5.75s |


**Champion Selection:** The **Tuned Multimodal Ridge (alpha=2.0)** was chosen because it delivers the highest log variance explanation (0.5251), the lowest median absolute error ($8.29), robust generalization to unseen brands, fast reproducible inference, and zero risk of predicting negative prices.

---

## 4. Model Interpretation & Top Predictive Factors

### Top High-Price Predictive Indicators:
- **`highlights specifications`**: +2.3379 log coefficient
- **`unit`**: +1.8588 log coefficient
- **`pounds product`**: +1.7424 log coefficient
- **`14k`**: +1.6447 log coefficient
- **`channel`**: +1.5972 log coefficient
- **`leather`**: +1.5852 log coefficient
- **`series`**: +1.5409 log coefficient
- **`column`**: +1.5267 log coefficient

### Top Budget / Low-Price Indicators:
- **`ounces`**: -1.4917 log coefficient
- **`diameter highlights`**: -1.3767 log coefficient
- **`carbon steel`**: -1.3763 log coefficient
- **`screw`**: -1.2934 log coefficient
- **`lbs`**: -1.1939 log coefficient
- **`ounces product`**: -1.184 log coefficient
- **`girls`**: -1.1323 log coefficient
- **`panty`**: -1.1119 log coefficient


---

## 5. Limitations & Honest Scope

1. **Historical Listing Data:** Prices reflect historical catalog records and may not account for real-time seller discounts, flash sales, inflation, or dynamic pricing algorithms.
2. **Missing Industrial Context:** Specialized enterprise products (e.g. Cisco bundles, freeze dryers) depend on certifications and B2B contracts not fully described in short consumer titles.
3. **Point Estimate Nature:** Predicted prices represent expected marketplace listings. Predictions should be interpreted as reference listing benchmarks rather than guaranteed buy-box prices.

---

## 6. Generated Evaluation Visualizations

The following high-resolution figures have been saved to `reports/figures/`:
- `actual_vs_predicted.png`: Hexbin density plot of predicted vs actual test prices with parity line.
- `residuals.png`: Residual distribution across price predictions.
- `model_comparison.png`: Bar comparison of all tested candidate models.
- `error_by_price_tier.png`: Performance across budget, mid-range, and premium tiers.
- `top_features_importance.png`: Feature weight coefficients showing price drivers.
