# California Housing Valuation Engine

End-to-end Machine Learning regression pipeline built on the official 20,640-record California Housing dataset using **Scikit-Learn** and **Random Forest**.

## Project Overview
Automating residential district valuation for property analytics by modeling non-linear interactions between household income, housing demographics, and geospatial coordinates.

## Key Features
- **Leakage-Free Preprocessing:** Imputation and feature scaling are encapsulated inside Scikit-learn `Pipeline` and `ColumnTransformer`.
- **Domain-Specific Feature Engineering:** Computed `bedroom_ratio` and `rooms_per_occupant`.
- **Optimized Regressor:** `RandomForestRegressor` with non-linear multi-modal price mapping.
- **Model Artifacts:** Full pipeline serialization with `joblib` for instant inference.

## Performance & Results
Evaluated on a 20% unseen test set (4,128 districts):

| Metric | Value | Business Interpretation |
|---|---|---|
| **R² Score** | **0.803** | Explains ~80% of price variance |
| **Accuracy Rate** | **%83.9** | Relative estimation accuracy |
| **Average Error (MAE)** | **±$33,188** | Average block-level dollar deviation |

<p align="center">
  <img src="reports/figures/model_performance.png" width="850">
</p>

## Quickstart

1. **Clone repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)FreaXWho/california-housing-ml.git
   cd california-housing-ml
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run sample prediction:**
   ```bash
   python src/predict.py
   ```