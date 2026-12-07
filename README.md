# Climate Sensitivity Prediction Project

## Overview
This project uses machine learning to predict whether recorded mortality cases (`is_climate_sensitive`) are linked to climate-sensitive factors (`1`) or not (`0`), based on demographic details (age, gender), geographic coordinates, and daily weather measurements (temperature and precipitation).

## Files in This Repository
* **`Climate_Prediction_Project.ipynb`** – The complete Google Colab / Jupyter Notebook containing data exploration, cleaning, feature engineering, model training, Grid Search tuning, and evaluation charts.
* **`climate_predictions.csv`** – The final model predictions generated on the unseen test dataset (`1,030` rows).

## Workflow Summary
1. **Exploratory Data Analysis (EDA):** Checked dataset dimensions (`3,146` training rows, `1,030` test rows) and visualized class distribution, age, and temperature patterns.
2. **Data Cleaning & Feature Engineering:**
   * Imputed missing values safely using median and category placeholders.
   * Extracted `month` and `year` from `deathdate` to capture seasonal patterns.
   * Created `temp_diff` (`max_temperature - min_temperature`) to measure daily temperature variation.
   * Dropped `ID` and raw `location` text since `latitude` and `longitude` capture exact geography.
3. **Handling Imbalanced Classes & Optimization:**
   * Used `stratify=y` during train/validation splitting and `class_weight='balanced'` in `RandomForestClassifier` to handle class imbalance fairly.
   * Tuned hyperparameters (`max_depth=10`, `min_samples_split=10`, `n_estimators=50`) using `GridSearchCV`.

## Key Results & Business Meaning
* **Validation Accuracy:** **72.5%** (with **80.4%** training accuracy, confirming the model generalizes well without overfitting).
* **Climate Sensitivity Detection:** Achieved **80% precision** and **78% recall** (`0.79` F1-score) for climate-sensitive cases.
* **Real-World Use Case:** Because **age**, **location coordinates**, and **temperature/precipitation** are the strongest predictors, public health teams can use these insights to identify vulnerable age groups, high-risk districts, and peak seasonal risk windows for early health interventions.
