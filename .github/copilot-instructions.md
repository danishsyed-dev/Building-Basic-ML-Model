# Copilot Instructions

## Project overview
- This repo is a single-notebook ML pipeline for multi-class product category classification on an e-commerce dataset.
- The canonical workflow lives in `E_Commerces_ML.ipynb` and should be kept runnable top-to-bottom.

## Running the project
- Open `E_Commerces_ML.ipynb` in Google Colab or Jupyter and run cells sequentially.
- The dataset is loaded from a public URL inside the notebook (no local data files expected).

## High-level architecture
1. **Load & audit data**: read CSV from URL, inspect with `.head()`, `.info()`, and `.describe()`.
2. **Clean data**: remove rows with non-positive `Quantity`, fill missing `Country` with `"Unknown"`, and drop rows missing `CustomerID`.
3. **Prepare features/target**: use `Quantity`, `UnitPrice`, and `TotalAmount` as features; label-encode `ProductCategory`.
4. **Split**: `train_test_split` with an 80/20 split and `random_state=42`.
5. **Scale**: `StandardScaler` fit on training data, transform test data only.
6. **Modeling**: baseline `LogisticRegression`, then `RandomForestClassifier`.
7. **Tuning & evaluation**: `GridSearchCV` over `n_estimators` and `max_depth`, evaluate using `accuracy_score`.

## Key conventions
- Keep the pipeline narrative beginner-friendly: explanatory markdown followed by code cells in sequence.
- Preserve the fixed `random_state=42` for reproducibility across splits and models.
- Avoid data leakage: fit scalers on training data only, then transform the test set.
- The feature set is intentionally limited to three numeric fields; if you add features (e.g., `Country`, time features), update both markdown explanations and model code together.
