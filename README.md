# 🛒 Building a Basic ML Model — E-Commerce Product Category Classifier

> A beginner-friendly, end-to-end Machine Learning pipeline built on a real-world e-commerce dataset. This project walks through every stage of a classification problem — from raw data to a tuned, evaluated model — with step-by-step explanations at each decision point.

---

## 📌 Project Overview

**Problem Type:** Multi-class Classification  
**Goal:** Predict the `ProductCategory` (e.g., Books, Electronics, Clothing) of an e-commerce transaction using numerical features like quantity and price.  
**Dataset:** [`ecommerce_data.csv`](https://raw.githubusercontent.com/mar-antaya/ml-portfolio-course/main/ecommerce_data.csv) — 8,205 real e-commerce transactions.

---

## 📂 Dataset Description

| Column            | Type     | Description                          |
|-------------------|----------|--------------------------------------|
| `CustomerID`      | Object   | Unique customer identifier (has NULLs) |
| `InvoiceDate`     | Object   | Date of transaction (stored as text) |
| `Quantity`        | Integer  | Number of items purchased            |
| `UnitPrice`       | Float    | Price per item                       |
| `TotalAmount`     | Float    | Total transaction value              |
| `Country`         | Object   | Customer country (has NULLs)         |
| `ProductCategory` | Object   | **Target** — category to predict     |

**6 Product Categories:** Beauty · Books · Clothing · Electronics · Home & Garden · Sports

---

## 🗺️ Pipeline Walkthrough

### Step 1 — Data Audit

Performed an initial audit using `.head()`, `.info()`, and `.describe()` to understand the data's structure and spot problems before any modelling.

**Issues Found:**
- ❌ **Missing values** — `CustomerID` (16 missing) and `Country` (1,339 missing)
- ⚠️ **Wrong data type** — `InvoiceDate` stored as `object` instead of `datetime`
- 🚨 **Outliers / Errors** — `Quantity` minimum is **-5** (impossible for a normal sale; likely a return or entry error)

---

### Step 2 — Data Cleaning

Addressed every issue found in the audit before model training begins.

```python
# Remove rows with invalid (zero or negative) quantities
df_cleaned = df[df['Quantity'] > 0].copy()

# Fill missing Country values with a placeholder
df_cleaned['Country'] = df_cleaned['Country'].fillna('Unknown')

# Drop rows with no CustomerID (can't track the transaction)
df_cleaned = df_cleaned.dropna(subset=['CustomerID'])
```

**Result:** Dataset trimmed from **8,205** rows → **8,124** clean rows. All `Quantity` values are now ≥ 1.

---

### Step 3 — Feature & Target Preparation

Selected the three numerical features and encoded the text target into integers using `LabelEncoder`.

```python
X = df_cleaned[['Quantity', 'UnitPrice', 'TotalAmount']]   # Features
y_encoded = LabelEncoder().fit_transform(df_cleaned['ProductCategory'])  # Target
```

**Category Encoding:**

| Code | Category     |
|------|--------------|
| 0    | Beauty       |
| 1    | Books        |
| 2    | Clothing     |
| 3    | Electronics  |
| 4    | Home & Garden|
| 5    | Sports       |

---

### Step 4 — Train / Test Split

Split the data 80 / 20 using a fixed `random_state` for reproducibility.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
```

| Split         | Rows  |
|---------------|-------|
| Training set  | 6,499 |
| Test set      | 1,625 |

---

### Step 5 — Feature Scaling

Applied `StandardScaler` so that `TotalAmount` (range: ~5–2,750) doesn't numerically dominate `Quantity` (range: 1–8).

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)   # transform only — no data leakage
```

---

### Step 6 — Baseline Model: Logistic Regression

Trained a simple Logistic Regression as a performance baseline.

```python
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)
```

| Metric   | Value    |
|----------|----------|
| Accuracy | **43.3%** |

> Random guessing across 6 equal classes would give ~16.7%, so 43.3% already demonstrates real signal in the features.

---

### Step 7 — Improved Model: Random Forest

Replaced the simple model with a `RandomForestClassifier` (an ensemble of 100 decision trees).

```python
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
```

| Metric   | Value    |
|----------|----------|
| Accuracy | **41.3%** |

> Slightly below baseline — the default Random Forest was **overfitting** without regularisation constraints. This triggered the need for hyperparameter tuning.

---

### Step 8 — Hyperparameter Tuning: Grid Search

Used `GridSearchCV` with 3-fold cross-validation to search over combinations of `n_estimators` and `max_depth`.

```python
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth':    [None, 10, 20]
}
grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3)
grid_search.fit(X_train_scaled, y_train)
```

**Best Parameters:** `{'max_depth': 10, 'n_estimators': 100}`

| Metric                        | Value     |
|-------------------------------|-----------|
| Tuned RF Accuracy             | **51.75%** |
| Improvement over baseline     | **+8.4%**  |

> Setting `max_depth=10` prevented the forest from memorising training noise, allowing it to generalise better to unseen test data.

---

## 📊 Results Summary

| Model                      | Accuracy |
|----------------------------|----------|
| Logistic Regression (baseline) | 43.3%  |
| Random Forest (default)    | 41.3%    |
| Random Forest (tuned)      | **51.75%** ✅ |

---

## 💡 Key Learnings

1. **Data Quality First** — Negative quantities and missing IDs would have silently corrupted the model. Always audit before modelling.
2. **Baseline Before Complexity** — A simple model gives you a reference point. Never skip it.
3. **Scaling Matters** — Without `StandardScaler`, features on different numeric scales mislead distance-based and gradient-based algorithms.
4. **More Complex ≠ Better** — The default Random Forest performed *worse* than Logistic Regression until its depth was constrained by Grid Search.
5. **Feature Scope Is a Ceiling** — With only 3 numerical features, ~51% is a reasonable ceiling. Adding `Country` or temporal features extracted from `InvoiceDate` could push this higher.

---

## 🚀 How to Run

1. Open [`E_Commerces_ML.ipynb`](./E_Commerces_ML.ipynb) in [Google Colab](https://colab.research.google.com/) or Jupyter.
2. Run cells **top to bottom** — each step depends on the one before it.
3. No local setup needed; the dataset is loaded directly from a public URL.

### Dependencies

```
pandas
numpy
scikit-learn
```

---

## 🔭 Future Improvements

- [ ] Engineer time-based features from `InvoiceDate` (month, day-of-week, hour)
- [ ] One-hot encode `Country` as an additional feature
- [ ] Try Gradient Boosting (XGBoost / LightGBM) for higher accuracy
- [ ] Add a confusion matrix to see which categories are most confused
- [ ] Address class imbalance if present (SMOTE or class weights)

---

## 👤 Author

**Syed Danish Ali**  
Built as a hands-on beginner project to learn the full ML workflow — from messy raw data to a tuned, evaluated model.
