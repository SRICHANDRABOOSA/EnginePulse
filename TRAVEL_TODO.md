# Travel TODO — Finish Notebook 06 (XGBoost Final Model)

**Delete this file once done!**

---

## Where you left off

- Notebooks 01-05: COMPLETE and pushed to GitHub
- Notebook 06: skeleton is ready with all steps, hints commented out
- Current best RMSE: **19.07** (RF + clipping + rolling + anomaly, notebook 05)

---

## What notebook 06 needs (step by step)

### Step 1: Data Pipeline (write from memory!)

This is the 4th time you're writing this pipeline. Try from memory:

```
Load raw data → drop constants → create RUL → rolling features (top 3, window=5)
→ drop NaN → Isolation Forest (fit healthy, score all) → clip RUL at 125
→ split by engine (80/20) → scale (fit train, transform both)
→ create X_train/y_train/X_test/y_test (drop unit_number, time_cycles, RUL)
```

**Verify:** ~20231 rows after NaN drop, 24 features (17 sensors + 6 rolling + 1 anomaly)

### Step 2: XGBoost with defaults

```python
from xgboost import XGBRegressor
# If not installed: !pip install xgboost

xgb_model = XGBRegressor(n_estimators=100, random_state=42)
xgb_model.fit(X_train, y_train)
```

- Calculate RMSE, MAE, R2
- Do overfitting check (train vs test gap)
- Compare against RF baseline 19.07

### Step 3: GridSearchCV (this is the new stuff)

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
}

grid_search = GridSearchCV(
    estimator=XGBRegressor(random_state=42),
    param_grid=param_grid,
    scoring='neg_mean_squared_error',   # negative because sklearn maximizes
    cv=3,
    verbose=1
)
grid_search.fit(X_train, y_train)
```

**Key things to remember:**
- `scoring='neg_mean_squared_error'` — sklearn MAXIMIZES scores, so MSE is negative
- `cv=3` — 3-fold cross validation (trains 3x per combo)
- This will take a few minutes (54 combos x 3 folds = 162 fits)
- `grid_search.best_params_` → best parameters
- `grid_search.best_estimator_` → already trained best model (no need to retrain!)
- `np.sqrt(-grid_search.best_score_)` → best CV RMSE (negate first, then sqrt)

### Step 4: Evaluate tuned model

```python
best_model = grid_search.best_estimator_
best_pred = best_model.predict(X_test)
```

- RMSE, MAE, R2
- Overfitting gap check
- Compare against: RF 19.07 and default XGBoost

### Step 5: Feature importance + predicted vs actual plot

Same pattern as notebooks 03, 04, 05. Compare RF vs XGBoost side by side.

### Step 6: Final scoreboard

Fill in ALL results into a DataFrame:

| Model | RMSE | Notes |
|-------|------|-------|
| Linear Regression | 53.50 | Simplest baseline |
| Random Forest | 51.33 | Non-linear baseline |
| RF + Clipping | 19.31 | Domain knowledge — biggest win |
| RF + Clipping + Rolling | 19.09 | Marginal from trends |
| RF + Clipping + Rolling + Anomaly | 19.07 | Anomaly replaced sensors |
| XGBoost (default) | ??? | |
| XGBoost (tuned) | ??? | |

### Step 7: Save model

```python
import joblib
joblib.dump(best_model, '../models/xgboost_rul_predictor.pkl')
joblib.dump(scaler, '../models/feature_scaler.pkl')
```

Make sure `models/` directory exists first: `mkdir -p ../models`

---

## Observations to write (at the end of notebook)

Answer these questions:
1. Did XGBoost beat RF? By how much?
2. Which parameters did GridSearch pick? Why might those be optimal?
3. Did XGBoost have a bigger or smaller overfitting gap than RF?
4. What does XGBoost's feature importance look like vs RF's?
5. What would you do if you had more time?

---

## After notebook 06 is done

Push to git:
```bash
git add notebooks/06_final_model.ipynb
git commit -m "Complete XGBoost final model with GridSearchCV tuning"
git push origin main
```

Then delete this file:
```bash
git rm TRAVEL_TODO.md
git commit -m "Remove travel TODO — notebook 06 complete"
git push origin main
```

---

## Quick reference — things you might forget

**f-strings:** `f'{sensor}_rolling_mean_{window_size}'` — need the `f` prefix!

**Variable vs string:** `df[sensor]` uses variable, `df['sensor']` looks for column named "sensor"

**Reassignment:** `df = df.dropna()` not just `df.dropna()` — otherwise nothing happens

**Scaler:** fit on TRAIN only, transform BOTH. Never fit on test.

**Gap check pattern:**
```python
train_pred = model.predict(X_train)
train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
print(f"Train RMSE: {train_rmse:.2f}")
print(f"Test RMSE:  {test_rmse:.2f}")
print(f"Gap: {test_rmse - train_rmse:.2f}")
```
