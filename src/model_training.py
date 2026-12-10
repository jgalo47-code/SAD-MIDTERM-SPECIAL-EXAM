"""Train and evaluate three regressors on the same chronological split."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from .data_preprocessing import CATEGORICAL, FEATURES, TARGET, chronological_split

SEED = 42


def build_models() -> dict:
    # Linear Regression needs one-hot categories; trees can split on the codes directly.
    one_hot = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough")
    return {
        "Linear Regression": Pipeline([("prep", one_hot), ("model", LinearRegression())]),
        "Decision Tree": Pipeline([("model", DecisionTreeRegressor(
            min_samples_leaf=10, random_state=SEED))]),
        "Random Forest": Pipeline([("model", RandomForestRegressor(
            n_estimators=150, min_samples_leaf=3, random_state=SEED, n_jobs=-1))]),
    }


def train_and_evaluate(df: pd.DataFrame):
    train, test = chronological_split(df)
    models, rows, predictions = {}, [], {}
    for name, model in build_models().items():
        model.fit(train[FEATURES], train[TARGET])
        pred = np.clip(model.predict(test[FEATURES]), 0, None)
        mse = mean_squared_error(test[TARGET], pred)
        rows.append({"Model": name, "MAE": mean_absolute_error(test[TARGET], pred),
                     "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2_score(test[TARGET], pred)})
        models[name], predictions[name] = model, pred
    table = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return models, table, predictions


def predict_count(model, row: pd.DataFrame) -> int:
    """Whole, non-negative number of bikes."""
    return int(round(max(0.0, float(model.predict(row)[0]))))


def demand_thresholds(df: pd.DataFrame):
    """Cut-offs are the 33rd and 67th percentiles of TRAINING counts (project assumption)."""
    train, _ = chronological_split(df)
    low, high = train[TARGET].quantile([0.33, 0.67])
    return int(round(low)), int(round(high))


def recommend(count: int, low: int, high: int):
    if count <= low:
        return "LOW", "Keep a smaller fleet at stations and use this hour for maintenance or charging."
    if count <= high:
        return "MODERATE", "Keep the normal allocation and monitor busy stations."
    return "HIGH", "Add bicycles to busy stations before this hour and assign rebalancing staff."
