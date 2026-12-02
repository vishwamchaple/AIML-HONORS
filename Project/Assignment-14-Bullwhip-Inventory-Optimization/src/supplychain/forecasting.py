import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def make_supervised(demand: pd.DataFrame, sku: str, horizon=1):
    series = (demand[demand.sku == sku].sort_values("day")
              .set_index("day")["customer_demand"].astype(float))
    frame = pd.DataFrame({"target": series})
    for lag in (1, 2, 3, 7, 14, 28):
        frame[f"lag_{lag}"] = series.shift(lag)
    frame["rolling_mean_7"] = series.shift(1).rolling(7).mean()
    frame["rolling_std_7"] = series.shift(1).rolling(7).std()
    frame["day_of_week"] = frame.index % 7
    frame["day_of_month"] = frame.index % 30
    frame["target"] = series.shift(-horizon)
    return frame.dropna()

def train_sklearn_forecaster(demand: pd.DataFrame, sku: str):
    data = make_supervised(demand, sku)
    if len(data) < 30:
        raise ValueError("Not enough observations for chronological forecasting.")
    X, y = data.drop(columns="target"), data["target"]
    split = int(len(data)*0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    numeric = list(X.columns)
    pre = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric)
    ])
    model = Pipeline([
        ("preprocess", pre),
        ("regressor", HistGradientBoostingRegressor(
            max_iter=120, learning_rate=0.06, max_leaf_nodes=15, random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    pred = np.maximum(0, model.predict(X_test))
    metrics = {
        "sku": sku, "model": "HistGradientBoostingRegressor",
        "mae": mean_absolute_error(y_test, pred),
        "rmse": mean_squared_error(y_test, pred)**0.5,
        "r2": r2_score(y_test, pred),
        "train_rows": len(X_train), "test_rows": len(X_test),
    }
    forecast = pd.DataFrame({
        "day": X_test.index, "actual": y_test.to_numpy(), "forecast": pred
    })
    return model, pd.DataFrame([metrics]), forecast
