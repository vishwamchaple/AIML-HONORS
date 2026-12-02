import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrices
from statsmodels.tsa.api import VAR

def bullwhip_summary(movements: pd.DataFrame) -> pd.DataFrame:
    """Variance ratio: variance of echelon orders / customer demand variance."""
    output = []
    for sku, frame in movements.groupby("sku"):
        demand_var = frame.loc[frame.echelon == "Retailer", "customer_demand"].var(ddof=1)
        for tier in ("Retailer", "Wholesaler", "Distributor", "Factory"):
            orders = frame.loc[frame.echelon == tier, "order"]
            order_var = orders.var(ddof=1)
            ratio = order_var / demand_var if demand_var and np.isfinite(demand_var) else np.nan
            output.append({"sku": sku, "echelon": tier,
                           "demand_variance": demand_var,
                           "order_variance": order_var,
                           "bullwhip_ratio": ratio})
    return pd.DataFrame(output)

def build_patsy_ols(movements: pd.DataFrame):
    """Explain order size using demand, lead-independent echelon contrasts and interaction."""
    frame = movements.copy()
    frame["log_order"] = np.log1p(frame["order"])
    frame["log_demand"] = np.log1p(frame["demand"])
    y, X = dmatrices(
        "log_order ~ log_demand * C(echelon) + lead_time * log_demand + rolling_demand_variance * log_demand + I(log_demand ** 2)",
        data=frame, return_type="dataframe"
    )
    model = sm.OLS(y, X).fit()
    return model

def fit_var(movements: pd.DataFrame):
    wide = (movements.pivot_table(index="day", columns="echelon", values="order", aggfunc="mean")
            .reindex(columns=["Retailer", "Wholesaler", "Distributor", "Factory"])
            .fillna(0.0))
    # VAR requires enough observations and non-degenerate columns.
    model = VAR(wide)
    maxlags = min(5, max(1, len(wide)//12))
    return model.fit(maxlags=maxlags, ic="aic")

def reshape_movement_data(movements: pd.DataFrame):
    joined = movements.merge(
        movements[["day", "sku", "echelon", "customer_demand"]].drop_duplicates(),
        on=["day", "sku", "echelon"], how="left", validate="one_to_one",
        suffixes=("", "_joined")
    )
    long = joined.melt(
        id_vars=["day", "sku", "echelon"],
        value_vars=["demand", "order", "inventory", "backlog"],
        var_name="measure", value_name="value"
    )
    wide = long.pivot_table(index=["day", "sku", "measure"],
                            columns="echelon", values="value", aggfunc="mean")
    return joined, long, wide
