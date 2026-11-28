"""Customer-level features built only from data before the cutoff date."""
import numpy as np
import pandas as pd


def build_features(purchases: pd.DataFrame, returns: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """One row per customer who bought at least once before `cutoff`."""
    p = purchases[purchases["InvoiceDate"] < cutoff]
    r = returns[returns["InvoiceDate"] < cutoff]

    orders = (
        p.groupby(["CustomerID", "Invoice"])
        .agg(order_date=("InvoiceDate", "min"), order_value=("Revenue", "sum"),
             items=("Quantity", "sum"), lines=("StockCode", "count"))
        .reset_index()
    )
    orders["order_day"] = orders["order_date"].dt.normalize()

    g = orders.groupby("CustomerID")
    feats = pd.DataFrame({
        "first_purchase": g["order_date"].min(),
        "last_purchase": g["order_date"].max(),
        "n_orders": g["Invoice"].nunique(),
        "n_active_days": g["order_day"].nunique(),
        "total_revenue": g["order_value"].sum(),
        "avg_order_value": g["order_value"].mean(),
        "std_order_value": g["order_value"].std().fillna(0),
        "max_order_value": g["order_value"].max(),
        "avg_items_per_order": g["items"].mean(),
        "avg_lines_per_order": g["lines"].mean(),
    })

    feats["recency_days"] = (cutoff - feats["last_purchase"]).dt.days
    feats["tenure_days"] = (cutoff - feats["first_purchase"]).dt.days
    active_span = (feats["last_purchase"] - feats["first_purchase"]).dt.days
    feats["avg_days_between_orders"] = np.where(
        feats["n_active_days"] > 1, active_span / (feats["n_active_days"] - 1), np.nan
    )
    feats["orders_per_month"] = feats["n_orders"] / (feats["tenure_days"].clip(lower=1) / 30.44)

    for days in (90, 180):
        recent = orders[orders["order_date"] >= cutoff - pd.Timedelta(days=days)]
        rg = recent.groupby("CustomerID")
        feats[f"revenue_last_{days}d"] = rg["order_value"].sum()
        feats[f"orders_last_{days}d"] = rg["Invoice"].nunique()

    feats["n_distinct_products"] = p.groupby("CustomerID")["StockCode"].nunique()
    country = p.groupby("CustomerID")["Country"].agg(lambda s: s.mode().iat[0])
    feats["is_uk"] = (country == "United Kingdom").astype(int)

    returned_value = (-(r["Quantity"] * r["Price"])).groupby(r["CustomerID"]).sum()
    feats["return_rate"] = (returned_value / feats["total_revenue"]).reindex(feats.index).fillna(0).clip(0, 1)

    fill_zero = [c for c in feats.columns if c.startswith(("revenue_last", "orders_last"))]
    feats[fill_zero] = feats[fill_zero].fillna(0)
    return feats.drop(columns=["first_purchase", "last_purchase"])


def build_target(purchases: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Revenue each customer generated in [start, end)."""
    window = purchases[(purchases["InvoiceDate"] >= start) & (purchases["InvoiceDate"] < end)]
    return window.groupby("CustomerID")["Revenue"].sum().rename("future_revenue")


FEATURE_COLUMNS = [
    "n_orders", "n_active_days", "total_revenue", "avg_order_value", "std_order_value",
    "max_order_value", "avg_items_per_order", "avg_lines_per_order", "recency_days",
    "tenure_days", "avg_days_between_orders", "orders_per_month", "revenue_last_90d",
    "orders_last_90d", "revenue_last_180d", "orders_last_180d", "n_distinct_products",
    "is_uk", "return_rate",
]
