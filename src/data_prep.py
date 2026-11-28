"""Load and clean the UCI Online Retail II transaction data."""
from pathlib import Path

import pandas as pd

# Stock codes that are fees, postage or manual adjustments, not products
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "D", "C2", "CRUK", "BANK CHARGES", "AMAZONFEE",
    "ADJUST", "ADJUST2", "TEST001", "TEST002", "PADS", "B", "S", "gift_0001_10",
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the dataset from .xlsx (both sheets of the UCI file), .csv or .parquet."""
    path = Path(path)
    if path.suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
        df = pd.concat(sheets.values(), ignore_index=True)
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str})

    df = df.rename(columns={"Customer ID": "CustomerID"})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (purchases, returns), both restricted to identified customers.

    purchases: positive-quantity, positive-price product lines.
    returns:   cancellation lines (invoice starting with 'C'), used as a feature.
    """
    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df = df[~df["StockCode"].isin(NON_PRODUCT_CODES)]
    df = df.drop_duplicates()

    is_cancel = df["Invoice"].str.startswith("C")
    returns = df[is_cancel].copy()

    purchases = df[~is_cancel & (df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    purchases["Revenue"] = purchases["Quantity"] * purchases["Price"]
    return purchases, returns
