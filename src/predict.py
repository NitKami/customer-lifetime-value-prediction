"""Score every active customer with a predicted 6-month CLV and a value segment."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_prep import clean, load_raw
from train import MODEL_FEATURES, ROOT, make_dataset


def main(data_path, out_path):
    purchases, returns = clean(load_raw(data_path))
    cutoff = purchases["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    X, _ = make_dataset(purchases, returns, cutoff)
    model = joblib.load(ROOT / "models" / "clv_lgbm.joblib")

    scored = pd.DataFrame(index=X.index)
    scored["predicted_clv_6m"] = model.predict(X[MODEL_FEATURES]).clip(min=0).round(2)
    scored["p_alive"] = X["bgnbd_p_alive"].round(3)
    rank = scored["predicted_clv_6m"].rank(pct=True)
    scored["segment"] = pd.cut(rank, [0, 0.5, 0.8, 0.95, 1.0],
                               labels=["Low", "Medium", "High", "Top 5%"])
    scored = scored.sort_values("predicted_clv_6m", ascending=False)
    scored.to_csv(out_path)

    print(f"scored {len(scored):,} customers as of {cutoff.date()} -> {out_path}")
    print(scored.groupby("segment", observed=True)["predicted_clv_6m"].agg(["count", "sum", "mean"]).round(0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "online_retail_II.xlsx"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "customer_clv_scores.csv"))
    a = ap.parse_args()
    main(a.data, a.out)
