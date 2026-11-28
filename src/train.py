"""Train and evaluate a 6-month customer lifetime value model.

Out-of-time validation:
  train: 9 monthly snapshots (cutoffs Apr - Dec 2010); for each, features use
         only history before the cutoff and the target is revenue in the next
         6 months. Every training target window ends before the test cutoff.
  test:  one snapshot at 9 Jun 2011, target = revenue 9 Jun - 9 Dec 2011.

Customers in a snapshot = anyone who bought in the 12 months before the cutoff.

Compared against two baselines:
  naive   - next 6 months revenue = last 6 months revenue
  BG/NBD + Gamma-Gamma (probabilistic "buy till you die" model, `lifetimes`)
"""
import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score

from data_prep import clean, load_raw
from features import FEATURE_COLUMNS, build_features, build_target

ROOT = Path(__file__).resolve().parents[1]
HORIZON = pd.Timedelta(days=183)      # ~6 months
ACTIVE_WINDOW = pd.Timedelta(days=365)
TRAIN_CUTOFFS = pd.date_range("2010-03-09", "2010-12-09", freq="MS") + pd.Timedelta(days=8)
TEST_CUTOFF = pd.Timestamp("2011-06-09")
MODEL_FEATURES = FEATURE_COLUMNS + ["bgnbd_pred", "bgnbd_p_alive", "target_q4_days"]

LGB_PARAMS = dict(
    objective="tweedie", tweedie_variance_power=1.3, learning_rate=0.03,
    num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=1.0, n_estimators=2000, verbose=-1, random_state=42,
)


def make_dataset(purchases, returns, cutoff):
    X = build_features(purchases, returns, cutoff)
    X = X[X["recency_days"] <= ACTIVE_WINDOW.days]
    bg, p_alive = bgnbd_baseline(purchases, cutoff, X.index)
    X["bgnbd_pred"], X["bgnbd_p_alive"] = bg, p_alive
    window = pd.date_range(cutoff, cutoff + HORIZON, inclusive="left")
    X["target_q4_days"] = int((window.month >= 10).sum())
    X["cutoff"] = cutoff
    y = build_target(purchases, cutoff, cutoff + HORIZON).reindex(X.index).fillna(0)
    return X, y


def bgnbd_baseline(purchases, cutoff, customers):
    # BG/NBD is designed to use each customer's full history, so no lookback cap here
    p = purchases[purchases["InvoiceDate"] < cutoff]
    daily = p.assign(day=p["InvoiceDate"].dt.normalize()).groupby(["CustomerID", "day"])["Revenue"].sum().reset_index()
    rfm = summary_data_from_transaction_data(
        daily, "CustomerID", "day", monetary_value_col="Revenue",
        observation_period_end=cutoff - pd.Timedelta(days=1), freq="D",
    )
    for pen in (0.01, 0.05, 0.2):
        try:
            bgf = BetaGeoFitter(penalizer_coef=pen).fit(rfm["frequency"], rfm["recency"], rfm["T"])
            break
        except Exception:
            continue
    exp_purchases = bgf.conditional_expected_number_of_purchases_up_to_time(
        HORIZON.days, rfm["frequency"], rfm["recency"], rfm["T"])
    repeat = rfm[(rfm["frequency"] > 0) & (rfm["monetary_value"] > 0)]
    ggf = GammaGammaFitter(penalizer_coef=0.01).fit(repeat["frequency"], repeat["monetary_value"])
    exp_spend = ggf.conditional_expected_average_profit(rfm["frequency"], rfm["monetary_value"])
    # one-time buyers: lifetimes' monetary is 0, so use the population mean spend
    exp_spend = exp_spend.where(rfm["frequency"] > 0, ggf.conditional_expected_average_profit(
        pd.Series([0]), pd.Series([0.0])).iloc[0])
    p_alive = bgf.conditional_probability_alive(rfm["frequency"], rfm["recency"], rfm["T"])
    return (exp_purchases * exp_spend).reindex(customers).fillna(0), pd.Series(p_alive, index=rfm.index).reindex(customers)


def normalized_gini(y_true, y_pred):
    def gini(a, p):
        order = np.argsort(-p, kind="stable")
        cum = np.cumsum(a[order]) / a.sum()
        return cum.mean() - (len(a) + 1) / (2 * len(a))
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return gini(y_true, y_pred) / gini(y_true, y_true)


def top_k_capture(y_true, y_pred, k=0.2):
    n = int(len(y_true) * k)
    top = np.argsort(-np.asarray(y_pred))[:n]
    return float(np.asarray(y_true)[top].sum() / np.sum(y_true))


def evaluate(y, pred):
    return {
        "MAE": round(mean_absolute_error(y, pred), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y, pred))), 2),
        "Spearman": round(float(spearmanr(y, pred).statistic), 3),
        "Normalized_Gini": round(float(normalized_gini(y, pred)), 3),
        "Top20pct_revenue_capture": round(top_k_capture(y, pred), 3),
        "Repeat_purchase_AUC": round(float(roc_auc_score(y > 0, pred)), 3),
    }


def plot_deciles(y, preds: dict, path):
    order = pd.qcut(preds["LightGBM"].rank(method="first"), 10, labels=False)
    df = pd.DataFrame({"decile": order + 1, "actual": y, **preds})
    agg = df.groupby("decile").mean()
    ax = agg[["actual", "LightGBM", "BG/NBD + Gamma-Gamma"]].plot(kind="bar", figsize=(9, 5), width=0.8)
    ax.set_xlabel("Customer decile (by LightGBM predicted CLV)")
    ax.set_ylabel("Mean 6-month revenue (£)")
    ax.set_title("Predicted vs actual 6-month revenue by decile (test set)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_capture(y, preds: dict, path):
    plt.figure(figsize=(7, 5))
    x = np.linspace(0, 1, len(y) + 1)
    for name, p in {**preds, "Perfect": y}.items():
        order = np.argsort(-np.asarray(p, float))
        cum = np.concatenate([[0], np.cumsum(np.asarray(y)[order]) / y.sum()])
        plt.plot(x, cum, label=name, linestyle="--" if name == "Perfect" else "-")
    plt.plot([0, 1], [0, 1], color="grey", linewidth=0.8, label="Random")
    plt.xlabel("Share of customers targeted (ranked by prediction)")
    plt.ylabel("Share of future revenue captured")
    plt.title("Cumulative revenue capture (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_importance(model, path):
    imp = pd.Series(model.booster_.feature_importance("gain"), index=MODEL_FEATURES).sort_values()
    (imp / imp.sum()).tail(12).plot(kind="barh", figsize=(7, 5))
    plt.xlabel("Share of total gain")
    plt.title("Top features (LightGBM)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main(data_path):
    purchases, returns = clean(load_raw(data_path))
    parts = [make_dataset(purchases, returns, c) for c in TRAIN_CUTOFFS]
    X_train = pd.concat([x for x, _ in parts]); y_train = pd.concat([y for _, y in parts])
    X_test, y_test = make_dataset(purchases, returns, TEST_CUTOFF)
    print(f"train rows: {len(X_train):,} ({len(TRAIN_CUTOFFS)} snapshots)  test customers: {len(X_test):,}")

    # early stopping on the last training snapshot (still entirely before the test period)
    val_mask = (X_train["cutoff"] == TRAIN_CUTOFFS[-1]).to_numpy()
    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(X_train.loc[~val_mask, MODEL_FEATURES], y_train[~val_mask],
              eval_set=[(X_train.loc[val_mask, MODEL_FEATURES], y_train[val_mask])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iter = model.best_iteration_
    model = lgb.LGBMRegressor(**{**LGB_PARAMS, "n_estimators": best_iter})
    model.fit(X_train[MODEL_FEATURES], y_train)

    preds = {
        "LightGBM": pd.Series(model.predict(X_test[MODEL_FEATURES]), index=X_test.index),
        "BG/NBD + Gamma-Gamma": X_test["bgnbd_pred"],
        "Naive (last 6 months)": X_test["revenue_last_180d"] * HORIZON.days / 180,
    }
    metrics = {name: evaluate(y_test, p) for name, p in preds.items()}
    metrics["_meta"] = {
        "train_rows": len(X_train), "train_snapshots": len(TRAIN_CUTOFFS),
        "test_customers": len(X_test),
        "test_actual_total_revenue": round(float(y_test.sum()), 2),
        "test_share_with_repeat_purchase": round(float((y_test > 0).mean()), 3),
        "best_iteration": int(best_iter),
    }
    print(json.dumps(metrics, indent=2))

    figs = ROOT / "reports" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    plot_deciles(y_test, preds, figs / "decile_calibration.png")
    plot_capture(y_test, preds, figs / "revenue_capture.png")
    plot_importance(model, figs / "feature_importance.png")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # final model: refit on all snapshots including the test one
    final = lgb.LGBMRegressor(**{**LGB_PARAMS, "n_estimators": best_iter})
    final.fit(pd.concat([X_train, X_test])[MODEL_FEATURES], pd.concat([y_train, y_test]))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models" / "clv_lgbm.joblib")
    print("saved models/clv_lgbm.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "online_retail_II.xlsx"))
    main(ap.parse_args().data)
