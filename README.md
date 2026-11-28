# Customer Lifetime Value Prediction

Predicts how much revenue each customer of an online retailer will generate over the **next 6 months**, then splits customers into value segments for targeting and retention.

The project compares a gradient-boosted model (LightGBM) with the standard probabilistic CLV model (**BG/NBD + Gamma-Gamma**) and a naive baseline. All three are evaluated **out of time**: the model is tested on a period it never saw during training.

![Revenue capture](reports/figures/revenue_capture.png)

---

## Results (test period: 9 Jun – 9 Dec 2011, 4,326 customers)

| Model | MAE (£) | RMSE (£) | Spearman | Normalized Gini | Top-20% revenue capture | Repeat-purchase AUC |
|:---|---:|---:|---:|---:|---:|---:|
| **LightGBM (stacked on BG/NBD)** | 688 | 3,138 | **0.603** | **0.859** | 73.7% | 0.755 |
| BG/NBD + Gamma-Gamma | **615** | **2,733** | 0.592 | 0.846 | **74.5%** | **0.763** |
| Naive (last 6 months' revenue) | 664 | 3,457 | 0.550 | 0.806 | 72.6% | 0.734 |

**What the numbers say**

- Both models clearly beat the naive baseline on every ranking metric.
- **LightGBM ranks customers best overall** (highest Spearman and Gini), which matters most for deciding *who* to target.
- **BG/NBD has the lowest absolute error.** The probabilistic model is better calibrated in pounds, while LightGBM over-predicts low-value customers (deciles 1–5 in the plot below).
- Targeting the top 20% of customers by predicted CLV captures about **74% of next-period revenue**.

In practice: use LightGBM to rank and segment customers, and BG/NBD when you need a revenue forecast in pounds.

![Decile calibration](reports/figures/decile_calibration.png)

---

## Approach

**Data:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): about 1.07M transaction lines from a UK online gift-ware retailer (Dec 2009 – Dec 2011). Many of its customers are wholesalers.

**Cleaning** (`src/data_prep.py`)
- Keep only rows with a customer ID; remove duplicates and non-product codes (postage, fees, manual adjustments)
- Cancellations (`C` invoices) are separated out and used to compute each customer's return rate

**Out-of-time validation** (`src/train.py`)
- **Training:** 9 monthly snapshots (cutoffs Apr – Dec 2010). For each snapshot, features use only history before the cutoff, and the target is revenue in the following 6 months. Every training target window ends before the test period starts, so there is no leakage.
- **Test:** one snapshot at 9 Jun 2011, with the target being revenue from 9 Jun to 9 Dec 2011.
- Each snapshot includes customers who bought anything in the previous 12 months, so customers who never return (zero future revenue) are part of the problem.

**Features** (`src/features.py`)
- RFM: recency, number of orders, total revenue and tenure
- Order behaviour: average, standard deviation and maximum order value; items and lines per order; average days between orders; orders per month
- Momentum: revenue and orders in the last 90 and 180 days
- Breadth and risk: distinct products bought, return rate, UK vs international
- **Stacking:** the BG/NBD expected-CLV and P(alive) scores, each fitted only on data before that snapshot's cutoff
- Seasonality: number of Q4 days in the target window (Q4 is peak season for this retailer)

**Model:** LightGBM with a **Tweedie** objective. Future revenue is zero for about 43% of customers and heavily right-skewed for the rest, and Tweedie handles that shape. Early stopping uses the last training snapshot, and the final model is refit on all snapshots.

![Feature importance](reports/figures/feature_importance.png)

---

## Customer segments

`src/predict.py` scores every customer active in the 12 months before the data ends and assigns a segment:

| Segment | Customers | Share of predicted 6-month revenue |
|:---|---:|---:|
| Top 5% | 214 | ~50% |
| High (80–95th pct) | 641 | ~22% |
| Medium (50–80th pct) | 1,281 | ~17% |
| Low (bottom 50%) | 2,135 | ~11% |

Half of the expected revenue comes from 5% of customers, so they are the obvious focus for account management and retention.

---

## How to run

```bash
git clone https://github.com/NitKami/customer-lifetime-value-prediction.git
cd customer-lifetime-value-prediction
pip install -r requirements.txt
```

Download `online_retail_II.xlsx` from the [UCI repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) into `data/`. A `.csv` or `.parquet` export also works; pass its path with `--data`.

```bash
python src/train.py      # trains, evaluates, writes reports/metrics.json + figures
python src/predict.py    # writes reports/customer_clv_scores.csv
```

## Project structure

```
├── data/                     # dataset goes here (not committed)
├── models/                   # trained model (created by train.py)
├── reports/
│   ├── metrics.json
│   └── figures/
├── src/
│   ├── data_prep.py          # loading + cleaning
│   ├── features.py           # customer-level features and target
│   ├── train.py              # out-of-time training and evaluation
│   └── predict.py            # scoring + segmentation
└── requirements.txt
```

## Limitations and next steps

- LightGBM's predictions in pounds are inflated for low-value customers; a calibration step (e.g. isotonic regression on a holdout snapshot) would fix this.
- With only two years of data, the training snapshots can't fully cover the seasonal pattern; more history would help the Q4 effect.
- Next: serve the scores via a small API or Streamlit dashboard, and schedule retraining on GCP (BigQuery + Vertex AI).

---

**Author:** Nishnat Dangoria · [LinkedIn](https://www.linkedin.com/in/nishnat-d/) · [GitHub](https://github.com/NitKami)
