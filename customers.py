"""Dummy customers from the original project, rescored by every model.

Defines five hand-built customer profiles (small-limit responsible borrower
through heavy overspender), converts them into the same 28-feature format as
the cleaned data (including the engineered totals and logs), and returns each
model's predicted default probability alongside the probabilities reported
in the original project.
"""

import pandas as pd
import numpy as np
from utils import load_split
import mlp
import cnn

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Probabilities reported in the original project (old feature set, old encoding)
ORIGINAL_RF_PROB = [0.310, 0.055, 0.590, 0.605, 0.010]

# SEX: 1=male, 2=female | EDUCATION: 1=grad, 2=university, 3=high school
# MARRIAGE: 1=married, 2=single
PROFILES = [
    dict(name="C1: 28F single, small limit, responsible",
         LIMIT_BAL=25000, AGE=28, SEX=2, EDUCATION=2, MARRIAGE=2,
         PAY=[0, 0, 0, 0, 0, 0],
         BILL=[300, 1100, 2300, 1600, 500, 2000],
         AMT=[150, 550, 1000, 800, 200, 800]),
    dict(name="C2: 52M married, moderate limit, mild",
         LIMIT_BAL=200000, AGE=52, SEX=1, EDUCATION=1, MARRIAGE=1,
         PAY=[0, 0, 0, 0, 0, 0],
         BILL=[24000, 17000, 38000, 25000, 10000, 7000],
         AMT=[4500, 2800, 5000, 1700, 3600, 3000]),
    dict(name="C3: 23M single, high limit, overspends",
         LIMIT_BAL=300000, AGE=23, SEX=1, EDUCATION=3, MARRIAGE=2,
         PAY=[2, 2, 1, 1, 1, 2],
         BILL=[136000, 98000, 112000, 201000, 168000, 174000],
         AMT=[2000, 4000, 5000, 1500, 3500, 6000]),
    dict(name="C4: 24F single, heavy spender, no payments",
         LIMIT_BAL=150000, AGE=24, SEX=2, EDUCATION=2, MARRIAGE=2,
         PAY=[4, 3, 1, 2, 3, 5],
         BILL=[95000, 137000, 102000, 76000, 148000, 126000],
         AMT=[100, 100, 100, 100, 100, 100]),
    dict(name="C5: 37M married, pays in full",
         LIMIT_BAL=150000, AGE=37, SEX=1, EDUCATION=2, MARRIAGE=1,
         PAY=[0, 0, 0, 0, 0, 0],
         BILL=[20000, 24000, 18000, 21000, 26000, 14000],
         AMT=[20000, 24000, 18000, 21000, 26000, 14000]),
]

def build_customers():
    """Return a DataFrame matching the model features, indexed by customer name."""
    rows = []
    for p in PROFILES:
        row = {k: p[k] for k in ["LIMIT_BAL", "AGE", "SEX", "EDUCATION", "MARRIAGE"]}
        row.update(zip(PAY_COLS, p["PAY"]))
        row.update(zip(BILL_COLS, p["BILL"]))
        row.update(zip(AMT_COLS, p["AMT"]))
        rows.append(row)
    df = pd.DataFrame(rows, index=[p["name"] for p in PROFILES])

    # Same feature engineering as data_cleaning.py
    df[BILL_COLS + AMT_COLS] = df[BILL_COLS + AMT_COLS].clip(lower=1)
    df["Total_BILL_AMT"] = df[BILL_COLS].sum(axis=1)
    df["Total_PAY_AMT"] = df[AMT_COLS].sum(axis=1)
    df["log_Total_BILL_AMT"] = np.log(df["Total_BILL_AMT"])
    df["log_Total_PAY_AMT"] = np.log(df["Total_PAY_AMT"])
    df["log_Limit_BAL"] = np.log(df["LIMIT_BAL"])

    # Match the training column order exactly
    cols = list(load_split()[0].columns)
    return df[cols]


def score_customers(results, customers):
    """Default probability from each model for each customer."""
    probs = pd.DataFrame({
        "Random Forest": results["Random Forest"]["art"].predict_proba(customers)[:, 1],
        "KNN": results["KNN"]["art"].predict_proba(customers)[:, 1],
        "MLP": mlp.predict_new(results["MLP"]["art"], customers),
        "CNN": cnn.predict_new(results["CNN"]["art"], customers),
    }, index=customers.index)
    probs["Original RF"] = ORIGINAL_RF_PROB
    return probs
