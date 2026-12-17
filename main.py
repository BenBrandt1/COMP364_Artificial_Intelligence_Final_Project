"""Run the full credit card default model comparison.

Trains Random Forest, KNN, MLP, and CNN on the UCI credit card default
data (shared 70/30 stratified split), then:
  1. Checks all models were scored on the identical test set.
  2. Builds a metrics table (accuracy, precision, recall, F1, AUC, runtime).
  3. Saves reports and comparison plots to output/.
  4. Scores five hand-built dummy customers with every model and compares
     them to the probabilities from the original project.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report)
from random_forest import run_random_forest
from knn import run_knn
from mlp import run_mlp
from cnn import run_cnn
import time
import viz
import customers

OUT_DIR = "output"
RUNNERS = {
    "Random Forest": run_random_forest,
    "KNN": run_knn,
    "MLP": run_mlp,
    "CNN": run_cnn
}


def run_all():
    """Train every model; return {name: {y_test, y_pred, y_prob, art}}."""
    results = {}
    for name, fn in RUNNERS.items():
        print(f"Training {name}...")
        start = time.perf_counter()
        y_test, y_pred, y_prob, art = fn()
        elapsed = time.perf_counter() - start
        results[name] = {
            "y_test": np.asarray(y_test).astype(int),
            "y_pred": np.asarray(y_pred).astype(int),
            "y_prob": np.asarray(y_prob, dtype=float),
            "art": art,
            "seconds": elapsed
        }
    return results


def check_same_test_set(results):
    """All models must be scored on identical test rows in identical order."""
    ref = next(iter(results.values()))["y_test"]
    for name, r in results.items():
        if not np.array_equal(ref, r["y_test"]):
            raise ValueError(f"{name} was scored on a different test set")
    print(f"Test set check passed: {len(ref)} rows, "
          f"{ref.mean():.1%} defaults")


def metrics_table(results):
    """One row per model; precision/recall/F1 are for the default class (1)."""
    rows = []
    for name, r in results.items():
        y, p, pr = r["y_test"], r["y_pred"], r["y_prob"]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y, p),
            "Precision": precision_score(y, p),
            "Recall": recall_score(y, p),
            "F1": f1_score(y, p),
            "AUC": roc_auc_score(y, pr),
            "Time (s)": r["seconds"]
        })
    return pd.DataFrame(rows).set_index("Model").round(4)


def save_reports(results, table):
    """Takes generated results and table and saves to output directory"""
    os.makedirs(OUT_DIR, exist_ok=True)
    table.to_csv(os.path.join(OUT_DIR, "metrics_summary.csv"))
    with open(os.path.join(OUT_DIR, "classification_reports.txt"), "w") as f:
        for name, r in results.items():
            f.write(f"=== {name} ===\n")
            f.write(classification_report(r["y_test"], r["y_pred"]))
            f.write(f"AUC: {roc_auc_score(r['y_test'], r['y_prob']):.4f}\n\n")


def main():
    results = run_all()
    check_same_test_set(results)
    table = metrics_table(results)
    print("\n=== Model comparison (positive class = default) ===")
    print(table.to_string())
    save_reports(results, table)
    viz.make_all(results, table, show=True)
    cust = customers.build_customers()
    probs = customers.score_customers(results, cust)
    print("\n=== Dummy customer default probabilities ===")
    print(probs.round(3).to_string())
    probs.round(4).to_csv(os.path.join(OUT_DIR, "customer_predictions.csv"))
    viz.plot_customer_probs(probs)
    return results, table


if __name__ == "__main__":
    main()
