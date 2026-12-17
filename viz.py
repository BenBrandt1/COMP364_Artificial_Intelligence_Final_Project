"""Plotting functions for the model comparison.

Each function takes the results dictionary built in main.py and saves a PNG
to output/: ROC curves, normalized confusion matrices, precision-recall
curves, MLP/CNN loss curves, a grouped metric bar chart, and a heatmap of
dummy customer default probabilities. make_all() draws the model comparison
plots in one call.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_curve,
                             average_precision_score)

OUT_DIR = "output"
COLORS = {"Random Forest": "tab:green", "KNN": "tab:orange",
          "MLP": "tab:blue", "CNN": "tab:red"}


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=150)


def plot_roc(results):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(r["y_test"], r["y_prob"])
        auc = roc_auc_score(r["y_test"], r["y_prob"])
        ax.plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curves: credit card default")
    ax.legend(loc="lower right")
    _save(fig, "roc_curves.png")
    plt.close(fig)


def plot_confusion(results):
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4))
    for ax, (name, r) in zip(np.atleast_1d(axes), results.items()):
        cm = confusion_matrix(r["y_test"], r["y_pred"], normalize="true")
        ConfusionMatrixDisplay(cm, display_labels=["No default", "Default"]).plot(
            ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
        ax.set_title(name)
    fig.suptitle("Confusion matrices (rows sum to 1)")
    _save(fig, "confusion_matrices.png")
    plt.close(fig)


def plot_pr(results):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, r in results.items():
        prec, rec, _ = precision_recall_curve(r["y_test"], r["y_prob"])
        ap = average_precision_score(r["y_test"], r["y_prob"])
        ax.plot(rec, prec, color=COLORS[name], label=f"{name} (AP = {ap:.3f})")
    base = next(iter(results.values()))["y_test"].mean()
    ax.axhline(base, color="k", linestyle="--", label=f"Baseline ({base:.2f})")
    ax.set(xlabel="Recall", ylabel="Precision",
           title="Precision-recall curves (default = positive)")
    ax.legend(loc="upper right")
    _save(fig, "precision_recall.png")
    plt.close(fig)


def plot_loss(results):
    nets = [n for n in ("MLP", "CNN") if n in results]
    fig, axes = plt.subplots(1, len(nets), figsize=(5.5 * len(nets), 4), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), nets):
        art = results[name]["art"]
        epochs = range(1, len(art["train_hist"]) + 1)
        ax.plot(epochs, art["train_hist"], label="Train")
        ax.plot(epochs, art["val_hist"], label="Validation")
        ax.set(title=f"{name} loss", xlabel="Epoch")
        ax.legend()
    np.atleast_1d(axes)[0].set_ylabel("BCE loss")
    _save(fig, "loss_curves.png")
    plt.close(fig)


def plot_metric_bars(table):
    cols = ["Precision", "Recall", "F1", "AUC"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(table)
    x = np.arange(len(cols))
    for i, (name, row) in enumerate(table.iterrows()):
        ax.bar(x + i * width, row[cols], width, label=name, color=COLORS[name])
    ax.set_xticks(x + width * (len(table) - 1) / 2)
    ax.set_xticklabels(cols)
    ax.set(ylim=(0, 1), title="Model comparison (default class)")
    ax.legend()
    _save(fig, "metric_comparison.png")
    plt.close(fig)

def plot_customer_probs(probs):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(probs.values, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(probs.shape[1]))
    ax.set_xticklabels(probs.columns, rotation=20, ha="right")
    ax.set_yticks(range(probs.shape[0]))
    ax.set_yticklabels(probs.index)
    for i in range(probs.shape[0]):
        for j in range(probs.shape[1]):
            ax.text(j, i, f"{probs.iat[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Predicted default probability by customer (threshold 0.5)")
    fig.colorbar(im, ax=ax, label="P(default)")
    _save(fig, "customer_predictions.png")
    plt.close(fig)

def make_all(results, table, show=False):
    plot_roc(results)
    plot_confusion(results)
    plot_pr(results)
    plot_loss(results)
    plot_metric_bars(table)
    if show:
        plt.show()
    plt.close("all")
