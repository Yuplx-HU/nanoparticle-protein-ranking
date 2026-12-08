"""Model-evaluation plotting — predictions vs. true values / confusion matrix.

Migrated from ``pna/utils/data_visualization.py``. Takes a *fitted* estimator
and the test data, returns the absolute path of the saved PNG.

Headless-friendly: matplotlib uses the Agg backend.
"""

import warnings

import numpy as np
import pandas as pd
from utils.plot import plt, save_figure
from sklearn.base import BaseEstimator
from sklearn.metrics import (r2_score, mean_squared_error, confusion_matrix,
                             ConfusionMatrixDisplay, accuracy_score, f1_score)

warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams['font.family'].insert(0, 'Arial')
plt.rcParams['font.family'].insert(0, 'WenQuanYi Micro Hei')
plt.rcParams['axes.unicode_minus'] = True


def plot_predictions(model: BaseEstimator, X: pd.DataFrame, y_real: pd.Series,
                     task_type: str = "regression",
                     save_figure_dir: str = "output/figures/",
                     save_figure_name: str = "prediction",
                     class_names: list = None) -> str:
    """Scatter of predictions vs. true values (regression) or a normalized
    confusion matrix (classification)."""
    os.makedirs(save_figure_dir, exist_ok=True)
    y_pred = model.predict(X)

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    })

    if task_type == "regression":
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_real, y_pred, color="#1f77b4", alpha=0.7, s=40,
                   edgecolor="white", linewidth=0.5, label="Test Set")

        min_val = min(y_real.min(), y_pred.min())
        max_val = max(y_real.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], color="#d62728",
                linestyle="--", linewidth=2, label="Perfect Prediction")

        r2 = r2_score(y_real, y_pred)
        rmse = np.sqrt(mean_squared_error(y_real, y_pred))
        textstr = f"$R^2 = {r2:.3f}$\n$RMSE = {rmse:.3f}$"

        props = dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="lightgray")
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
                verticalalignment="top", bbox=props)

        ax.set_xlim(min_val - 0.5, max_val + 0.5)
        ax.set_ylim(min_val - 0.5, max_val + 0.5)
        ax.set_xlabel("True Values")
        ax.set_ylabel("Predicted Values")
        ax.set_title("Predictions vs True Values", fontsize=16, pad=15)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower right")

    elif task_type == "classification":
        n_classes = len(np.unique(y_real))
        fig_width = max(8, n_classes * 2.5)
        fig_height = max(7, n_classes * 2.2)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)

        cm = confusion_matrix(y_real, y_pred)
        cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        if class_names is None:
            class_names = [f"Class {i}" for i in range(n_classes)]

        im = ax.imshow(cm_normalized, interpolation='nearest', cmap='Blues')

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=12)

        tick_marks = np.arange(n_classes)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=0, fontsize=12)
        ax.set_yticklabels(class_names, fontsize=12)

        ax.set_xticks(np.arange(n_classes + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n_classes + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linestyle='-', linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)

        thresh = cm_normalized.max() / 2.0
        for i in range(n_classes):
            for j in range(n_classes):
                text_color = "white" if cm_normalized[i, j] > thresh else "black"
                ax.text(j, i, f"{cm_normalized[i, j]:.2f}", ha="center", va="center",
                        fontsize=16, fontweight="bold", color=text_color, zorder=10)
                ax.text(j, i + 0.20, f"({cm[i, j]})", ha="center", va="center",
                        fontsize=13, color=text_color, zorder=10)

        acc = accuracy_score(y_real, y_pred)
        f1_macro = f1_score(y_real, y_pred, average="macro")
        textstr = f"Accuracy = {acc:.3f}\nMacro F1 = {f1_macro:.3f}"

        props = dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="lightgray")
        ax.text(1.28, 0.95, textstr, transform=ax.transAxes, fontsize=13,
                verticalalignment="top", bbox=props)

        ax.set_title("Confusion Matrix (Normalized)", fontsize=18, pad=20)
        ax.set_xlabel("Predicted label", fontsize=16, labelpad=10)
        ax.set_ylabel("True label", fontsize=16, labelpad=10)
        ax.tick_params(top=False, bottom=True, left=True, right=False)
        ax.tick_params(which="minor", top=False, bottom=False, left=False, right=False)
    else:
        raise ValueError(f"Unsupported task type '{task_type}'. Use 'regression' or 'classification'.")

    return save_figure(fig, save_figure_dir, save_figure_name)


# Public entry-point map consumed by server.build() via utils.plot.load_local_plotting.
_plot = {"predictions": plot_predictions}
