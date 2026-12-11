from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_plots(predictions, best_name, model, feature_names, output_dir="outputs/plots"):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(predictions.index, predictions["actual_close_next"], label="Actual next close")
    ax.plot(predictions.index, predictions["predicted_close_next"], label=f"Predicted ({best_name})", alpha=.8)
    ax.set_title("Actual vs Predicted Next-Day Closing Price"); ax.set_ylabel("Price"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "predictions.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(predictions["actual_return"] * 100, predictions["predicted_return"] * 100, alpha=.5)
    ax.axhline(0, color="grey", lw=.8); ax.axvline(0, color="grey", lw=.8)
    ax.set_xlabel("Actual return (%)"); ax.set_ylabel("Predicted return (%)"); ax.set_title("Predicted vs Actual Returns")
    fig.tight_layout(); fig.savefig(out / "returns_scatter.png", dpi=150); plt.close(fig)

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance = np.abs(np.ravel(model.coef_))
    else:
        return
    order = np.argsort(importance)[-15:]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(np.array(feature_names)[order], np.array(importance)[order])
    ax.set_title(f"Feature Importance ({best_name})"); fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)
