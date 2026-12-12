import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    calibration_curve
)

def evaluate_model_performance(y_test, y_prob) -> dict:
    """
    Computes and prints standard evaluation metrics:
    ROC-AUC, PR-AUC, and Brier Loss.
    """
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    
    print(f"Test ROC-AUC:    {roc_auc:.4f}")
    print(f"Test PR-AUC:     {pr_auc:.4f}")
    print(f"Test Brier Loss: {brier:.4f}")
    
    return {"ROC-AUC": roc_auc, "PR-AUC": pr_auc, "Brier Loss": brier}

def plot_evaluation_dashboard(y_test, y_prob):
    """
    Generates and displays a 2x2 dashboard containing:
    - Panel A: ROC Curve
    - Panel B: Precision-Recall Curve
    - Panel C: Calibration Curve
    - Panel D: Cumulative Gains Curve
    """
    y_true = np.asarray(y_test)
    
    # 1. Compute curves
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    baseline_rate = y_true.mean()
    
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    brier = brier_score_loss(y_true, y_prob)
    
    sorted_indices = np.argsort(y_prob)[::-1]
    y_sorted = y_true[sorted_indices]
    cum_positives = np.cumsum(y_sorted) / y_true.sum()
    pct_population = np.arange(1, len(y_true) + 1) / len(y_true)
    
    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    plt.subplots_adjust(hspace=0.32, wspace=0.25)
    
    # Panel A: ROC Curve
    ax1 = axes[0, 0]
    ax1.plot(fpr, tpr, color="#008080", lw=2.5, label=f"Calibrated XGBoost (AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Random Classifier (AUC = 0.50)")
    ax1.set_title("A. ROC Curve (Discrimination)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)
    
    # Panel B: Precision-Recall Curve
    ax2 = axes[0, 1]
    ax2.plot(recall, precision, color="#D95F02", lw=2.5, label=f"Calibrated XGBoost (PR-AUC = {pr_auc:.4f})")
    ax2.axhline(baseline_rate, color="gray", lw=1.2, linestyle="--", label=f"No-Skill Baseline ({baseline_rate:.3f})")
    ax2.set_title("B. Precision-Recall Curve (Imbalanced Focus)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)
    
    # Panel C: Reliability / Calibration Curve
    ax3 = axes[1, 0]
    ax3.plot(prob_pred, prob_true, marker="o", color="#7570B3", lw=2.5, label=f"Model Calibration (Brier = {brier:.4f})")
    ax3.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Perfectly Calibrated")
    ax3.set_title("C. Calibration Curve (Probability Reliability)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Mean Predicted Probability")
    ax3.set_ylabel("Observed Conversion Fraction")
    ax3.legend(loc="upper left")
    ax3.grid(True, alpha=0.3)
    
    # Panel D: Cumulative Gains Curve
    ax4 = axes[1, 1]
    ax4.plot(pct_population * 100, cum_positives * 100, color="#1B9E77", lw=2.5, label="Model Targeting")
    ax4.plot([0, 100], [0, 100], color="gray", lw=1.2, linestyle="--", label="Random Calling")
    top_20_idx = int(0.20 * len(y_true))
    capture_at_20 = cum_positives[top_20_idx] * 100
    ax4.axvline(20, color="red", linestyle=":", lw=1.5)
    ax4.scatter([20], [capture_at_20], color="red", zorder=5, label=f"Top 20% Calls = {capture_at_20:.1f}% Conversions")
    ax4.set_title("D. Cumulative Gains Curve (Campaign Efficiency)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Percentage of Customers Contacted (%)")
    ax4.set_ylabel("Percentage of Total Subscribers Captured (%)")
    ax4.legend(loc="lower right")
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle("Holdout Test Set: Comprehensive Model Evaluation Dashboard", fontsize=15, fontweight="bold", y=0.98)
    plt.show()

def plot_shap_interpretability(calibrated_model, X_test, num_cols: list, cat_cols: list):
    """
    Performs local and global interpretability using SHAP values.
    Retrieves the base estimator from CalibratedClassifierCV pipelines.
    """
    # Access final pipeline inside the list of estimators
    first_estimator = calibrated_model.calibrated_classifiers_[0].estimator
    preprocessor = first_estimator.named_steps["preprocessor"]
    xgb_model = first_estimator.named_steps["model"]
    
    X_test_preprocessed = preprocessor.transform(X_test)
    
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        feature_names = num_cols + [f"cat__{c}" for c in cat_cols]
        
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer(X_test_preprocessed)
    shap_values.feature_names = feature_names
    
    # Generate Waterfall Plot for the first test instance
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[0], max_display=12, show=False)
    plt.title("SHAP Waterfall Plot: First Instance Influence", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()
    
    # Generate Beeswarm Plot for global feature importance
    plt.figure(figsize=(12, 8))
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("SHAP Beeswarm Plot: Global Feature Influence", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()
