import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

def calculate_business_roi(y_true, y_probs, threshold=0.05, cost=20, benefit=1000):
    preds = (y_probs >= threshold).astype(int)
    tp = np.sum((y_true == 1) & (preds == 1))
    fp = np.sum((y_true == 0) & (preds == 1))
    
    total_revenue = tp * benefit
    total_cost = (tp + fp) * cost
    net_roi = total_revenue - total_cost
    
    return net_roi, tp, fp

if __name__ == '__main__':
    print("Evaluation modules successfully imported.")
