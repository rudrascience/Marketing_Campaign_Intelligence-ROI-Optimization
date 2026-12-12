import numpy as np
import pandas as pd

def calculate_roi(
    y_true: np.ndarray, 
    y_prob: np.ndarray, 
    threshold: float, 
    cost_per_contact: float = 20.0, 
    revenue_per_conversion: float = 1000.0
) -> tuple:
    """
    Calculates campaign financials for a given decision threshold.
    Returns (net_roi, tp, fp, total_cost, total_revenue, targeted_count).
    """
    predictions = (y_prob >= threshold).astype(int)
    tp = int(((y_true == 1) & (predictions == 1)).sum())
    fp = int(((y_true == 0) & (predictions == 1)).sum())
    
    total_cost = (tp + fp) * cost_per_contact
    total_revenue = tp * revenue_per_conversion
    net_roi = total_revenue - total_cost
    targeted_count = tp + fp
    
    return net_roi, tp, fp, total_cost, total_revenue, targeted_count

def find_optimal_threshold(
    y_test: pd.Series,
    y_prob: np.ndarray,
    cost_per_contact: float = 20.0,
    revenue_per_conversion: float = 1000.0
) -> tuple:
    """
    Evaluates a range of thresholds and returns the one maximizing Net ROI,
    along with the full optimization DataFrame.
    """
    thresholds = np.linspace(0.05, 0.90, 86)
    roi_list = []
    y_true = np.asarray(y_test)
    
    for t in thresholds:
        net_roi, tp, fp, total_cost, total_revenue, targeted = calculate_roi(
            y_true, y_prob, t, cost_per_contact, revenue_per_conversion
        )
        roi_list.append({
            "Threshold": round(t, 4),
            "Net_ROI": net_roi,
            "True_Positives_Conversions": tp,
            "False_Positives": fp,
            "Total_Campaign_Cost": total_cost,
            "Total_Revenue": total_revenue,
            "Targeted_Customers": targeted
        })
        
    roi_df = pd.DataFrame(roi_list)
    best_row = roi_df.loc[roi_df["Net_ROI"].idxmax()]
    optimal_threshold = float(best_row["Threshold"])
    max_profit = float(best_row["Net_ROI"])
    
    print(f"Optimal Threshold: {optimal_threshold:.2f}")
    print(f"Expected Test Profit: ${max_profit:,.2f}")
    
    return optimal_threshold, roi_df

def evaluate_budget_scenarios(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    marketing_cost: float = 20.0,
    revenue_per_subscription: float = 1000.0
) -> pd.DataFrame:
    """
    Ranks customers by conversion probability and evaluates fixed campaign sizes.
    """
    test_results = X_test.copy()
    test_results["actual_conversion"] = y_test
    test_results["conversion_probability"] = y_prob
    
    ranked_customers = test_results.sort_values(
        by="conversion_probability", ascending=False
    ).copy()
    
    budget_scenarios = [500, 1000, 2000, 3000, 5000]
    scenario_results = []
    for size in budget_scenarios:
        actual_size = min(size, len(ranked_customers))
        selected = ranked_customers.head(actual_size)
        conversions = selected["actual_conversion"].sum()
        cost = actual_size * marketing_cost
        revenue = conversions * revenue_per_subscription
        profit = revenue - cost
        scenario_results.append({
            "Customers": actual_size,
            "Conversions": conversions,
            "Cost": cost,
            "Revenue": revenue,
            "Profit": profit
        })
    return pd.DataFrame(scenario_results)

def generate_priority_segments(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray
) -> tuple:
    """
    Partitions customers into 4 priority classes using quantile binning.
    Returns the detailed customer DataFrame and the summary statistics.
    """
    test_results = X_test.copy()
    test_results["actual_conversion"] = y_test
    test_results["conversion_probability"] = y_prob
    
    # Sort by propensity scores descending
    test_results = test_results.sort_values(by="conversion_probability", ascending=False)
    
    test_results["priority_segment"] = pd.qcut(
        test_results["conversion_probability"],
        q=4,
        labels=["Low Priority", "Medium Priority", "High Priority", "Very High Priority"]
    )
    
    segment_analysis = (
        test_results.groupby("priority_segment", observed=False).agg(
            customers=("actual_conversion", "count"),
            actual_conversion=("actual_conversion", "sum"),
            average_probability=("conversion_probability", "mean")
        )
    )
    segment_analysis["actual_conversion_rate"] = (
        segment_analysis["actual_conversion"] / segment_analysis["customers"]
    )
    return test_results, segment_analysis

def save_export_datasets(
    customer_df: pd.DataFrame,
    roi_df: pd.DataFrame,
    scenario_df: pd.DataFrame
):
    """
    Saves the processed outputs as clean CSV files for downstream applications like Power BI.
    """
    customer_df.to_csv('customer_priority_list.csv', index=False)
    roi_df.to_csv('roi_optimization_scenarios.csv', index=False)
    scenario_df.to_csv('scenario_budget_scenarios.csv', index=False)
    print("Saved 'customer_priority_list.csv'")
    print("Saved 'roi_optimization_scenarios.csv'")
    print("Saved 'scenario_budget_scenarios.csv'")
