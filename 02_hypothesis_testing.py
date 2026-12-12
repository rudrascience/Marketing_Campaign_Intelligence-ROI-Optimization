import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
from statsmodels.stats.multitest import multipletests

def run_hypothesis_tests(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """
    Consolidates and executes the four core marketing and financial hypotheses:
    1. Campaign Fatigue (Mann-Whitney U on 'campaign')
    2. Financial Capacity (Mann-Whitney U on 'balance')
    3. Previous Campaign Success (Chi-Square on 'poutcome')
    4. Housing Loan Liability (Chi-Square on 'housing')
    
    Applies Holm-Bonferroni multi-test correction to the raw p-values.
    Returns a DataFrame containing the hypotheses, test statistics, adjusted p-values, and decisions.
    """
    # Create temporary combined dataframe to avoid test-set leakage
    train_eda = X_train.copy()
    train_eda["y"] = y_train.values

    # 1. Campaign Fatigue
    sub_camp = train_eda.loc[train_eda["y"] == 1, "campaign"]
    non_camp = train_eda.loc[train_eda["y"] == 0, "campaign"]
    u_camp, p_camp = mannwhitneyu(sub_camp, non_camp, alternative="two-sided")

    # 2. Financial Capacity
    sub_bal = train_eda.loc[train_eda["y"] == 1, "balance"]
    non_bal = train_eda.loc[train_eda["y"] == 0, "balance"]
    u_bal, p_bal = mannwhitneyu(sub_bal, non_bal, alternative="two-sided")

    # 3. Previous Campaign Success
    poutcome_col = train_eda["poutcome"].fillna("unknown")
    ct_pout = pd.crosstab(poutcome_col, train_eda["y"])
    chi2_pout, p_pout, _, _ = chi2_contingency(ct_pout)

    # 4. Housing Loan Liability
    ct_house = pd.crosstab(train_eda["housing"], train_eda["y"])
    chi2_house, p_house, _, _ = chi2_contingency(ct_house)

    # Apply Holm-Bonferroni correction
    raw_pvals = [p_camp, p_bal, p_pout, p_house]
    reject, adj_pvals, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")

    # Structure the results
    hypotheses_data = [
        {
            "Topic": "Campaign Fatigue",
            "Null Hypothesis (H0)": "Number of campaign contacts is same for subscribers and non-subscribers.",
            "Alternative Hypothesis (H1)": "Number of campaign contacts differs significantly between subscribers and non-subscribers.",
            "Test Statistic": f"U = {u_camp:,.1f}",
            "Raw P-Value": p_camp,
            "Adjusted P-Value": adj_pvals[0],
            "Reject H0": reject[0],
            "Decision": "Accept H1: Significant difference in contacts." if reject[0] else "Accept H0: No significant difference."
        },
        {
            "Topic": "Financial Capacity",
            "Null Hypothesis (H0)": "Account balance distribution is the same for subscribers and non-subscribers.",
            "Alternative Hypothesis (H1)": "Account balance distribution differs significantly between subscribers and non-subscribers.",
            "Test Statistic": f"U = {u_bal:,.1f}",
            "Raw P-Value": p_bal,
            "Adjusted P-Value": adj_pvals[1],
            "Reject H0": reject[1],
            "Decision": "Accept H1: Significant difference in balances." if reject[1] else "Accept H0: No significant difference."
        },
        {
            "Topic": "Previous Campaign Success",
            "Null Hypothesis (H0)": "Subscription is independent of previous campaign outcome.",
            "Alternative Hypothesis (H1)": "Subscription depends significantly on previous campaign outcome.",
            "Test Statistic": f"Chi2 = {chi2_pout:.2f}",
            "Raw P-Value": p_pout,
            "Adjusted P-Value": adj_pvals[2],
            "Reject H0": reject[2],
            "Decision": "Accept H1: Subscription depends significantly on outcome." if reject[2] else "Accept H0: Independent."
        },
        {
            "Topic": "Housing Loan Liability",
            "Null Hypothesis (H0)": "Subscription is independent of having a housing loan.",
            "Alternative Hypothesis (H1)": "Subscription depends significantly on having a housing loan.",
            "Test Statistic": f"Chi2 = {chi2_house:.2f}",
            "Raw P-Value": p_house,
            "Adjusted P-Value": adj_pvals[3],
            "Reject H0": reject[3],
            "Decision": "Accept H1: Subscription depends significantly on housing loan." if reject[3] else "Accept H0: Independent."
        }
    ]

    return pd.DataFrame(hypotheses_data)
