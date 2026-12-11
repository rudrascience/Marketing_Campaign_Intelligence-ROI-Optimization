import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, chi2_contingency

def perform_hypothesis_tests(df):
    results = {}
    alpha_adj = 0.05 / 5 # Bonferroni correction
    
    # 1. Campaign Fatigue
    sub_camp = df.loc[df['y'] == 1, 'campaign']
    non_sub_camp = df.loc[df['y'] == 0, 'campaign']
    u_stat, p_camp = mannwhitneyu(sub_camp, non_sub_camp, alternative='two-sided')
    results['Campaign_Fatigue_P_Value'] = p_camp
    
    # 2. Financial Capacity
    sub_bal = df.loc[df['y'] == 1, 'balance']
    non_sub_bal = df.loc[df['y'] == 0, 'balance']
    _, p_bal = mannwhitneyu(sub_bal, non_sub_bal, alternative='two-sided')
    results['Financial_Capacity_P_Value'] = p_bal

    # 3. Previous Campaign Success
    cont_table_pout = pd.crosstab(df['poutcome'], df['y'])
    chi2_pout, p_pout, _, _ = chi2_contingency(cont_table_pout)
    results['Prev_Outcome_P_Value'] = p_pout
    
    # 4. Housing Loan
    cont_table_house = pd.crosstab(df['housing'], df['y'])
    _, p_house, _, _ = chi2_contingency(cont_table_house)
    results['Housing_Loan_P_Value'] = p_house
    
    return results, alpha_adj

if __name__ == '__main__':
    df = pd.read_csv('bank.csv')
    # Mock target for check
    df['y'] = df['y'].map({'yes': 1, 'no': 0})
    test_res, alpha = perform_hypothesis_tests(df)
    print("Hypothesis Tests Computed:", test_res)
