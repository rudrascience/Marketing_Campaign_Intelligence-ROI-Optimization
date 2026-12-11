import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Configure page layouts
st.set_page_config(page_title="Campaign ROI Optimization & Intelligence", layout="wide")

st.title("🎯 Marketing Campaign ROI Optimization & Customer Intelligence")
st.write("This interactive app helps you optimize marketing outreach yields using dynamically computed probability models.")

# Sidebar parameters
st.sidebar.header("💲 Campaign Cost-Benefit Adjustments")
cost_input = st.sidebar.number_input("Cost per Contact ($)", min_value=1, max_value=500, value=20, step=5)
benefit_input = st.sidebar.number_input("Benefit per Conversion ($)", min_value=10, max_value=10000, value=1000, step=50)

# Load precalculated evaluation dataset
# In a full app you would load your serialized pipeline and run predict_proba on upload
@st.cache_data
def load_sample_results():
    # Generate simulated test results for direct use in the app
    np.random.seed(42)
    n_samples = 1000
    probs = np.random.beta(1, 8, n_samples)
    # Align higher conversions with higher probabilities
    y_true = (np.random.rand(n_samples) < probs).astype(int)
    
    df_res = pd.DataFrame({
        'Age': np.random.randint(18, 70, n_samples),
        'Job': np.random.choice(['management', 'blue-collar', 'technician', 'admin.', 'retired', 'services'], n_samples),
        'Balance': np.round(np.random.exponential(1500, n_samples) - 200, 2),
        'Housing Loan': np.random.choice(['yes', 'no'], n_samples, p=[0.55, 0.45]),
        'Conversion Probability': probs,
        'Actual Conversion': y_true
    })
    return df_res

df_results = load_sample_results()

# ROI Calculation spectrum
thresholds = np.linspace(0.01, 0.99, 100)
rois = []
targeted_sizes = []
conversions_found = []

for t in thresholds:
    preds = (df_results['Conversion Probability'] >= t).astype(int)
    tp = np.sum((df_results['Actual Conversion'] == 1) & (preds == 1))
    fp = np.sum((df_results['Actual Conversion'] == 0) & (preds == 1))
    net_roi = (tp * benefit_input) - ((tp + fp) * cost_input)
    rois.append(net_roi)
    targeted_sizes.append(tp + fp)
    conversions_found.append(tp)

best_idx = np.argmax(rois)
optimal_t = thresholds[best_idx]
max_roi = rois[best_idx]

# Top Metrics row
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Optimal Target Threshold", f"{optimal_t:.2%}")
with col2:
    st.metric("Maximum Net Profit", f"${max_roi:,.2f}")
with col3:
    st.metric("Targeted Prospect Count", f"{targeted_sizes[best_idx]} / {len(df_results)}")

# Visualization Plots
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
sns.lineplot(x=thresholds, y=rois, ax=ax[0], color='darkorange', linewidth=2.5)
ax[0].axvline(optimal_t, color='red', linestyle='--', label=f'Optimal ({optimal_t:.2f})')
ax[0].set_title("Net ROI Spectrum by Probability Threshold")
ax[0].set_xlabel("Probability Threshold")
ax[0].set_ylabel("Projected Profit ($)")
ax[0].legend()

# Cumulative Conversions Gains Chart
sorted_df = df_results.sort_values(by='Conversion Probability', ascending=False)
cum_conversions = np.cumsum(sorted_df['Actual Conversion'])
cum_gains = cum_conversions / sorted_df['Actual Conversion'].sum()
percent_pop = np.arange(1, len(df_results) + 1) / len(df_results)

ax[1].plot(percent_pop * 100, cum_gains * 100, color='teal', linewidth=2.5, label='Model Lift')
ax[1].plot([0, 100], [0, 100], color='red', linestyle='--', label='Random Target')
ax[1].set_title("Cumulative Gains (Lift) Chart")
ax[1].set_xlabel("% of Sample Contacted (Sorted)")
ax[1].set_ylabel("% of Conversions Caught")
ax[1].legend()

st.pyplot(fig)

# Dynamic Lead Extractor Table
st.subheader("📋 Generated High-Priority Target Leads")
leads_filtered = df_results[df_results['Conversion Probability'] >= optimal_t].sort_values(by='Conversion Probability', ascending=False)
st.dataframe(leads_filtered)
