import sys
import os
from pathlib import Path

# Dynamic relative path discovery wrapper to fix ModuleNotFoundError in Streamlit Community Cloud
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import streamlit as st
import pandas as pd
import numpy as np

# Graceful import of Plotly
try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Import our custom package modules safely after path resolution
from src.eda import clean_data, load_data
from src.model_pipeline import engineer_features, build_and_train_calibrated_model
from src.marketing_optimization import generate_priority_segments, find_optimal_threshold, calculate_roi

# 1. Page Config
st.set_page_config(
    page_title="Bank Marketing Campaign Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 Bank Marketing Campaign Analytics Dashboard")
st.markdown("Interactive lead profiling interface evaluating customer demographics, account balances, and campaign performance.")

# 2. Data Loading
@st.cache_data
def get_clean_data():
    raw_df = load_data("/content/bank.csv")
    return clean_data(raw_df)

try:
    df = get_clean_data()

    # 3. Sidebar Filtering
    st.sidebar.header("⚙️ Filters")

    job_options = ["All"] + list(df["job"].dropna().unique())
    selected_job = st.sidebar.selectbox("Occupation / Job", job_options)

    edu_options = ["All"] + list(df["education"].dropna().unique())
    selected_edu = st.sidebar.selectbox("Education Level", edu_options)

    housing_options = ["All"] + list(df["housing"].dropna().unique())
    selected_housing = st.sidebar.selectbox("Has Housing Loan?", housing_options)

    # Apply Filters
    filtered_df = df.copy()
    if selected_job != "All":
        filtered_df = filtered_df[filtered_df["job"] == selected_job]
    if selected_edu != "All":
        filtered_df = filtered_df[filtered_df["education"] == selected_edu]
    if selected_housing != "All":
        filtered_df = filtered_df[filtered_df["housing"] == selected_housing]

    # 4. Top KPI Summary Cards
    st.subheader("📈 Key Performance Indicators")
    col1, col2, col3 = st.columns(3)

    total_customers = len(filtered_df)
    avg_balance = filtered_df["balance"].mean() if "balance" in filtered_df.columns else 0.0
    conversion_rate = (filtered_df["y"].mean() * 100) if "y" in filtered_df.columns else 0.0

    col1.metric("Filtered Customers", f"{total_customers:,}")
    col2.metric("Average Account Balance", f"${avg_balance:,.2f}")
    col3.metric("Observed Conversion Rate", f"{conversion_rate:.2f}%")

    # 5. Visualizations Section
    st.divider()
    tab_demographics, tab_campaign = st.tabs(["👥 Demographics & Balances", "📊 Campaign Performance (EDA)"])

    with tab_demographics:
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("🏦 Average Balance by Job Title")
            job_balances = filtered_df.groupby("job")["balance"].mean().reset_index().sort_values(by="balance", ascending=False)

            if PLOTLY_AVAILABLE:
                fig_bal = px.bar(job_balances, x="job", y="balance", template="plotly_dark", color="balance")
                st.plotly_chart(fig_bal, use_container_width=True)
            else:
                st.warning("Plotly is not installed. Falling back to native bar chart.")
                st.bar_chart(job_balances.set_index("job")["balance"])

        with col_right:
            st.subheader("🎓 Subscription Breakdown by Education")
            edu_conversions = filtered_df.groupby("education")["y"].mean().reset_index()
            edu_conversions["y"] *= 100

            if PLOTLY_AVAILABLE:
                fig_edu = px.bar(edu_conversions, x="education", y="y", template="plotly_dark", labels={"y": "Conversion Rate (%)"})
                st.plotly_chart(fig_edu, use_container_width=True)
            else:
                st.warning("Plotly is not installed. Falling back to native bar chart.")
                st.bar_chart(edu_conversions.set_index("education")["y"])

    with tab_campaign:
        st.subheader("📝 Customer Campaign Records")
        st.write("Below is a preview of the filtered client dataset with basic columns.")
        st.dataframe(filtered_df[["age", "job", "balance", "housing", "campaign", "y"]].head(15), use_container_width=True)

except Exception as e:
    st.error(f"An error occurred while compiling the dashboard layout: {e}")
import sys
import os
from pathlib import Path

# Dynamic relative path discovery wrapper to fix ModuleNotFoundError in Streamlit Community Cloud
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import streamlit as st
import pandas as pd
import numpy as np

# Graceful import of Plotly
try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Import our custom package modules safely after path resolution
from src.eda import clean_data, load_data
from src.model_pipeline import engineer_features, build_and_train_calibrated_model
from src.marketing_optimization import generate_priority_segments, find_optimal_threshold, calculate_roi

# 1. Page Config
st.set_page_config(
    page_title="Bank Marketing Campaign Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 Bank Marketing Campaign Analytics Dashboard")
st.markdown("Interactive lead profiling interface evaluating customer demographics, account balances, and campaign performance.")

# 2. Data Loading
@st.cache_data
def get_clean_data():
    raw_df = load_data("/content/bank.csv")
    return clean_data(raw_df)

try:
    df = get_clean_data()

    # 3. Sidebar Filtering
    st.sidebar.header("⚙️ Filters")

    job_options = ["All"] + list(df["job"].dropna().unique())
    selected_job = st.sidebar.selectbox("Occupation / Job", job_options)

    edu_options = ["All"] + list(df["education"].dropna().unique())
    selected_edu = st.sidebar.selectbox("Education Level", edu_options)

    housing_options = ["All"] + list(df["housing"].dropna().unique())
    selected_housing = st.sidebar.selectbox("Has Housing Loan?", housing_options)

    # Apply Filters
    filtered_df = df.copy()
    if selected_job != "All":
        filtered_df = filtered_df[filtered_df["job"] == selected_job]
    if selected_edu != "All":
        filtered_df = filtered_df[filtered_df["education"] == selected_edu]
    if selected_housing != "All":
        filtered_df = filtered_df[filtered_df["housing"] == selected_housing]

    # 4. Top KPI Summary Cards
    st.subheader("📈 Key Performance Indicators")
    col1, col2, col3 = st.columns(3)

    total_customers = len(filtered_df)
    avg_balance = filtered_df["balance"].mean() if "balance" in filtered_df.columns else 0.0
    conversion_rate = (filtered_df["y"].mean() * 100) if "y" in filtered_df.columns else 0.0

    col1.metric("Filtered Customers", f"{total_customers:,}")
    col2.metric("Average Account Balance", f"${avg_balance:,.2f}")
    col3.metric("Observed Conversion Rate", f"{conversion_rate:.2f}%")

    # 5. Visualizations Section
    st.divider()
    tab_demographics, tab_campaign = st.tabs(["👥 Demographics & Balances", "📊 Campaign Performance (EDA)"])

    with tab_demographics:
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("🏦 Average Balance by Job Title")
            job_balances = filtered_df.groupby("job")["balance"].mean().reset_index().sort_values(by="balance", ascending=False)

            if PLOTLY_AVAILABLE:
                fig_bal = px.bar(job_balances, x="job", y="balance", template="plotly_dark", color="balance")
                st.plotly_chart(fig_bal, use_container_width=True)
            else:
                st.warning("Plotly is not installed. Falling back to native bar chart.")
                st.bar_chart(job_balances.set_index("job")["balance"])

        with col_right:
            st.subheader("🎓 Subscription Breakdown by Education")
            edu_conversions = filtered_df.groupby("education")["y"].mean().reset_index()
            edu_conversions["y"] *= 100

            if PLOTLY_AVAILABLE:
                fig_edu = px.bar(edu_conversions, x="education", y="y", template="plotly_dark", labels={"y": "Conversion Rate (%)"})
                st.plotly_chart(fig_edu, use_container_width=True)
            else:
                st.warning("Plotly is not installed. Falling back to native bar chart.")
                st.bar_chart(edu_conversions.set_index("education")["y"])

    with tab_campaign:
        st.subheader("📝 Customer Campaign Records")
        st.write("Below is a preview of the filtered client dataset with basic columns.")
        st.dataframe(filtered_df[["age", "job", "balance", "housing", "campaign", "y"]].head(15), use_container_width=True)

except Exception as e:
    st.error(f"An error occurred while compiling the dashboard layout: {e}")
