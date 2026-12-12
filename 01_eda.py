import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(file_path: str = "/content/bank.csv") -> pd.DataFrame:
    """
    Loads the bank marketing dataset from a CSV file.
    """
    return pd.read_csv(file_path)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the bank marketing dataset:
    - Replaces 'unknown' string values with np.nan
    - Trims whitespaces and converts string columns to lowercase
    - Maps target 'y' from ('yes', 'no') to (1, 0)
    """
    cleaned_df = df.copy()
    
    # Replace 'unknown' with np.nan
    cleaned_df = cleaned_df.replace("unknown", np.nan)
    cleaned_df = cleaned_df.replace("UNKNOWN", np.nan)
    
    # Clean string column whitespaces and lowercasing
    for col in cleaned_df.select_dtypes(include=["object", "string"]).columns:
        cleaned_df[col] = cleaned_df[col].astype(str).str.strip().str.lower()
        # map back nan strings to true NaN
        cleaned_df[col] = cleaned_df[col].replace("nan", np.nan)
        
    # Map target column to binary if 'y' exists and is categorical
    if "y" in cleaned_df.columns:
        cleaned_df["y"] = cleaned_df["y"].map({"yes": 1, "no": 0})
        
    return cleaned_df

def plot_conversion_rate_by_occupation(df: pd.DataFrame):
    """
    Plots the conversion rate grouped by customer occupation.
    """
    plt.figure(figsize=(12, 5))
    job_conversion = (df.fillna({"job": "unknown"}).groupby("job")["y"].mean() * 100).sort_values(ascending=False)
    sns.barplot(x=job_conversion.index, y=job_conversion.values, palette="husl")
    plt.title("Conversion Rate by Occupation (%)", fontsize=14, fontweight="bold")
    plt.ylabel("Conversion Rate (%)")
    plt.xlabel("Occupation")
    plt.xticks(rotation=45, ha="right")
    for i, v in enumerate(job_conversion.values):
        plt.text(i, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.show()

def plot_conversion_rate_by_education(df: pd.DataFrame):
    """
    Plots the conversion rate grouped by customer education level.
    """
    plt.figure(figsize=(10, 5))
    edu_conversion = (df.fillna({"education": "unknown"}).groupby("education")["y"].mean() * 100).sort_values(ascending=False)
    sns.barplot(x=edu_conversion.index, y=edu_conversion.values, palette="husl")
    plt.title("Conversion Rate by Education (%)", fontsize=14, fontweight="bold")
    plt.ylabel("Conversion Rate (%)")
    plt.xlabel("Education")
    for i, v in enumerate(edu_conversion.values):
        plt.text(i, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.show()

def plot_numerical_distributions(df: pd.DataFrame):
    """
    Plots histograms with KDE curves for the key numerical features.
    """
    numerical_features = [col for col in ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous'] if col in df.columns]
    n_features = len(numerical_features)
    rows = (n_features + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(14, 4 * rows))
    axes = axes.flatten()
    
    for i, feature in enumerate(numerical_features):
        sns.histplot(data=df, x=feature, color="#008080", kde=True, bins=40, ax=axes[i])
        axes[i].set_title(f'Distribution of {feature.title()}', fontweight="bold")
        
    for j in range(n_features, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    plt.show()
