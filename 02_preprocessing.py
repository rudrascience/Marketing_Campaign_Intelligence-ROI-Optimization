import pandas as pd
import numpy as np

def clean_and_prepare_data(file_path):
    df = pd.read_csv(file_path)
    
    # Standardize spaces and lower casing
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip().str.lower()
    
    # Map target variable safely
    df['y'] = df['y'].map({'yes': 1, 'no': 0})
    
    # Drop 'default' and fill missing values for categorical features
    if 'default' in df.columns:
        df = df.drop(columns=['default'])
        
    df['job'] = df['job'].fillna(method='ffill')
    df['education'] = df['education'].fillna(method='ffill')
    
    return df

if __name__ == '__main__':
    cleaned_df = clean_and_prepare_data('bank.csv')
    print(f"Data Preprocessing complete. Shape: {cleaned_df.shape}")
