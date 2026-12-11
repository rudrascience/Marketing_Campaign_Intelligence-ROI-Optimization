import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

def build_and_train_pipeline(df):
    X = df.drop(columns=['y', 'duration'], errors='ignore')
    y = df['y'].astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )
    
    neg, pos = np.bincount(y_train)
    scale_pos_weight = neg / pos
    
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    
    pipeline = Pipeline(steps=[('prep', preprocessor), ('model', clf)])
    pipeline.fit(X_train, y_train)
    
    return pipeline, X_test, y_test

if __name__ == '__main__':
    from preprocessing import clean_and_prepare_data
    df = clean_and_prepare_data('bank.csv')
    pipe, X_t, y_t = build_and_train_pipeline(df)
    print("Model pipeline fitted successfully.")
