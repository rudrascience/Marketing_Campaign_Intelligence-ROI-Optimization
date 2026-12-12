import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies domain-specific row-level feature engineering to the bank dataset:
    - Flags if customer was previously contacted
    - Replaces -1 pdays sentinel value with NaN
    - Flags if customer has a negative balance
    - Computes contact intensity ratio
    - Groups age into descriptive categories
    - Drops raw 'pdays' and 'default' (low variance) columns
    """
    model_df = df.copy()
    
    # Feature Engineering steps
    model_df["was_previously_contacted"] = (model_df["pdays"] != -1).astype(int)
    model_df["pdays_clean"] = model_df["pdays"].replace(-1, np.nan)
    model_df["has_negative_balance"] = (model_df["balance"] < 0).astype(int)
    model_df["contact_intensity_ratio"] = model_df["campaign"] / (model_df["previous"] + 1)
    model_df["age_group"] = pd.cut(
        model_df["age"], 
        bins=[17, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "55+"]
    )
    
    # Drop unnecessary/low variance/raw columns
    model_df = model_df.drop(columns=["pdays", "default"], errors="ignore")
    
    return model_df

def build_preprocessing_pipeline(num_cols, cat_cols) -> ColumnTransformer:
    """
    Builds a robust preprocessor for scaling numericals and encoding categoricals
    free of test-set leakage.
    """
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols)
        ],
        remainder="drop"
    )
    return preprocessor

def build_and_train_calibrated_model(
    X_train: pd.DataFrame, 
    y_train: pd.Series,
    num_cols: list,
    cat_cols: list
) -> CalibratedClassifierCV:
    """
    Assembles the preprocessing pipeline, initializes the XGBoost base estimator,
    wraps with CalibratedClassifierCV using isotonic calibration, and fits the pipeline.
    """
    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)
    
    # Base XGBoost estimator configuration
    xgb_model = XGBClassifier(
        n_estimators=300, 
        max_depth=4, 
        learning_rate=0.05,
        subsample=0.8, 
        colsample_bytree=0.8,
        eval_metric="logloss", 
        random_state=42
    )
    
    final_base_pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", xgb_model)
    ])
    
    # Calibrate probability predictions using isotonic regression
    calibrated_clf = CalibratedClassifierCV(
        estimator=final_base_pipe,
        method="isotonic", 
        cv=5
    )
    
    calibrated_clf.fit(X_train, y_train)
    return calibrated_clf
