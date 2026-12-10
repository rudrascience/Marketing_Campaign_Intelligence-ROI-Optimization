**Marketing Campaign Intelligence - ROI Optimization**

Technologies: Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, SQL, Streamlit.

- Developed an end-to-end marketing conversion prediction system using 41K+ customer campaign records to identify high-propensity customers.
- Engineered customer and campaign-related features and implemented leakage-aware preprocessing and chronological model validation.
- Built and compared Logistic Regression, Random Forest, and XGBoost classification models using ROC-AUC, PR-AUC, Precision, Recall, and F1-score.
- Developed customer propensity scoring to prioritize marketing leads based on predicted conversion probability.
- Implemented SHAP-based explainability to interpret model predictions and identify influential customer and campaign characteristics.
- Built a marketing budget allocation and ROI simulation framework to evaluate campaign targeting strategies under different budget scenarios.
- Developed an interactive Streamlit dashboard for customer intelligence, campaign performance analysis, and conversion prediction.

```
|__ load bank.csv
|__ inspection - info, statistical summary, null values, unknown values, duplicate values
|__ data cleaning - drop duplicates, whitespace trim & encode target variable,
|__ EDA (read_only): target distribution; conversion rate by age, education, occupation, poutcome; univariate, bivariate, multivariate analysis;
