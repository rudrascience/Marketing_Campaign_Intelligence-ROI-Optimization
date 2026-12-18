# 📊 Marketing Campaign Intelligence & ROI Optimization

### An End-to-End Machine Learning Framework for Customer Conversion Prediction, Marketing Intelligence, and Budget Optimization

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-LightGBM-green)
![Analytics](https://img.shields.io/badge/Analytics-Marketing%20Intelligence-orange)
![Status](https://img.shields.io/badge/Project-Research%20%26%20Development-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

![Dataset Link](https://img.shields.io/badge/DatasetLink-purple)[(https://archive.ics.uci.edu/dataset/222/bank+marketing)]

## 1. Project Overview

Marketing Campaign Intelligence & ROI Optimization is an end-to-end data science project designed to help financial institutions improve their direct marketing effectiveness through predictive analytics, customer intelligence, and financial optimization.

The project uses customer demographics, financial information, previous campaign interactions, and economic indicators to predict the probability of customers subscribing to a bank term-deposit product.

The predicted probabilities are subsequently used to prioritize customers, estimate expected conversions, simulate marketing budgets, and evaluate campaign economics.

The project integrates:

- Exploratory Data Analysis (EDA)
- Data Cleaning and Validation
- Statistical Hypothesis Testing
- Feature Engineering
- Machine Learning
- Hyperparameter Optimization
- Model Evaluation
- SHAP Explainability
- Customer Propensity Modeling
- Marketing Campaign Economics
- ROI Optimization
- Budget Scenario Simulation

**Primary objective:** Transform historical marketing campaign data into actionable customer intelligence and financially informed marketing decisions.

---

## 2. Business Problem

Traditional marketing campaigns frequently allocate similar resources to customers with significantly different subscription probabilities.

This creates several challenges:

1. Marketing teams spend resources contacting customers who are unlikely to subscribe.
2. High-potential customers may not receive sufficient attention.
3. Repeated campaign interactions can increase operational costs.
4. Limited marketing budgets make universal customer targeting inefficient.
5. Marketing managers lack a consistent framework for estimating expected campaign profitability.

### Business Question

How can a financial institution identify customers with a higher probability of subscribing to a term deposit and allocate its marketing budget more efficiently?

### Proposed Solution

Develop a machine learning-based customer intelligence system that:

1. Predicts individual customer subscription probabilities.
2. Identifies high-propensity customer segments.
3. Prioritizes customers based on predicted conversion probability.
4. Estimates expected campaign conversions.
5. Evaluates different marketing budget scenarios.
6. Calculates expected revenue, profit, and ROI.
7. Provides explainable insights into customer conversion behavior.

---

## 3. Project Objectives

| Objective | Description |
|---|---|
| Customer Intelligence | Understand customer characteristics and behavior |
| Data Quality | Identify missing values, unknown categories, and inconsistencies |
| Statistical Analysis | Investigate relationships between customer characteristics and subscriptions |
| Feature Engineering | Develop meaningful predictive features |
| Predictive Modeling | Compare machine learning classification approaches |
| Model Optimization | Identify an effective predictive model |
| Model Explainability | Understand important subscription drivers using SHAP |
| Customer Prioritization | Rank customers by subscription propensity |
| Budget Optimization | Simulate different campaign expenditure scenarios |
| ROI Analysis | Estimate campaign profitability and financial efficiency |

---

## 4. Dataset Description

The project uses the Bank Marketing dataset, which contains information about customers contacted during direct marketing campaigns conducted by a banking institution.

The target variable represents whether a customer subscribed to the bank's term-deposit product.

**Dataset file:** `bank.csv`

### Target Variable

| Variable | Description | Encoding |
|---|---|---|
| `y` | Customer subscription outcome | 1 = Yes, 0 = No |

### Feature Description

| Feature | Description |
|---|---|
| age | Customer age |
| job | Customer occupation |
| marital | Marital status |
| education | Education qualification |
| default | Credit default status |
| balance | Average yearly account balance |
| housing | Housing loan status |
| loan | Personal loan status |
| contact | Contact communication type |
| day | Day of the month of the last contact |
| month | Month of the last contact |
| duration | Duration of the last contact in seconds |
| campaign | Number of contacts during the current campaign |
| pdays | Days since previous campaign contact |
| previous | Number of previous campaign contacts |
| poutcome | Outcome of the previous marketing campaign |
| emp.var.rate | Employment variation rate |
| cons.price.idx | Consumer price index |
| cons.conf.idx | Consumer confidence index |
| euribor3m | Euribor three-month rate |
| nr.employed | Number of employees indicator |

**Important:** Dataset variants differ in their record counts and available columns. The project evaluates 6,179 test customers in its recorded ROI notebook output. This is the test population, not the total original dataset size.

---

## 5. Project Workflow

The project is organized into five sequential Jupyter notebooks.

| Notebook | Name | Main Activities |
|---|---|---|
| 01 | EDA | Data inspection, cleaning, visualization, and customer behavior analysis |
| 02 | Hypothesis Testing | Statistical significance testing and campaign behavior analysis |
| 03 | Feature Engineering | Feature transformation, creation, and preprocessing |
| 04 | Model Training & Hyperparameter Tuning | Model comparison, training, optimization, and evaluation |
| 05 | ROI & Campaign Economics | Customer prioritization, expected revenue, profit, and budget optimization |

### End-to-End Architecture

```text
              RAW BANK MARKETING DATA
                        |
                        v
                DATA EXPLORATION
                        |
                        v
                DATA CLEANING
                        |
                        v
              HYPOTHESIS TESTING
                        |
                        v
              FEATURE ENGINEERING
                        |
                        v
             DATA PREPROCESSING
                        |
                        v
              MODEL DEVELOPMENT
                        |
             +----------+----------+
             |          |          |
             v          v          v
          Logistic   Random     Gradient
         Regression  Forest     Boosting
             |          |          |
             +----------+----------+
                        |
                        v
               MODEL OPTIMIZATION
                        |
                        v
              MODEL EVALUATION
                        |
                        v
              SHAP EXPLAINABILITY
                        |
                        v
             CUSTOMER PROPENSITY
                    SCORING
                        |
                        v
             CUSTOMER PRIORITIZATION
                        |
                        v
              ROI OPTIMIZATION
                        |
                        v
              BUDGET SIMULATION
                        |
                        v
             BUSINESS RECOMMENDATIONS
```

---

## 6. Exploratory Data Analysis

The EDA notebook investigates customer demographics, financial characteristics, campaign interactions, and subscription behavior.

### Analysis Areas

- Dataset dimensions and structure.
- Data types and descriptive statistics.
- Missing-value analysis.
- Unknown-value analysis.
- Duplicate-record analysis.
- Target-class distribution.
- Customer age distribution.
- Job and education analysis.
- Marital status distribution.
- Financial characteristics.
- Campaign contact frequency.
- Previous campaign outcomes.
- Subscription patterns across customer segments.

### Business Questions

1. Which customer groups demonstrate higher subscription rates?
2. Does previous campaign success influence future subscription behavior?
3. How does customer occupation relate to subscription probability?
4. How do financial and demographic characteristics differ between subscribers and non-subscribers?
5. How does campaign contact frequency relate to customer behavior?

---

## 7. Statistical Hypothesis Testing

The statistical analysis investigates relationships between campaign characteristics and customer subscription outcomes.

The documented hypothesis tests include:

| Business Hypothesis | Statistical Test |
|---|---|
| Campaign contact frequency differs between subscription groups | Mann-Whitney U |
| Financial balance differs between subscription groups | Mann-Whitney U |
| Previous campaign outcome is associated with subscription | Chi-square |
| Housing loan status is associated with subscription | Chi-square |

### Multiple Testing Correction

The project applies Holm-Bonferroni correction to account for multiple hypothesis testing.

This reduces the risk of incorrectly identifying statistically significant findings when multiple hypotheses are evaluated.

### Statistical Interpretation

The analysis considers:

- Statistical significance.
- P-values.
- Group comparisons.
- Differences in customer behavior.
- Marketing implications.

Statistical association should not be interpreted as proof of causation.

---

## 8. Feature Engineering

Feature engineering transforms raw customer and campaign variables into features that better represent customer behavior.

Examples of engineered features include:

| Feature | Business Interpretation |
|---|---|
| previously_contacted | Indicates whether the customer was contacted previously |
| days_since_previous_contact | Measures the time since previous contact |
| previous_campaign_success | Indicates a successful previous campaign outcome |
| has_previous_campaign | Identifies customers with previous campaign history |
| campaign_log1p | Log-transformed campaign contact frequency |
| previous_log1p | Log-transformed previous contact count |
| age_group | Customer age segmentation |
| campaign_intensity | Categorizes campaign contact intensity |

The modeling workflow also incorporates numerical and categorical preprocessing.

### Preprocessing Techniques

- Missing-value imputation.
- Categorical encoding.
- Numerical scaling where applicable.
- Feature transformation.
- Training/inference preprocessing consistency.

**Prediction-time consideration:** The `duration` feature is known only after a marketing interaction. It must be excluded when the business objective is to score customers before making contact.

---

## 9. Machine Learning Modeling

The modeling workflow evaluates classification approaches for predicting customer subscription.

### Candidate Models

| Model | Purpose |
|---|---|
| Logistic Regression | Interpretable baseline |
| Random Forest | Nonlinear ensemble learning |
| XGBoost | Gradient boosting |
| LightGBM | Efficient gradient boosting |
| CatBoost | Categorical-feature-oriented boosting |

The ROI notebook's recorded model metadata identifies **Tuned LightGBM** as the selected model.

### Selected Model

**Tuned LightGBM Classifier**

LightGBM is a gradient-boosting framework designed for efficient training on structured/tabular datasets.

It supports nonlinear relationships and complex interactions between customer and campaign characteristics.

### Recorded Model Configuration

The downstream ROI notebook loads the trained model through a serialized Joblib artifact.

The recorded model metadata identifies:

| Parameter | Value |
|---|---|
| Selected model | Tuned LightGBM |
| Model type | `lightgbm.sklearn.LGBMClassifier` |
| Decision threshold | 0.6432159573246183 |
| Random state used in ROI notebook | 42 |

The complete optimized LightGBM hyperparameter configuration should be taken from the model-training notebook or saved experiment metadata rather than inferred from the downstream prediction notebook.

---

## 10. Model Evaluation

The project considers multiple metrics to evaluate classification performance and probability quality.

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify actual subscribers |
| F1-score | Balance between precision and recall |
| ROC-AUC | Overall classification discrimination |
| PR-AUC | Precision-recall performance |
| Confusion Matrix | Classification error analysis |
| Brier Score | Probability prediction quality |
| Calibration Curve | Agreement between predicted and observed probabilities |

Accuracy alone is insufficient for evaluating an imbalanced marketing conversion problem.

Probability calibration is particularly important because the ROI optimization framework uses predicted conversion probabilities.

**Note:** Exact ROC-AUC, PR-AUC, precision, recall, F1-score, and Brier-score values are not reproduced here because they should be extracted from the final model evaluation notebook outputs.

---

## 11. Model Explainability Using SHAP

The project incorporates SHAP (SHapley Additive exPlanations) to improve model interpretability.

SHAP provides a framework for understanding how individual features contribute to model predictions.

### Explainability Objectives

- Identify influential customer characteristics.
- Understand positive and negative prediction contributions.
- Investigate the behavior of high-propensity customers.
- Explain individual customer predictions.
- Support transparent business communication.

SHAP feature importance indicates predictive contribution, not causal influence.

---

## 12. Customer Propensity Scoring

The selected model generates customer-level subscription probabilities.

### Recorded Prediction Results

The ROI notebook contains the following recorded output:

| Metric | Value |
|---|---:|
| Test customers evaluated | 6,179 |
| Processed model features | 79 |
| Raw engineered features | 27 |
| Minimum conversion probability | 0.0108 |
| Maximum conversion probability | 0.9707 |
| Average conversion probability | 0.3619 |
| Decision threshold | 0.6432159573 |

In percentage terms:

| Metric | Value |
|---|---:|
| Minimum probability | 1.08% |
| Maximum probability | 97.07% |
| Average probability | 36.19% |

### Customer Prioritization

Customers are ranked using their predicted subscription probabilities.

The targeting framework applies a minimum targeting probability of 20%.

Recorded results:

| Metric | Customers |
|---|---:|
| Total customers | 6,179 |
| Eligible customers | 4,980 |
| Maximum contact capacity | 2,000 |
| Selected customers | 2,000 |

This allows campaign teams to prioritize a subset of customers instead of contacting the entire population.

---

## 13. Marketing Campaign Economics

The ROI optimization notebook uses explicit financial assumptions.

### Business Assumptions

| Parameter | Variable | Value |
|---|---|---:|
| Contact cost per customer | CONTACT_COST | 5.00 |
| Revenue per conversion | REVENUE_PER_CONVERSION | 100.00 |
| Total campaign budget | CAMPAIGN_BUDGET | 10,000.00 |
| Maximum contact capacity | MAX_CONTACT_CAPACITY | 2,000 |
| Minimum targeting probability | MIN_TARGETING_PROBABILITY | 0.20 |

These values are illustrative business assumptions used by the simulation.

They should be replaced with actual marketing and financial data before real-world deployment.

### Break-Even Conversion Rate

The break-even conversion rate is calculated as:

```python
break_even_conversion_rate = (
    CONTACT_COST / REVENUE_PER_CONVERSION
)
```

Using the recorded assumptions:

```text
5 / 100 = 0.05
```

**Break-even conversion rate = 5.00%**

This means that, under the simplified financial assumptions, the campaign needs a conversion rate above 5% to generate positive expected profit.

### Financial Formulas

**Campaign Cost**

```text
Campaign Cost = Number of Customers Contacted × Contact Cost
```

**Expected Conversions**

```text
Expected Conversions = Sum of Predicted Conversion Probabilities
```

**Expected Revenue**

```text
Expected Revenue = Expected Conversions × Revenue per Conversion
```

**Expected Profit**

```text
Expected Profit = Expected Revenue - Campaign Cost
```

**Expected ROI**

```text
Expected ROI = Expected Profit / Campaign Cost
```

**Expected ROAS**

```text
Expected ROAS = Expected Revenue / Campaign Cost
```

ROI is expressed as a ratio in the notebook. Multiply by 100 to express it as a percentage.

---

## 14. Budget Optimization

The project evaluates six marketing budget scenarios.

### Budget Scenarios

| Scenario | Budget |
|---|---:|
| 1 | 2,500 |
| 2 | 5,000 |
| 3 | 7,500 |
| 4 | 10,000 |
| 5 | 15,000 |
| 6 | 20,000 |

For every scenario, the framework:

1. Calculates budget-based contact capacity.
2. Applies the operational contact limit.
3. Selects eligible customers.
4. Prioritizes customers by conversion probability.
5. Estimates expected conversions.
6. Calculates expected revenue.
7. Calculates campaign expenditure.
8. Calculates expected profit.
9. Calculates expected ROI.

### Recorded Budget Optimization Result

The notebook's recorded output identifies:

| Metric | Result |
|---|---:|
| Best simulated budget | 10,000.00 |
| Expected profit | 112,165.31 |
| Expected ROI | 11.2165 |
| Expected ROI percentage | 1,121.65% |

This is the highest-profit scenario identified by the notebook's recorded budget simulation.

It should be interpreted as a model-based scenario result, not a guarantee of actual campaign profitability.

---

## 15. Customer Segmentation

The project uses conversion propensity to prioritize customer outreach.

The objective is to identify customers with different levels of predicted subscription likelihood.

Typical segmentation:

| Segment | Interpretation |
|---|---|
| Very High | Strong predicted subscription propensity |
| High | Relatively high predicted propensity |
| Medium | Moderate predicted propensity |
| Low | Lower predicted propensity |

The recorded top-customer output includes customers with predicted probabilities ranging approximately from 96.52% to 97.07%.

These values describe the highest-ranked records in the displayed targeting sample.

---

## 16. Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing and machine learning |
| XGBoost | Gradient boosting |
| LightGBM | Selected model |
| CatBoost | Candidate modeling framework |
| SHAP | Model explainability |
| Joblib | Model serialization |
| Plotly | Interactive visualization |
| Streamlit | Dashboard framework |
| Jupyter Notebook | Analytical development |
| Git | Version control |
| GitHub | Project hosting |

---

## 17. Repository Structure

```text
Marketing_Campaign_Intelligence-ROI-Optimization/
│
├── .devcontainer/
│
├── data/
│   └── raw/
│
├── models/
│
├── reports/
│   └── figures/
│
├── streamlit.app/
│
├── tests/
│
├── 01_EDA.ipynb
│
├── 02_Hypothesis_Testing.ipynb
│
├── 03_Feature_Engineering.ipynb
│
├── 04_Model_Training_Hyperparameter_tuning.ipynb
│
├── 05_ROI_Campaign_Economics.ipynb
│
├── 06_Stramlit_app.ipynb
│
├── requirements.txt
│
├── README.md
│
└── LICENSE
```

---

## 18. Installation and Setup

### Prerequisites

- Python 3.10+
- Git
- Jupyter Notebook or JupyterLab
- Access to the Bank Marketing dataset

### Step 1: Clone Repository

```bash
git clone https://github.com/rudrascience/Marketing_Campaign_Intelligence-ROI-Optimization.git

cd Marketing_Campaign_Intelligence-ROI-Optimization
```

### Step 2: Create Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

If additional notebook dependencies are needed:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm catboost shap plotly streamlit joblib jupyter
```

### Step 4: Configure Dataset

Place the dataset in the location expected by the notebooks.

The documented loading statement is:

```python
data = pd.read_csv("bank.csv")
```

Update the file path if the dataset is stored elsewhere.

### Step 5: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 6: Execute Notebooks in Sequence

Execute the notebooks in the following order:

```text
01_EDA.ipynb
02_Hypothesis_Testing.ipynb
03_Feature_Engineering.ipynb
04_Model_Training_Hyperparameter_tuning.ipynb
05_ROI_Campaign_Economics.ipynb
```

The fifth notebook depends on trained model artifacts and processed customer datasets generated or saved by the preceding modeling workflow.

---

## 19. Expected Outputs

The project is designed to generate:

### Analytical Outputs

- Dataset quality summaries.
- Customer demographic analysis.
- Campaign conversion visualizations.
- Statistical hypothesis results.
- Feature engineering outputs.

### Machine Learning Outputs

- Model comparison.
- Hyperparameter optimization results.
- Classification metrics.
- Confusion matrices.
- Probability predictions.
- Model explainability outputs.

### Business Outputs

- Customer propensity scores.
- Customer prioritization tables.
- Expected conversion estimates.
- Marketing budget scenarios.
- Expected revenue.
- Expected profit.
- Expected ROI.
- Campaign economics summaries.

### Model Artifacts

- Serialized trained classifier.
- Experiment metadata.
- Decision threshold configuration.

---

## 20. Business Impact and Recommendations

Based on the implemented analytical framework, the following recommendations can guide campaign planning.

### 1. Prioritize High-Propensity Customers

Use predicted conversion probabilities to rank customers and allocate outreach capacity efficiently.

### 2. Optimize Contact Frequency

Evaluate repeated contact behavior and identify opportunities to reduce inefficient customer interactions.

### 3. Allocate Budgets Strategically

Compare expected financial outcomes across multiple budget scenarios before committing campaign expenditure.

### 4. Monitor Conversion Probability Calibration

Ensure that predicted probabilities remain reliable when used for financial simulations.

### 5. Introduce Controlled Experiments

Use randomized control groups to determine whether marketing contact generates incremental conversions.

### 6. Improve Customer Targeting with Uplift Modeling

Extend the current propensity model with uplift modeling to identify customers whose subscription behavior is actually influenced by marketing contact.

---

## 21. Limitations and Future Improvements

Although the project demonstrates an end-to-end analytical framework, several improvements would strengthen its real-world applicability.

| Area | Proposed Improvement |
|---|---|
| Data Quality | Introduce automated schema validation |
| Feature Engineering | Establish strict prediction-time feature availability |
| Model Validation | Strengthen chronological validation |
| Model Optimization | Document complete hyperparameter search |
| Calibration | Compare isotonic and sigmoid calibration |
| Explainability | Expand customer-level SHAP analysis |
| Marketing Optimization | Incorporate actual campaign costs and margins |
| Causal Analysis | Introduce randomized experiments |
| Advanced Modeling | Implement uplift modeling |
| MLOps | Introduce model tracking and versioning |
| Monitoring | Monitor data drift and prediction quality |
| Deployment | Develop a complete prediction interface |
| Testing | Add automated unit and integration tests |

### Important Business Limitation

A propensity model estimates the likelihood that a customer will subscribe.

It does not establish that contacting the customer caused the subscription.

Therefore, the project's ROI calculations are scenario-based estimates rather than causal estimates of incremental marketing return.

---

## 22. Key Project Highlights

| Category | Achievement |
|---|---|
| Analytical Workflow | Five sequential Jupyter notebooks |
| Selected Model | Tuned LightGBM |
| Test Population | 6,179 customers |
| Processed Features | 79 |
| Average Predicted Probability | 36.19% |
| Eligible Customers | 4,980 |
| Contact Capacity | 2,000 |
| Campaign Budget | 10,000 |
| Contact Cost | 5 per customer |
| Revenue per Conversion | 100 |
| Break-Even Conversion Rate | 5% |
| Budget Scenarios | 6 |
| Best Simulated Budget | 10,000 |
| Recorded Expected Profit | 112,165.31 |
| Recorded Expected ROI | 11.2165 |

---

## 23. Author

**Rudrajit Das**

GitHub Repository:

https://github.com/rudrascience/Marketing_Campaign_Intelligence-ROI-Optimization

---

## 24. License

This project is licensed under the MIT License.

See the `LICENSE` file for additional information.

---

## 25. Acknowledgements

- UCI Machine Learning Repository — Bank Marketing dataset.
- Python open-source data science ecosystem.
- Scikit-learn documentation.
- LightGBM documentation.
- Jupyter Project.

---

**Marketing Campaign Intelligence & ROI Optimization**

*Turning customer data into predictive intelligence and financially informed marketing decisions.*
