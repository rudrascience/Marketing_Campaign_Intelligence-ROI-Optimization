# Marketing Campaign Intelligence & ROI Optimization

An end-to-end machine learning project for understanding bank marketing campaigns, estimating customer subscription propensity, and supporting more efficient campaign targeting.

The project combines exploratory data analysis, leakage-aware preprocessing, classification, model evaluation, explainability, customer prioritization, and budget/ROI scenario analysis. The primary analytical artifact currently present in the repository is a Jupyter notebook.

> **Repository note:** This README documents the repository and notebook as they currently exist. The repository listing contains `Marketing_Campaign_intelligence.ipynb`, `LICENSE`, and `.gitignore`. The repository overview describes a Streamlit dashboard and an ROI simulation framework, but a standalone Streamlit application, model artifacts, and a dependency lockfile are not currently visible in the repository root. Those components should be added before treating the project as a deployable application.

---

## Table of Contents

- [Business Context](#business-context)
- [Project Objectives](#project-objectives)
- [Solution Overview](#solution-overview)
- [Dataset](#dataset)
- [Feature Reference](#feature-reference)
- [Methodology](#methodology)
- [Modeling and Evaluation](#modeling-and-evaluation)
- [Explainability](#explainability)
- [Campaign Prioritization and ROI](#campaign-prioritization-and-roi)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Running the Notebook](#running-the-notebook)
- [Expected Outputs](#expected-outputs)
- [Important Modeling Considerations](#important-modeling-considerations)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Reproducibility](#reproducibility)
- [License](#license)

## Business Context

Marketing teams often operate with finite budgets, limited sales capacity, and large customer lists. Contacting every customer with the same campaign strategy can waste resources and reduce campaign efficiency.

This project frames campaign targeting as a **binary classification and decision-support problem**:

- Estimate the probability that a customer will subscribe to the bank's term-deposit product.
- Rank customers by predicted conversion propensity.
- Help campaign teams focus outreach on higher-propensity segments.
- Evaluate targeting and budget scenarios using explicit business assumptions.

The central business question is:

**Given a limited campaign budget, which customers should be prioritized to improve expected campaign outcomes and marketing efficiency?**

A propensity model can support this decision, but it does not by itself prove that a campaign causes incremental conversions. That distinction is important when interpreting ROI.

## Project Objectives

1. Inspect and understand customer and campaign data.
2. Assess data quality, missing values, unknown categories, duplicates, and target distribution.
3. Explore conversion patterns across customer attributes and campaign history.
4. Build a preprocessing and classification workflow.
5. Compare Logistic Regression, Random Forest, and XGBoost.
6. Evaluate models with metrics appropriate for an imbalanced conversion problem.
7. Generate customer-level conversion propensity scores.
8. Explain model behavior using SHAP.
9. Use propensity scores as an input to campaign targeting and budget scenario analysis.

## Solution Overview

The analytical workflow is organized into the following stages:

```text
Raw bank marketing data
          |
          v
Data loading and validation
          |
          v
Data cleaning and exploratory analysis
          |
          v
Feature preparation and preprocessing
          |
          v
Train / validation strategy
          |
          v
Logistic Regression | Random Forest | XGBoost
          |
          v
Model evaluation and selection
          |
          v
Customer conversion propensity scores
          |
          +----------------------+
          |                      |
          v                      v
SHAP explainability       Campaign targeting
                                 |
                                 v
                       Budget / ROI scenarios
```

The notebook is the source of truth for the implemented analytical steps. The diagram describes the project workflow and should not be interpreted as proof that every stage is already exposed through a production interface.

## Dataset

The notebook loads a CSV file named `bank.csv`:

```python
data = pd.read_csv("bank.csv")
df = data.copy()
```

The sample records shown in the notebook contain customer demographics, financial indicators, contact information, previous campaign outcomes, and a binary target named `y`.

The repository overview describes the project as using **41K+ customer campaign records**. Confirm the exact row count and dataset variant in your local copy before reporting a final record count: the sample schema in the notebook resembles the classic Bank Marketing dataset, and multiple versions of that dataset exist with different numbers of rows and columns.

### Data source

The dataset is commonly associated with the UCI Bank Marketing dataset. If this project uses a Kaggle-hosted copy or a modified extract, cite the exact source and version here before publication.

- UCI Machine Learning Repository: [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

### Target variable

| Column | Meaning |
|---|---|
| `y` | Whether the customer subscribed to the term-deposit product (`yes` / `no`). |

For binary classification, `y` is typically encoded as:

- `1` — subscription (`yes`)
- `0` — no subscription (`no`)

Check the notebook's target-encoding cell before assuming a particular encoding in downstream code.

### Feature reference

The sample data shown in the notebook includes the following fields:

| Feature | Description |
|---|---|
| `age` | Customer age. |
| `job` | Customer occupation category. |
| `marital` | Marital status. |
| `education` | Education category. |
| `default` | Whether the customer has credit in default. |
| `balance` | Average yearly account balance, as represented in the source data. |
| `housing` | Whether the customer has a housing loan. |
| `loan` | Whether the customer has a personal loan. |
| `contact` | Contact communication type. |
| `day` | Day of the month of the last contact. |
| `month` | Month of the last contact. |
| `duration` | Duration of the last contact, generally measured in seconds. |
| `campaign` | Number of contacts performed during the current campaign for this customer. |
| `pdays` | Days since the customer was last contacted in a previous campaign; source-specific sentinel values may indicate no prior contact. |
| `previous` | Number of contacts performed before the current campaign. |
| `poutcome` | Outcome of the previous marketing campaign. |
| `y` | Target: whether the customer subscribed. |

**Important:** `duration` is only known after a call has taken place. It must not be used in a model intended to score customers *before* making the call. Including it in a pre-contact targeting model would introduce information leakage and make offline performance misleading.

## Methodology

### 1. Data loading and inspection

The notebook begins by loading `bank.csv` into a pandas DataFrame and creating a working copy. The analysis includes inspection of:

- Dataset dimensions and column data types.
- Descriptive statistics.
- Null and unknown values.
- Duplicate records.
- Target-class distribution.

### 2. Data cleaning

The documented cleaning workflow includes:

- Removing duplicate records.
- Trimming whitespace from values where applicable.
- Encoding the binary target variable.
- Reviewing null and unknown values.

Unknown values should be treated deliberately. In many campaign datasets, `unknown` is a meaningful category indicating that information was not captured; it should not automatically be interpreted as a missing value or replaced without analysis.

### 3. Exploratory data analysis

The notebook overview documents read-only EDA covering:

- Target distribution.
- Conversion rate by age.
- Conversion rate by education.
- Conversion rate by occupation.
- Conversion rate by previous campaign outcome.
- Univariate, bivariate, and multivariate analysis.

EDA is used to understand the population, identify potential data-quality issues, and develop hypotheses about customer and campaign characteristics associated with subscription.

### 4. Preprocessing

The notebook imports scikit-learn components including:

- `ColumnTransformer`
- `Pipeline`
- `SimpleImputer`
- `OneHotEncoder`
- `StandardScaler`

These components support separate treatment of numerical and categorical fields and help keep preprocessing consistent between training and inference.

For a robust implementation, fit all preprocessing transformations on the training partition only, then apply the fitted transformations to validation and test data. This prevents information from held-out data from influencing the training process.

### 5. Model development

The project overview identifies three candidate classifiers:

- Logistic Regression
- Random Forest
- XGBoost

These models provide a useful comparison between a relatively interpretable linear baseline and more flexible tree-based approaches.

## Modeling and Evaluation

### Candidate models

| Model | Role in the comparison | General characteristics |
|---|---|---|
| Logistic Regression | Baseline classifier | Fast, interpretable, and useful for establishing a benchmark. |
| Random Forest | Non-linear ensemble | Captures non-linear relationships and feature interactions. |
| XGBoost | Gradient-boosted trees | Can model complex patterns and often performs strongly on tabular data. |

The final model should be selected using validation results and business requirements rather than assuming that the most complex model is automatically best.

### Evaluation metrics

The project overview identifies the following metrics:

| Metric | What it measures | Why it matters |
|---|---|---|
| ROC-AUC | Ranking quality across classification thresholds | Measures the model's ability to distinguish positive and negative cases. |
| PR-AUC / Average Precision | Precision-recall trade-off | Particularly informative when positive conversions are relatively rare. |
| Precision | Share of predicted positives that are actual positives | Helps control wasted outreach among selected customers. |
| Recall | Share of actual positives identified | Measures how many potential converters the campaign can reach. |
| F1-score | Harmonic mean of precision and recall | Balances precision and recall at a chosen threshold. |
| Confusion matrix | Counts of true/false positives and negatives | Makes the types of classification errors tangible. |
| Brier score | Mean squared error of predicted probabilities | Assesses probability quality; lower is better. |
| Calibration curve | Agreement between predicted and observed event rates | Important when probabilities are used for business planning. |

### Threshold selection

A default threshold of 0.50 is not necessarily optimal for campaign targeting. The operating threshold should reflect:

- Cost per contact.
- Expected value or margin from a successful conversion.
- Contact capacity.
- The relative cost of false positives and false negatives.
- The number of customers the campaign can realistically reach.

For budget-constrained campaigns, ranking customers by predicted probability and selecting the top segment may be more useful than applying a universal threshold.

### Validation strategy

The repository overview describes chronological model validation and leakage-aware preprocessing. Preserve this design when reproducing or extending the analysis.

For genuinely time-ordered campaign data, train on earlier observations and validate on later observations. A random split can overstate future performance when campaign behavior, customer mix, or market conditions change over time.

If a timestamp or reliable campaign-period field is not available, document the limitation and avoid describing a random split as a chronological validation.

## Explainability

The project overview identifies SHAP as the model-explainability approach.

SHAP (SHapley Additive exPlanations) can help explain:

- Which features have the largest overall influence on model predictions.
- Whether a feature tends to push predictions higher or lower.
- Why a particular customer received a high or low propensity score.
- Whether model behavior is consistent with reasonable business expectations.

Explainability should be used as a diagnostic and communication aid, not as evidence of causality. Feature importance does not show that changing a feature will cause a customer to convert.

For customer-level explanations, avoid exposing sensitive personal information unnecessarily and ensure that explanations are appropriate for the intended users.

## Campaign Prioritization and ROI

The project overview describes a framework for customer propensity scoring and budget/ROI scenario analysis.

### Propensity-based prioritization

A typical targeting workflow is:

1. Score eligible customers with the selected model.
2. Sort customers by predicted conversion probability.
3. Apply campaign eligibility and contact-frequency rules.
4. Select customers within the available outreach capacity or budget.
5. Compare expected outcomes across targeting scenarios.

A propensity score is an estimate of the likelihood of conversion under the patterns represented in the training data. It is **not** an estimate of the incremental effect of contacting that customer.

### ROI framework

A transparent ROI simulation should explicitly define its assumptions. For example:

- `N` — number of customers contacted.
- `C` — cost per contact.
- `p` — estimated conversion probability for the selected population.
- `V` — expected contribution or value per conversion.

A simple expected-value illustration is:

```text
Campaign Cost       = N × C
Expected Conversions = N × p
Expected Value       = Expected Conversions × V
Net Return           = Expected Value - Campaign Cost
ROI                  = Net Return / Campaign Cost
```

This is a simplified scenario model, not a causal ROI estimate. It assumes that the predicted conversion probability is appropriate for the selected customers and that the value and cost assumptions are valid.

For decision-grade measurement, use randomized holdout groups or controlled experiments to estimate **incremental conversions** attributable to the campaign. Consider uplift modeling or treatment-effect estimation when the objective is to identify customers whose behavior is changed by marketing contact, rather than customers who are simply likely to convert.

## Technology Stack

The repository overview and notebook imports identify the following tools:

| Technology | Purpose |
|---|---|
| Python | Core programming language. |
| pandas | Data loading, manipulation, and analysis. |
| NumPy | Numerical operations. |
| Matplotlib | Data visualization. |
| Seaborn | Statistical visualization. |
| scikit-learn | Preprocessing, pipelines, classification, and evaluation. |
| XGBoost | Gradient-boosted tree classifier. |
| SHAP | Model explainability. |
| Plotly | Interactive visualization dependency listed in notebook setup. |
| Streamlit | Dashboard technology identified in the repository overview; a standalone app file is not currently visible in the repository listing. |
| joblib | Model serialization dependency listed in notebook setup. |

## Repository Structure

The repository currently exposes the following files:

```text
Marketing_Campaign_Intelligence-ROI-Optimization/
│
├── Marketing_Campaign_intelligence.ipynb
├── readme.md
├── LICENSE
└── .gitignore
```

The dataset is loaded from a local `bank.csv` file in the notebook, but that file is not listed in the repository root. Obtain the dataset separately and place it where the notebook expects it, or update the notebook's data path.

For a more maintainable, reproducible project, consider evolving the structure to:

```text
Marketing_Campaign_Intelligence-ROI-Optimization/
│
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   └── Marketing_Campaign_intelligence.ipynb
├── src/
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── explain.py
├── reports/
│   └── figures/
├── tests/
├── requirements.txt
├── README.md
└── LICENSE
```

The structure above is a suggested future organization, not a description of files that already exist.

## Getting Started

### Prerequisites

- Python 3.10 or later is a practical starting point. Use the version tested by your environment and pin it for reproducibility.
- Git.
- Jupyter Notebook or JupyterLab.
- Access to the `bank.csv` dataset.

### 1. Clone the repository

```bash
git clone https://github.com/rudrascience/Marketing_Campaign_Intelligence-ROI-Optimization.git
cd Marketing_Campaign_Intelligence-ROI-Optimization
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

The notebook installs the following packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap plotly streamlit joblib jupyter
```

For repeatable installations, add a tested `requirements.txt` with pinned versions. The command above installs current compatible versions and does not guarantee identical results across environments.

### 4. Add the dataset

Place `bank.csv` in the working directory used by the notebook, or change the loading statement to point to its actual location:

```python
data = pd.read_csv("bank.csv")
```

Do not commit private customer data or any dataset whose license does not permit redistribution.

### 5. Launch Jupyter

```bash
jupyter notebook
```

Open `Marketing_Campaign_intelligence.ipynb` and run the cells in order.

## Running the Notebook

The notebook is designed as an exploratory and modeling workflow. Recommended execution sequence:

1. Install/import dependencies.
2. Load `bank.csv`.
3. Inspect schema, dimensions, data types, and data quality.
4. Clean the working dataset.
5. Run the EDA sections.
6. Build preprocessing and model pipelines.
7. Train and compare candidate classifiers.
8. Review classification and probability metrics.
9. Generate propensity scores and explainability outputs where implemented.
10. Review campaign targeting and ROI scenario assumptions.

If a notebook cell refers to a hosted environment path such as `/content/bank.csv`, update it for your local environment.

## Expected Outputs

Depending on the notebook cells executed and the dataset version, the analysis is intended to produce:

- Data-quality summaries.
- Target-distribution and customer-segment visualizations.
- Model comparison metrics.
- Classification reports and confusion matrices.
- ROC and precision-recall analysis.
- Probability calibration diagnostics.
- Customer conversion propensity scores.
- SHAP-based model explanations.
- Campaign targeting and budget/ROI scenario outputs.

Exact metric values are intentionally not stated here because they depend on the dataset version, split strategy, preprocessing, model configuration, and execution environment. Report metrics from a fresh, reproducible run rather than copying unverified values into project documentation.

## Important Modeling Considerations

### 1. Prevent target leakage

The `duration` feature describes the length of the last contact. It is only available after the contact occurs. Exclude it from any pre-contact scoring model.

Also review every feature for whether it would genuinely be available at the moment the business intends to make a prediction.

### 2. Respect time

Marketing data is often time-dependent. Prefer a chronological holdout that simulates deployment on future campaigns. Random splitting may produce optimistic estimates when observations are temporally related.

### 3. Account for class imbalance

Conversion is often the minority class. Accuracy alone can be misleading. Review PR-AUC, precision, recall, F1, calibration, and the confusion matrix.

### 4. Validate probability quality

ROI simulations use predicted probabilities. A model with strong ranking performance can still produce poorly calibrated probabilities. Evaluate calibration and consider calibration methods using validation data only.

### 5. Separate propensity from uplift

A customer likely to subscribe may do so even without marketing contact. Propensity modeling estimates likelihood; uplift modeling estimates the incremental impact of treatment. Use controlled experiments to measure campaign incrementality.

### 6. Monitor model drift

Customer behavior, channel effectiveness, and campaign strategy can change. Monitor feature distributions, conversion rates, calibration, and model performance after deployment. Define retraining and rollback criteria.

### 7. Handle customer data responsibly

Use only data that the organization is authorized to process. Apply access controls, data minimization, retention policies, and applicable privacy and marketing regulations. Do not expose raw customer-level records in public dashboards or reports.

## Limitations and Future Improvements

The following improvements would strengthen the project from an analytical notebook into a production-ready decision-support solution:

- **Reproducible data acquisition:** document the exact dataset URL, version, license, schema, and row count.
- **Dependency management:** add a pinned `requirements.txt` or `pyproject.toml`.
- **Modular code:** move reusable loading, preprocessing, training, and evaluation logic from the notebook into `src/`.
- **Leakage-safe feature policy:** explicitly define the prediction timestamp and exclude post-contact fields such as `duration` for pre-contact scoring.
- **Robust validation:** use a time-based holdout and, where appropriate, rolling or walk-forward validation.
- **Threshold and capacity optimization:** choose operating points using contact capacity and business costs.
- **Calibration:** assess and improve probability calibration before using scores in financial simulations.
- **Causal measurement:** use randomized experiments or uplift methods to estimate incremental campaign impact.
- **Model governance:** record model versions, training data windows, parameters, metrics, and approval decisions.
- **Dashboard implementation:** add the actual Streamlit application code, documented inputs, and run instructions if an interactive dashboard is part of the deliverable.
- **Automated tests:** test schema validation, preprocessing, scoring, and ROI calculations.
- **Deployment and monitoring:** add model persistence, input validation, logging, drift monitoring, and retraining procedures.

## License

This project includes an MIT license file. See [`LICENSE`](LICENSE) for the applicable terms.

---

## Acknowledgements

- The Bank Marketing dataset and its maintainers.
- The open-source Python data science ecosystem, including pandas, NumPy, scikit-learn, XGBoost, SHAP, and the visualization libraries used by the project.

## Author

**Rudrajit Das**

Project repository:  
https://github.com/rudrascience/Marketing_Campaign_Intelligence-ROI-Optimization
