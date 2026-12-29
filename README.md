# Telecom Customer Churn & Retention Engine

An end-to-end Telecom Customer Churn Prediction and Retention System using Machine Learning and Streamlit.

**Project status** — Repository setup only. No dataset has been selected, no model has been trained, and there is no application or deployment yet.

## Overview and objectives

This two-person academic project will explore which telecom customers are likely to leave a service. The planned application will accept customer details, estimate churn probability, display a risk category and suggest a retention discount for review.

- Compare four classifiers using the same data split and evaluation criteria.
- Document how the decision threshold balances missed churners and unnecessary offers.
- Keep preprocessing consistent between training and the application.
- Distinguish a churn estimate from the effect of offering a discount. The model alone cannot establish whether a discount will retain a customer.

## Team and branches

| Member | Working branch | Responsibilities |
| --- | --- | --- |
| [Shahrear Joy](https://github.com/shahrear-dev) | `ml-development` | Collect and clean data, perform exploratory data analysis (EDA), engineer features, train and benchmark Logistic Regression, Decision Tree, Random Forest and KNN, optimize hyperparameters and serialize the selected pipeline as `models/best_model.pkl`. |
| [Farzana Easmin Anonna](https://github.com/anonseu) | `app-development` | Build the Streamlit interface, validate customer inputs, show probability and risk, recommend retention discounts, test the app, manage GitHub integration and deploy the reviewed release. |

`main` is the integration branch and the intended default. Both teammates review each other's pull requests. Write access covers the repository. The working branches divide responsibilities by convention.

## Dataset and project layout

The dataset source, license, size, target definition and prediction window are pending. Before using data, record its source URL, version, permitted use, acquisition steps, feature definitions, missing values and churn label in the project documentation. Never publish customer identifiers or private records.

| Directory | Intended contents |
| --- | --- |
| `dataset/` | Local source and processed data, excluded from Git |
| `notebooks/` | Reproducible analysis and model comparisons |
| `models/` | Local model artifacts, including the planned `best_model.pkl` |
| `app/` | Streamlit interface and inference integration |
| `reports/` | Reviewed aggregate metrics, figures and assignment report |

Each directory starts with an empty `.gitkeep`. Agree on a trusted artifact delivery method before deployment. Record the selected pipeline's checksum, dependencies, input schema and class order alongside the results.

## Eight development stages

| Stage | Work | Review checkpoint |
| --- | --- | --- |
| 1. Problem definition | Define churn, prediction horizon and retention objective. | Agree on the target, metric and decision costs. |
| 2. Dataset collection | Select a permitted source and document access. | Confirm provenance, privacy and data dictionary. |
| 3. Cleaning and splitting | Check types and duplicates. Isolate a test set before fitting transformations. | Record split strategy and leakage checks. |
| 4. Exploration | Study churn frequency, missingness and feature distributions on training data. | Review aggregate figures and class balance. |
| 5. Feature engineering | Build a preprocessing pipeline for numeric and categorical features. | Agree on field names, types, allowed values and missing-input behavior. |
| 6. Benchmarking | Compare Logistic Regression, Decision Tree, Random Forest and KNN on shared training folds. | Report validation precision, recall, F1 and ROC-AUC with the chosen primary metric. |
| 7. Selection and serialization | Tune on training folds, freeze the threshold, evaluate once on the test set and serialize the full pipeline. | Verify reload parity, positive class and artifact version. |
| 8. Application and deployment | Integrate Streamlit, test inputs, risk boundaries and discount rules, then deploy. | Review test evidence, demo instructions and deployment URL. |

## Technology stack and installation

Planned tools include Python, pandas, NumPy, JupyterLab, Matplotlib, seaborn, scikit-learn, joblib, Streamlit, pytest, Git and GitHub. Use Python 3.11 as a starting point. The initial dependency list is unpinned. Record tested versions before sharing a trained pipeline.

```bash
git clone https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction.git
cd Telecom-Customer-Churn-Prediction
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Then run the following commands.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

There is no training command or Streamlit entry point at this stage.

## Development workflow

1. Run `git fetch origin`. Choose **one** branch with `git switch ml-development` or `git switch app-development`.
2. Run `git pull --ff-only` and integrate reviewed updates with `git merge origin/main`. Coordinate any changes to shared files or the model input schema.
3. Stage only intended files with `git add -p` or explicit paths. Review `git diff --cached`, commit with a descriptive message and run `git push -u origin HEAD`.
4. Open a pull request from your branch into `main`. Describe the change, how it was tested, any data or model impact and remaining limitations. Keep unfinished work in draft.
5. Request review from the other teammate. Resolve comments and obtain one approval on the latest changes before merging. Never push directly to `main`, bypass reviews or force-push.
6. Use a merge commit and keep both working branches after merging. Fetch and merge the updated `origin/main` into your own branch before the next task.

Before development begins, verify that GitHub enforces pull requests and one approval on `main` for both contributors, including the administrator.
