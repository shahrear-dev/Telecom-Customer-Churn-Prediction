# Telecom Customer Churn & Retention Engine

An end-to-end Telecom Customer Churn Prediction and Retention System using Machine Learning and Streamlit.

**Project status** — The [Track A notebook](notebooks/Track_A.ipynb) covers stages 1–6. The [model handoff](reports/ML_HANDOFF.md) contains results, setup and test cases. Stage 7 awaits the app and public URL. Stage 8 has a draft memo awaiting live checks.

## Overview and objectives

This two-person academic project explores which telecom customers are likely to leave a service. The planned application will accept customer details, estimate churn probability, display a risk category and suggest a retention discount for review.

- Compare four classifiers using the same data split and evaluation criteria.
- Document how the decision threshold balances missed churners and unnecessary offers.
- Keep preprocessing consistent between training and the application.
- Distinguish a churn estimate from the effect of offering a discount. The model alone cannot establish whether a discount will retain a customer.

## Team and branches

| Member | Working branch | Responsibilities |
| --- | --- | --- |
| [Shahrear Joy](https://github.com/shahrear-dev) | `ml-development` | Collect and clean data, perform exploratory data analysis (EDA), engineer features, train and benchmark Logistic Regression, Decision Tree, Random Forest and KNN, optimize hyperparameters and serialize the selected pipeline as `models/best_model.pkl`. |
| [Farzana Easmin Anonna](https://github.com/anonseu) | `app-development` | Build the Streamlit interface, validate customer inputs, show probability and risk, recommend retention discounts, test the app, manage GitHub integration and deploy the reviewed release. |

`main` is the integration branch and the default. Both teammates review each other's pull requests. Write access covers the repository. The working branches divide responsibilities by convention.

## Dataset and project layout

The IBM Telco Customer Churn sample has 7,043 rows and 21 columns. The model estimates the observed churn label using contract type, tenure and monthly bill. See the [source and cleaning notes](reports/ML_HANDOFF.md#source-and-preparation). Never publish customer identifiers or private records.

| Directory | Intended contents |
| --- | --- |
| `dataset/` | Local source and processed data, excluded from Git |
| `notebooks/` | Reproducible analysis and model comparisons |
| `models/` | [Trained pipeline](models/best_model.pkl) and ignored local training runs |
| `app/` | Streamlit interface and inference integration |
| `reports/` | Reviewed aggregate metrics, figures and assignment report |

The trained pipeline is included in this branch. After installing the ML dependencies, run `python -m unittest discover -s tests -v` to verify the checksum and three example predictions. No separate model download or training is required.

## Eight development stages

| Stage | Work | Review checkpoint |
| --- | --- | --- |
| 1. Data ingestion and hygiene | Check types, missing values and duplicates. | Cleaning audit and source fingerprint |
| 2. Exploratory data analysis | Explore training data only. | Four charts and four actions |
| 3. Feature engineering and split | Use an 80/20 stratified split, one-hot encoding and scaling. | Private assignment seed and fold-level preprocessing |
| 4. Baseline | Fit Logistic Regression. | Five-fold validation metrics |
| 5. Benchmark | Compare all four required algorithms. | Metrics table and winner justification |
| 6. Tuning and serialization | Tune regularization and threshold, then evaluate and export. | Confusion matrix, ROC plot and verified local pipeline |
| 7. Interactive UI and deployment | Build and publish the calculator. | Public URL and tested predictions pending |
| 8. Executive memo | Explain costs and three historical test scenarios. | Draft in notebook, pending live checks |

## Technology stack and installation

Planned tools include Python, pandas, NumPy, JupyterLab, Matplotlib, seaborn, scikit-learn, joblib, Streamlit, pytest, Git and GitHub. Use Python 3.12 for the ML workflow. Install the tested ML versions below. The original requirements.txt lists broader development tools. Review runtime pins before deploying.

```bash
git clone https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction.git
cd Telecom-Customer-Churn-Prediction
git switch ml-development
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Then run the following commands.

```bash
python -m pip install -r requirements-ml.txt
python -m pip check
```

Open the notebook in VS Code, choose the .venv kernel and run all cells. See the [Windows setup](reports/ML_HANDOFF.md#reproduce-in-vs-code) for exact commands. There is no Streamlit entry point yet.

## Development workflow

1. Run `git fetch origin`. Choose **one** branch with `git switch ml-development` or `git switch app-development`.
2. Run `git pull --ff-only` and integrate reviewed updates with `git merge origin/main`. Coordinate any changes to shared files or the model input schema.
3. Stage only intended files with `git add -p` or explicit paths. Review `git diff --cached`, commit with a descriptive message and run `git push -u origin HEAD`.
4. Open a pull request from your branch into `main`. Describe the change, how it was tested, any data or model impact and remaining limitations. Keep unfinished work in draft.
5. Request review from the other teammate. Resolve comments and obtain one approval on the latest changes before merging. Never push directly to `main`, bypass reviews or force-push.
6. Use a merge commit and keep both working branches after merging. Fetch and merge the updated `origin/main` into your own branch before the next task.

Before development begins, verify that GitHub enforces pull requests and one approval on `main` for both contributors, including the administrator.
