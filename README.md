# Telecom Customer Churn & Retention Engine

**Track A · Applied Data Mining & End-to-End AI Deployment**

The [Streamlit calculator](app.py) helps a telecom retention agent prioritize calls using a customer's contract, tenure and monthly bill. Shahrear Joy developed the ML pipeline. Farzana Easmin Anonna developed the application and integration tests.

**Release status** — The calculator passed local integration tests with the [ML handoff at bf46a31](https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction/blob/bf46a31378b714d239c9d75f7d6a2fa8dc38045e/reports/ML_HANDOFF.md). Public deployment and signed-out checks remain pending. A checkout must contain both [PR #1](https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction/pull/1) and the application changes to run predictions.

## Stage 8 · Executive business memo

**To the retention manager · Subject — Where to spend the next hour of calling time**

Start a small trial with customers in the High group. Ask what might make them leave before discussing a price change. A service problem may need a repair, and a billing dispute may need a correction. Either can make a discount unnecessary.

**Using the calculator.** Choose the contract, set the months of service and enter the monthly bill. Select **Predict churn**. Check the plan printed below the scale before acting. A higher percentage means that customers with similar plans were more likely to leave in the sample. It cannot tell us when someone will leave or whether an offer will change their mind.

**Three historical checks.** These are real examples held out from training. The percentages below came from the local app. Public verification is pending.

| Contract | Months | Bill | Local estimate | What happened | Suggested response |
| --- | ---: | ---: | --- | --- | --- |
| Month-to-month | 6 | 79.05 | 61.49% · High | Left | Call first. Check affordability and consider up to 10% off. |
| One year | 22 | 100.05 | 36.53% · Medium | Stayed | Check for service issues. Review up to 5% only if justified. |
| Two year | 70 | 77.30 | 1.91% · Low | Stayed | Continue routine support without a discount. |

**Protect the budget.** The second customer stayed despite the alert. Across 1,409 historical cases, the tool flagged 565 customers, including 277 of the 374 who left. It missed 97. The other 288 flagged customers stayed. A blanket offer could spend money on those customers. Treat the discount limits as options for agent review and keep normal support available to everyone.

**Measure the return.** Within each flagged group, randomly assign eligible customers to outreach or usual service. Compare retention over the same period. Multiply the difference in retention rates by the number assigned to outreach and the average margin per retained customer before trial discounts. Subtract all trial credits and extra staff costs. Expand only if the resulting gain is reliably positive. Historical predictions alone cannot establish savings.

## Stage 7 · Run the calculator

Use Python 3.12. After both reviews and merges, clone the repository and work from its root. For a pre-merge review, use a temporary local copy containing the reviewed ML files and the application changes. Keep the ML artifacts out of the application commit.

```bash
git clone https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction.git
cd Telecom-Customer-Churn-Prediction
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. **Try a historical case** fills the three controls. Select **Predict churn** to score the current form. After any edit, submit again. **Reset** restores the first example and clears the result. No CSV, notebook execution, external prediction service or credentials are needed.

### Inputs and interpretation

| Control | Pipeline field | Valid values |
| --- | --- | --- |
| Contract type | `Contract` | Month-to-month, One year, Two year |
| Customer tenure | `tenure` | 0–72 whole months |
| Monthly charges | `MonthlyCharges` | 18.25–118.75 in the sample's units, at most two decimal places |

The [executed notebook](https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction/blob/bf46a31378b714d239c9d75f7d6a2fa8dc38045e/notebooks/Track_A.ipynb) covers stages 1–6. Logistic Regression ranked first by mean validation ROC-AUC (0.8298). After tuning, held-out accuracy was 72.68%, precision 49.03%, recall 74.06%, F1 59.00% and ROC-AUC 0.8128. The three app checks measure agreement with the saved model, not overall accuracy.

- `churn_inference.load_model` checks the trusted SHA-256, input order, class labels and threshold before scoring. The reviewed `models/best_model.pkl` bundles one-hot encoding, standardization and Logistic Regression. The app caches the verified model and uses `score_customer` for class 1 (churn).
- Scores below the stored cutoff (about 28.58%) are Low. Scores at or above that cutoff and below 60% are Medium. Scores at or above 60% are High. Only the displayed percentage is rounded. The training procedure optimized the contact cutoff. The 60% boundary and suggested discounts are proposed business rules.
- Use sample values only. The app keeps no prediction history, writes no customer records and issues no offers. The sample provides no fixed prediction horizon.
- For missing files, restore the helper and model from the same reviewed release. For a checksum error, stop and verify provenance. Never substitute an unknown pickle or change the digest to silence an error. For package errors, recreate the environment with the runtime pins. Use the separate `requirements-ml.txt` for notebook work.

### Verification and public release

Local verification on Python 3.12 and Streamlit 1.69.0 passed five ML tests and seven [application tests](tests/test_app.py) without skips. Checks cover the three cases, repeat submissions, reset, input limits, bad bills, missing and corrupt artifacts, loading and prediction failures, class order and both risk boundaries. A skipped model scenario is an incomplete run.

1. After peer review, integrate the ML release into `main`, sync `app-development` with `main` and repeat the checks above. Obtain Shahrear's review on the latest app changes before merging. Keep both development branches.
2. The [repository administrator](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/trust-and-security#permissions) opens [Streamlit Community Cloud](https://share.streamlit.io/) and selects **Create app**. Choose `shahrear-dev/Telecom-Customer-Churn-Prediction`, branch `main`, entry point `app.py` and Python 3.12 in **Advanced settings**. Deploy publicly without secrets. See the [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
3. Open the public URL in a signed-out browser. Re-enter all three memo cases, compare the percentage, band and suggested discount, and test Reset. Record the URL, date, deployed commit and observed results in this README through a reviewed update. Do not mark the release complete until all checks pass.

## Project history

<details>
<summary>Earlier project plan and handoff notes (historical)</summary>

These notes describe the earlier branch state. Use the installation and release instructions above for the calculator.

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

</details>

## Development workflow

1. Run `git fetch origin`. Choose **one** branch with `git switch ml-development` or `git switch app-development`.
2. Run `git pull --ff-only` and integrate reviewed updates with `git merge origin/main`. Coordinate any changes to shared files or the model input schema.
3. Stage only intended files with `git add -p` or explicit paths. Review `git diff --cached`, commit with a descriptive message and run `git push -u origin HEAD`.
4. Open a pull request from your branch into `main`. Describe the change, how it was tested, any data or model impact and remaining limitations. Keep unfinished work in draft.
5. Request review from the other teammate. Resolve comments and obtain one approval on the latest changes before merging. Never push directly to `main`, bypass reviews or force-push.
6. Use a merge commit and keep both working branches after merging. Fetch and merge the updated `origin/main` into your own branch before the next task.
