# Telecom Customer Churn & Retention Engine

**Track A · Applied Data Mining & End-to-End AI Deployment**

The [Streamlit calculator](app.py) helps a telecom retention agent prioritize calls using a customer's contract, tenure and monthly bill. Shahrear Joy developed the ML pipeline. Farzana Easmin Anonna developed the application and integration tests.

**Release status** — [PR #1](https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction/pull/1) merged the [model and inference helper](reports/ML_HANDOFF.md) into `main`. The integrated calculator passed local checks. Public deployment and signed-out verification are pending.

## Overview and objectives

This two-person academic project explores which telecom customers are likely to leave a service. The application estimates churn probability, displays a risk category and suggests an action for agent review.

- Compare four classifiers using the same data split and evaluation criteria.
- Document how the decision threshold balances missed churners and unnecessary offers.
- Keep preprocessing consistent between training and the application.
- Distinguish a churn estimate from the effect of offering a discount. The model alone cannot establish whether a discount will retain a customer.

## Team and branches

| Member | Working branch | Responsibilities |
| --- | --- | --- |
| [Shahrear Joy](https://github.com/shahrear-dev) | `ml-development` | Collect and clean data, perform exploratory data analysis (EDA), engineer features, train and benchmark Logistic Regression, Decision Tree, Random Forest and KNN, optimize hyperparameters and serialize the selected pipeline as `models/best_model.pkl`. |
| [Farzana Easmin Anonna](https://github.com/anonseu) | `app-development` | Build the Streamlit interface, validate customer inputs, show probability and risk, recommend retention discounts, test the app, manage GitHub integration and prepare the reviewed release for deployment. |

`main` is the integration branch and the default. Both teammates review each other's pull requests. Write access covers the repository. The working branches divide responsibilities by convention.

## Dataset and project layout

The IBM Telco Customer Churn sample has 7,043 rows and 21 columns. The model estimates the observed churn label using contract type, tenure and monthly bill. See the [source and cleaning notes](reports/ML_HANDOFF.md#source-and-preparation). Never publish customer identifiers or private records.

| Path | Contents |
| --- | --- |
| `dataset/` | Local source and processed data, excluded from Git |
| `notebooks/` | Reproducible analysis and model comparisons |
| `models/` | [Trained pipeline](models/best_model.pkl) and ignored local training runs |
| [app.py](app.py) | Streamlit calculator and retention advice |
| [churn_inference.py](churn_inference.py) | Verified model loading and scoring |
| `app/` and `.streamlit/` | Responsive styling and theme configuration |
| `tests/` | Model and application integration tests |
| `reports/` | Reviewed aggregate metrics, figures and assignment report |

The trained pipeline is included in this branch. No separate model download or training is required.

## Eight development stages

| Stage | Work | Review checkpoint |
| --- | --- | --- |
| 1. Data ingestion and hygiene | Check types, missing values and duplicates. | Cleaning audit and source fingerprint |
| 2. Exploratory data analysis | Explore training data only. | Four charts and four actions |
| 3. Feature engineering and split | Use an 80/20 stratified split, one-hot encoding and scaling. | Private assignment seed and fold-level preprocessing |
| 4. Baseline | Fit Logistic Regression. | Five-fold validation metrics |
| 5. Benchmark | Compare all four required algorithms. | Metrics table and winner justification |
| 6. Tuning and serialization | Tune regularization and threshold, then evaluate and export. | Confusion matrix, ROC plot and verified local pipeline |
| 7. Interactive UI and deployment | Build and publish the calculator. | Local checks passed. Public URL and live checks pending. |
| 8. Executive memo | Explain costs and three historical test scenarios. | Memo included below. Public results pending. |

## Stage 7 · Run the calculator

Use Python 3.12. The commands below select the application branch for peer review. After [PR #2](https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction/pull/2) merges, use `main` for deployment and omit the branch switch.

```bash
git clone https://github.com/shahrear-dev/Telecom-Customer-Churn-Prediction.git
cd Telecom-Customer-Churn-Prediction
git switch app-development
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

The [executed notebook](notebooks/Track_A.ipynb) covers stages 1–6. Logistic Regression ranked first by mean validation ROC-AUC (0.8298). After tuning, held-out accuracy was 72.68%, precision 49.03%, recall 74.06%, F1 59.00% and ROC-AUC 0.8128. The three app checks measure agreement with the saved model, not overall accuracy.

- `churn_inference.load_model` checks the trusted SHA-256, input order, class labels and threshold before scoring. The reviewed `models/best_model.pkl` bundles one-hot encoding, standardization and Logistic Regression. The app caches the verified model and uses `score_customer` for class 1 (churn).
- Scores below the stored cutoff (about 28.58%) are Low. Scores at or above that cutoff and below 60% are Medium. Scores at or above 60% are High. Only the displayed percentage is rounded. The training procedure optimized the contact cutoff. The 60% boundary and suggested discounts are proposed business rules.
- Use sample values only. The app keeps no prediction history, writes no customer records and issues no offers. The sample provides no fixed prediction horizon.
- For missing files, restore the helper and model from the same reviewed release. For a checksum error, stop and verify provenance. Never substitute an unknown pickle or change the digest to silence an error. For package errors, recreate the environment with the runtime pins. For the optional notebook workflow, follow the [ML setup instructions](reports/ML_HANDOFF.md#reproduce-in-vs-code) and use [requirements-ml.txt](requirements-ml.txt) in a separate environment.

### Verification and public release

Local verification on Python 3.12 and Streamlit 1.69.0 passed five ML tests and seven [application tests](tests/test_app.py) without skips. Checks cover the three cases, repeat submissions, reset, input limits, bad bills, missing and corrupt artifacts, loading and prediction failures, class order and both risk boundaries. A skipped model scenario is an incomplete run.

1. Obtain Shahrear’s approval on the latest application changes before merging PR #2 into `main`. Keep both development branches.
2. The [repository administrator](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/trust-and-security#permissions) opens [Streamlit Community Cloud](https://share.streamlit.io/) and selects **Create app**. Choose `shahrear-dev/Telecom-Customer-Churn-Prediction`, branch `main`, entry point `app.py` and Python 3.12 in **Advanced settings**. Deploy publicly without secrets. See the [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
3. Open the public URL in a signed-out browser. Re-enter all three memo cases, compare the percentage, band and suggested discount, and test Reset. Record the URL, date, deployed commit and observed results in this README through a reviewed update. Do not mark the release complete until all checks pass.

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

## Development workflow

1. Run `git fetch origin`. Choose **one** branch with `git switch ml-development` or `git switch app-development`.
2. Run `git pull --ff-only` and integrate reviewed updates with `git merge origin/main`. Coordinate any changes to shared files or the model input schema.
3. Stage only intended files with `git add -p` or explicit paths. Review `git diff --cached`, commit with a descriptive message and run `git push -u origin HEAD`.
4. Open a pull request from your branch into `main`. Describe the change, how it was tested, any data or model impact and remaining limitations. Keep unfinished work in draft.
5. Request review from the other teammate. Resolve comments and obtain one approval on the latest changes before merging. Never push directly to `main`, bypass reviews or force-push.
6. Use a merge commit and keep both working branches after merging. Fetch and merge the updated `origin/main` into your own branch before the next task.
