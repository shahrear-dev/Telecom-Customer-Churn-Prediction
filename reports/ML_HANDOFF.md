# Track A · Model handoff

The [executed notebook](../notebooks/Track_A.ipynb) contains the full analysis, figures, comparison, export and a draft one-page memo. The interactive app and public deployment remain open.

## Reproduce in VS Code

Use the current ML branch or a main branch that contains the reviewed ML changes. Install the VS Code Python and Jupyter extensions. From the project root on Windows, run these commands in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

Open the notebook, select the kernel in `.venv`, choose **Run All**, then privately enter the four-digit assignment seed. Keep the leading zero. The code converts it to an integer. Reuse the team's seed to match the report. Other seeds change the results, so update the interpretation and checks if you change it.

The first run downloads the exact IBM CSV into `dataset/`. For an offline run, place the unmodified file there first. A checksum mismatch stops execution. The repository includes the selected pipeline. Notebook runs save the new model and metadata in a separate subdirectory under `models/` when the original is present. Check which file you are using.

## Source and preparation

- [IBM Labs Telco sample CSV](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv) at commit `d5371f5d83a446ad5673cbcca3b814b926491f8a`. The [upstream repository](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d) lists Apache-2.0. This academic exercise downloads the sample for analysis and does not republish the source CSV.
- 7,043 unique customers, 21 columns including ID and outcome. No exact duplicates. Set the 11 blank cumulative charges to zero only after verifying zero tenure. Exclude ID and cumulative charges from prediction.
- Target is the observed churn label (1 for Yes). No prospective time horizon is assumed. A stratified 80/20 split yields 5,634 training and 1,409 test rows. EDA uses the training portion. The full sample contains 1,869 positive and 5,174 negative outcomes.
- All four models use the same five stratified training folds with one-hot encoding and standardization fitted separately inside each fold. The split seed is kept in local metadata.

## Validation and test results

Mean validation metrics at default classification settings, before tuning.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7900 | 0.6335 | 0.4950 | 0.5551 | 0.8298 |
| Decision Tree | 0.7290 | 0.4894 | 0.4849 | 0.4869 | 0.6578 |
| Random Forest | 0.7590 | 0.5533 | 0.4789 | 0.5132 | 0.7857 |
| KNN | 0.7717 | 0.5849 | 0.4883 | 0.5319 | 0.7812 |

Logistic Regression ranked customers best by mean ROC-AUC. The six-value regularization search selected C = 100, with very little gain over C = 1. Training out-of-fold F1 increased from 0.5568 to 0.6157 when the cutoff changed from 0.5 to approximately 0.285828. Use the exact threshold stored inside the pipeline.

The frozen pipeline scored **72.68% accuracy, 49.03% precision, 74.06% recall, 59.00% F1 and 0.8128 ROC-AUC** on the held-out set. There were 747 true negatives, 288 false positives, 97 false negatives and 277 true positives. Predicting "stay" for everyone would reach 73.46% accuracy and catch no churners. Our rule favors finding churners. Agents should review offers because about half the flags are false positives. Scores are estimates on sample data and need validation before use with real customers.

## Interface for app development

Use Python 3.12 and the same inference package versions as [requirements-ml.txt](../requirements-ml.txt). The [trained pipeline](../models/best_model.pkl) comes with this branch. After the ML pull request is merged, merge `origin/main` into `app-development` to bring in the model and inference helper together. Never load an untrusted pickle. The trained model bundles encoding, scaling, Logistic Regression and the cutoff.

| Field | Input | Accepted values |
| --- | --- | --- |
| Contract | Dropdown | Month-to-month, One year, Two year |
| tenure | Whole months | 0 to 72 |
| MonthlyCharges | Monthly bill, original sample units | 18.25 to 118.75 |

```python
from churn_inference import load_model, score_customer

digest = "c9e165004b3088530b1f763bd5826bf51f2dc6ab0079cd172dabfffadb788da1"
model = load_model("models/best_model.pkl", digest)
result = score_customer(model, "Month-to-month", 6, 79.05)
print(f"{result['probability']:.2%}", result["risk"], result["flagged"])
```

The helper returns a probability between 0 and 1. Format it once as a percentage. Use the full probability for decisions. Display a clear validation message on bad inputs and disable predictions if loading fails.

| Historical record | Expected score | Proposed band | Illustrative action | Observed |
| --- | ---: | --- | --- | --- |
| Month-to-month, 6, 79.05 | 61.49% | High | Review up to 10% | Left |
| One year, 22, 100.05 | 36.53% | Medium | Review up to 5% | Stayed |
| Two year, 70, 77.30 | 1.91% | Low | No discount | Stayed |

The contact cutoff separates Low and Medium. The 60% High boundary and offers are proposals for the team to review. The model did not learn discount effects. Run the checks from the project root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

All five tests should run. A skipped scenario test means the model is missing. A newly trained file can differ at the byte level. Verify provenance, environment and predictions before reviewing a new checksum. Never bypass the integrity check.

## Submission checklist

1. Confirm the ML pull request and merge after peer approval. Keep both branches.
2. Update app-development from main. Build the calculator, handle invalid input, test the three cases and review the discount policy.
3. Use the tracked `models/best_model.pkl` and the checksum above for the calculator. Keep other training runs, the raw CSV and private metadata out of Git.
4. Deploy the reviewed app and verify the public link in a signed-out browser. Record the URL and the results of all three live cases. Finalize the one-page memo in the notebook with the actual app behavior.
