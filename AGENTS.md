# Instructions for coding agents

These rules apply to the entire repository. Start by reading README.md and checking the current branch, working tree and relevant changes.

## Scope and ownership

- During setup, limit work to repository structure, documentation and configuration. Wait for an explicit development task before writing training code, implementing the app or deploying.
- Use `ml-development` for data preparation, notebooks, evaluation and model artifacts. Use `app-development` for Streamlit, validation, integration tests and deployment work.
- Coordinate changes to shared dependencies, input fields, class labels, thresholds and artifact formats with both teammates. Document any compatibility impact in the pull request.
- Preserve existing files and uncommitted changes. Stop if an edit would overwrite someone else's work. Do not delete files or branches, force-push, rewrite shared history or change repository access without explicit authorization.

## Data and experiments

- Keep private data, secrets, local configuration and model binaries out of Git. Check notebook outputs, error traces and staged diffs before publishing.
- Never fabricate data, metrics, figures, trained models or deployment status. Label planned and incomplete work clearly.
- Record data provenance, split rules, seeds and dependency versions. Exclude identifiers and features that reveal future churn.
- Fit encoders, scaling, imputation and any resampling inside training folds. Use the same validation splits for model comparisons. Reserve the held-out test set for the frozen pipeline.
- Serialize preprocessing and prediction together. Verify provenance and integrity before loading any pickle or joblib artifact.

## Application contract

- Agree on input names, order, units, allowed categories, missing values and the positive churn class. Check the fitted class order before reading probabilities.
- Document risk thresholds and discount rules separately. Present discounts as recommendations. Do not log customer details or issue real offers.
- Check valid and invalid inputs, class mapping, threshold boundaries and missing or incompatible model behavior. Compare predictions before and after serialization.

## Review and verification

- Review `git status --short --branch`, `git diff --check` and `git diff --cached --check`. Stage only intended paths.
- For documentation, verify paths, links and commands. For code, run relevant tests and reproducibility checks. Report exactly what passed, failed or could not be run.
- Push only to the assigned development branch. Open a pull request to `main` with scope, verification, remaining risks and any handoff requirements. Use draft status while incomplete.
- Require approval from the other teammate after the latest changes. Never self-approve, bypass protections, merge unreviewed work or deploy without authorization.
