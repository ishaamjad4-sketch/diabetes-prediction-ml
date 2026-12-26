# Diabetes Prediction ML Lab

A reproducible, educational machine-learning project for binary classification using a linear support vector machine (SVM). Includes a training CLI, evaluation report, example inference, optional Streamlit interface and automated tests.

> **Research demo only.** This model is not clinically validated and must not be used for diagnosis, treatment decisions or individual medical advice.

## Project highlights

- **Reproducible training** with a fixed, stratified 80/20 holdout split.
- **Leakage-aware preprocessing** using a scikit-learn pipeline. Missing-value imputation and scaling are fitted on training data only.
- **Multiple evaluation measures** including accuracy, precision, recall, specificity, F1, ROC AUC and a confusion matrix.
- **Reusable inference** via the command line or an optional interactive interface.
- **Automated tests** and GitHub Actions for core behavior.

## Quick start

Use Python 3.11 or 3.12. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
python -m pip install -e .
diabetes-ml train
diabetes-ml predict --input examples/patient.json
```

Training writes `artifacts/svm.joblib` and `artifacts/metrics.json`. The model is generated locally and is excluded from Git. Load only model files you trust.

### Interactive demo

```bash
python -m pip install -e ".[app]"
streamlit run streamlit_app.py
```

Train first. The interface accepts example measurements and displays the model class with a research-use notice.

## How it works

1. **Load** the CSV and validate the eight input columns and binary `Outcome` target.
2. **Split** the rows into stratified training and holdout sets using seed 42 by default.
3. **Prepare** the measurements. Zero placeholders in glucose, blood pressure, skin thickness, insulin and BMI are marked missing. Median imputation and standardization are learned from the training set.
4. **Train** a linear SVM with C=1.0.
5. **Evaluate** on the untouched holdout and save the model and metrics.

The original notebook used a linear SVM and scaled the full dataset before splitting. This implementation retains the model family while moving preprocessing into the pipeline and adding explicit missing-value handling. Its scores therefore may differ from the original notebook.

## Repository layout

```text
data/diabetes.csv             Public research dataset
examples/patient.json        Synthetic input example
src/diabetes_ml/
  schema.py                  Feature validation and missing-value rules
  model.py                   Pipeline, evaluation and inference
  cli.py                     Command-line interface
streamlit_app.py             Optional interactive demo
tests/                       Unit and integration tests
.github/workflows/tests.yml  CI test workflow
```

## Commands

```bash
diabetes-ml train --data data/diabetes.csv --seed 42
diabetes-ml predict --model artifacts/svm.joblib --input examples/patient.json
python -m unittest discover -s tests -v
```

## Example evaluation

With seed 42, the included dataset produced the following holdout results on 154 rows.

| Metric | Result |
| --- | ---: |
| Accuracy | 70.13% |
| Precision | 59.09% |
| Recall | 48.15% |
| Specificity | 82.00% |
| F1 | 0.531 |
| ROC AUC | 0.813 |

The confusion matrix contains 82 true negatives, 18 false positives, 28 false negatives and 26 true positives. The low recall is an important limitation. These figures describe this split only. See `reports/holdout_metrics.json` for the full report.

## Data and limitations

The included CSV is the Pima Indians Diabetes dataset, obtained from the [Plotly datasets mirror](https://github.com/plotly/datasets/blob/master/diabetes.csv). The original dataset is associated with the National Institute of Diabetes and Digestive and Kidney Diseases. The file is included for reproducibility. The dataset contains 768 records and eight predictors. Its population is limited, so performance cannot be assumed to generalize to other populations. Missing-value conventions are dataset-specific. See the [dataset documentation](https://search.r-project.org/CRAN/refmans/VIM/html/diabetes.html) for context.

The holdout metrics are estimates from one split. Clinical deployment would require independent validation, appropriate governance and expert review. The model output is a class label, not a diagnosis or calibrated probability.

## Attribution

Original project concept and linear SVM workflow were supplied in the existing project notebook. Dataset attribution is provided above. Code has been reorganized into a reproducible educational application.
