# Credit Card Fraud Detection with Supervised Machine Learning

A reproducible comparison of three supervised classifiers for detecting fraudulent credit-card transactions in a highly imbalanced dataset.

## Project overview

This project compares:

- Logistic Regression
- Decision Tree
- Support Vector Machine (RBF kernel)

The aim is to study how different classification approaches identify a rare positive class and how model performance changes when the training data is balanced through random undersampling.

**Dataset:** European credit-card transactions, distributed through the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The published dataset contains 284,807 transactions and 31 columns, including the binary target. Fraud represents approximately 0.17% of transactions.

The dataset is not committed to this repository. Download `creditcard.csv` from the linked source and keep it locally.

## Methodology

1. **Input validation:** check that the CSV contains the binary `Class` target and numeric predictor columns.
2. **Stratified hold-out split:** create training and test partitions while preserving the original class proportions.
3. **Training-fold preprocessing:** apply `RandomUnderSampler` and `StandardScaler` inside an imbalanced-learn pipeline. This ensures undersampling and scaling are fitted within each cross-validation training fold rather than before the split.
4. **Model selection:** use `GridSearchCV` with stratified five-fold cross-validation and F1 scoring to tune each classifier.
5. **Final evaluation:** evaluate the selected estimators on the untouched hold-out test set, which retains the original class imbalance.

The workflow reports precision, recall, F1-score, ROC-AUC, average precision, balanced accuracy, cross-validation F1 and confusion matrices. Precision and recall are both important: a model that catches more fraud may also generate more false alarms.

## Repository contents

| File | Purpose |
|---|---|
| `fraud_detection.py` | Data validation, preprocessing, model selection, evaluation and plot generation |
| `requirements.txt` | Python dependencies |
| `model_comparison_roc.png` | Existing ROC comparison figure |
| `model_comparison_barchart.png` | Existing metric comparison figure |
| `model_comparison_confusion_matrices.png` | Existing confusion-matrix figure |

New results are written to the output directory and are not automatically committed.

> **Reproducibility note:** The three comparison images currently stored in the repository root are retained from the earlier analysis. The updated script changes the preprocessing and cross-validation workflow, so regenerate the figures and metrics with the command below before treating them as results from the revised experiment.

## Run locally

Python 3.10 or later is recommended.

```bash
git clone https://github.com/idrismakr-png/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Put creditcard.csv in the project root, or specify its path:
python fraud_detection.py --data creditcard.csv --output-dir results
```

### Optional parameters

```bash
python fraud_detection.py \
  --data ./data/creditcard.csv \
  --output-dir ./results \
  --test-size 0.30 \
  --cv-folds 5 \
  --random-state 42 \
  --n-jobs 1
```

Use `--n-jobs 1` on machines with limited memory. The RBF SVM grid search can be computationally expensive; reduce the parameter grid or use a smaller development sample when experimenting.

## Generated outputs

The script writes the following to the selected output directory:

- `metrics_comparison.csv` and `metrics_comparison.json` — model metrics and selected parameters.
- `model_comparison_roc.png` — ROC curves.
- `model_comparison_barchart.png` — hold-out metric comparison.
- `model_comparison_confusion_matrices.png` — confusion matrices on the original hold-out distribution.

The numerical results depend on the dataset file and the environment used to run the experiment. No fixed performance score is claimed in this README; run the script to reproduce the current metrics.

## Important interpretation notes

- Random undersampling reduces the number of majority-class examples used for model fitting. It can help expose the minority class during training, but it discards information and may affect generalisation.
- The hold-out test set is deliberately not undersampled. Its original prevalence is retained so that reported precision, recall and confusion matrices reflect the stated test split.
- F1 and ROC-AUC describe different aspects of performance. Average precision is also reported because the positive class is rare.
- This experiment uses one stratified train/test split. It is an educational baseline, not a comprehensive assessment across time periods, institutions or changing fraud patterns.
- Production fraud systems require additional work, including decision-threshold selection based on business costs, probability calibration, drift monitoring, explainability, privacy controls and independent validation.

## Dataset acknowledgement

The project uses the publicly available European cardholder transaction dataset distributed through Kaggle. The dataset is not owned by the author and is not included in this repository.

## Author

**Idris Muhammad Abubakar**  
Electrical Engineering | Network Technology | Computer Engineering

