"""Compare supervised-learning baselines for credit-card fraud detection.

The dataset is expected to contain numeric features and a binary target column
named Class. Resampling and scaling are performed inside each cross-validation
fold through an imbalanced-learn pipeline, keeping the hold-out test set in its
original class distribution.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare fraud-detection classifiers."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("creditcard.csv"),
        help="Path to the dataset CSV (default: ./creditcard.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for metrics and plots (default: ./results).",
    )
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs for grid search; use 1 if memory is limited.",
    )
    return parser.parse_args()


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download creditcard.csv and pass "
            "--data PATH, or place it in the project root."
        )

    data = pd.read_csv(path)
    if "Class" not in data.columns:
        raise ValueError("The dataset must contain a target column named 'Class'.")
    if data.empty:
        raise ValueError("The dataset is empty.")

    target = data["Class"]
    classes = set(pd.Series(target.dropna().unique()).tolist())
    if classes != {0, 1}:
        raise ValueError(
            "The Class column must contain both binary labels 0 (legitimate) "
            "and 1 (fraud)."
        )
    if data.isna().any().any():
        raise ValueError(
            "The dataset contains missing values. Resolve them explicitly "
            "before running this baseline."
        )

    features = data.drop(columns=["Class"])
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All predictor columns must be numeric.")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Predictor columns contain infinite or non-finite values.")

    return features, target.astype(int)


def build_pipeline(estimator: Any, random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("sampling", RandomUnderSampler(random_state=random_state)),
            ("scaling", StandardScaler()),
            ("classifier", estimator),
        ]
    )


def evaluate_model(
    name: str,
    search: GridSearchCV,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    started = time.perf_counter()
    search.fit(x_train, y_train)
    elapsed = time.perf_counter() - started

    estimator = search.best_estimator_
    predictions = estimator.predict(x_test)
    probabilities = estimator.predict_proba(x_test)[:, 1]

    metrics: dict[str, Any] = {
        "model": name,
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(y_test, probabilities),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "best_cv_f1": search.best_score_,
        "training_and_search_time_seconds": elapsed,
        "best_parameters": json.dumps(search.best_params_, sort_keys=True),
    }
    print(f"\n{'=' * 68}\n{name}\n{'=' * 68}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Cross-validation F1: {search.best_score_:.4f}")
    print(f"Hold-out precision: {metrics['precision']:.4f}")
    print(f"Hold-out recall: {metrics['recall']:.4f}")
    print(f"Hold-out F1: {metrics['f1_score']:.4f}")
    print(f"Hold-out ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"Hold-out average precision: {metrics['average_precision']:.4f}")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Legitimate", "Fraud"],
            zero_division=0,
        )
    )
    return metrics, predictions, probabilities


def save_visualisations(
    output_dir: Path,
    y_test: pd.Series,
    results: dict[str, dict[str, Any]],
) -> None:
    # ROC curves
    fig, ax = plt.subplots(figsize=(9, 7))
    for name, result in results.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test, result["probabilities"]
        )
        auc = roc_auc_score(y_test, result["probabilities"])
        ax.plot(
            false_positive_rate,
            true_positive_rate,
            linewidth=2,
            label=f"{name} (AUC = {auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate (Recall)",
        title="ROC Curves — Credit Card Fraud Detection",
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_roc.png", dpi=300)
    plt.close(fig)

    # Metric comparison includes average precision because the positive class
    # is rare and precision-recall behaviour is operationally important.
    metric_names = [
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
    ]
    labels = ["Precision", "Recall", "F1", "ROC-AUC", "Avg. precision"]
    model_names = list(results)
    x = np.arange(len(metric_names))
    width = 0.8 / max(len(model_names), 1)

    fig, ax = plt.subplots(figsize=(12, 6))
    for index, name in enumerate(model_names):
        values = [results[name]["metrics"][metric] for metric in metric_names]
        offsets = x - 0.4 + width / 2 + index * width
        ax.bar(offsets, values, width, label=name)
    ax.set(
        ylabel="Score",
        title="Hold-out Performance Comparison",
        xticks=x,
        xticklabels=labels,
        ylim=(0, 1.05),
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_barchart.png", dpi=300)
    plt.close(fig)

    # Confusion matrices are computed on the original imbalanced test set.
    fig, axes = plt.subplots(1, len(model_names), figsize=(5 * len(model_names), 4))
    if len(model_names) == 1:
        axes = [axes]
    for ax, name in zip(axes, model_names):
        matrix = confusion_matrix(y_test, results[name]["predictions"], labels=[0, 1])
        image = ax.imshow(matrix, interpolation="nearest")
        ax.set(
            title=name,
            xlabel="Predicted label",
            ylabel="True label",
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Legitimate", "Fraud"],
            yticklabels=["Legitimate", "Fraud"],
        )
        threshold = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                ax.text(
                    column,
                    row,
                    f"{matrix[row, column]:,}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > threshold else "black",
                )
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.04, label="Transactions")
    fig.suptitle("Confusion Matrices — Hold-out Test Set")
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_confusion_matrices.png", dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2.")

    x, y = load_dataset(args.data)
    print("CREDIT CARD FRAUD DETECTION")
    print(f"Dataset shape: {x.shape[0]:,} rows x {x.shape[1]} features")
    print(f"Fraud cases: {(y == 1).sum():,}")
    print(f"Legitimate cases: {(y == 0).sum():,}")
    print(f"Fraud prevalence: {y.mean() * 100:.4f}%")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )
    if int(y_train.value_counts().min()) < args.cv_folds:
        raise ValueError(
            "The minority class in the training split has fewer examples "
            "than the requested number of CV folds."
        )

    cv = StratifiedKFold(
        n_splits=args.cv_folds,
        shuffle=True,
        random_state=args.random_state,
    )

    model_grids = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=args.random_state),
            {"classifier__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=args.random_state),
            {
                "classifier__max_depth": [3, 5, 7, 10, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__criterion": ["gini", "entropy"],
            },
        ),
        "Support Vector Machine": (
            SVC(kernel="rbf", probability=True, random_state=args.random_state),
            {
                "classifier__C": [0.1, 1, 10, 100],
                "classifier__gamma": [0.001, 0.01, 0.1, 1],
            },
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for name, (classifier, parameter_grid) in model_grids.items():
        pipeline = build_pipeline(classifier, args.random_state)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring="f1",
            cv=cv,
            n_jobs=args.n_jobs,
            refit=True,
            error_score="raise",
            return_train_score=False,
        )
        metrics, predictions, probabilities = evaluate_model(
            name, search, x_train, y_train, x_test, y_test
        )
        summary_rows.append(metrics)
        all_results[name] = {
            "metrics": metrics,
            "predictions": predictions,
            "probabilities": probabilities,
        }

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "metrics_comparison.csv", index=False)
    with (args.output_dir / "metrics_comparison.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary_rows, file, indent=2)

    save_visualisations(args.output_dir, y_test, all_results)
    print("\nSaved outputs:")
    for output in sorted(args.output_dir.iterdir()):
        if output.is_file():
            print(f"  {output}")
    print("\nEvaluation complete. Review precision and recall together.")
    print("The preferred operating point depends on the cost of missed fraud")
    print("versus the cost of investigating legitimate transactions.")


if __name__ == "__main__":
    main()
