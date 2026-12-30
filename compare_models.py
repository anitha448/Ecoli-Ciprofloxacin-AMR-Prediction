import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    "data/ecoli_4mer_features.csv"
)

feature_columns = [
    c for c in df.columns
    if c not in ["assembly_ID", "phenotype"]
]

X = df[feature_columns]

y = df["phenotype"].map({
    "susceptible": 0,
    "resistant": 1
})


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# MODELS
# ============================================================

models = {

    "Logistic Regression": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                max_iter=5000,
                random_state=42
            )
        )
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Linear SVM": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LinearSVC(
                class_weight="balanced",
                max_iter=5000,
                random_state=42
            )
        )
    ])
}


# ============================================================
# METRICS
# ============================================================

scoring = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "mcc": "matthews_corrcoef",
    "accuracy": "accuracy"
}


# ============================================================
# RUN MODELS
# ============================================================

all_results = []


for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    row = {
        "Model": name,

        "ROC-AUC mean":
            results["test_roc_auc"].mean(),

        "ROC-AUC SD":
            results["test_roc_auc"].std(),

        "PR-AUC mean":
            results["test_pr_auc"].mean(),

        "PR-AUC SD":
            results["test_pr_auc"].std(),

        "F1 mean":
            results["test_f1"].mean(),

        "F1 SD":
            results["test_f1"].std(),

        "MCC mean":
            results["test_mcc"].mean(),

        "MCC SD":
            results["test_mcc"].std(),

        "Accuracy mean":
            results["test_accuracy"].mean(),

        "Accuracy SD":
            results["test_accuracy"].std()
    }

    all_results.append(row)

    print(
        "ROC-AUC:",
        results["test_roc_auc"].mean(),
        "+/-",
        results["test_roc_auc"].std()
    )

    print(
        "PR-AUC:",
        results["test_pr_auc"].mean(),
        "+/-",
        results["test_pr_auc"].std()
    )

    print(
        "F1:",
        results["test_f1"].mean(),
        "+/-",
        results["test_f1"].std()
    )

    print(
        "MCC:",
        results["test_mcc"].mean(),
        "+/-",
        results["test_mcc"].std()
    )

    print(
        "Accuracy:",
        results["test_accuracy"].mean(),
        "+/-",
        results["test_accuracy"].std()
    )


# ============================================================
# COMPARISON TABLE
# ============================================================

comparison = pd.DataFrame(
    all_results
)

comparison = comparison.round(4)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    comparison.to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

comparison.to_csv(
    "results/model_comparison_cv.csv",
    index=False
)

print(
    "\nSaved:"
    " results/model_comparison_cv.csv"
)