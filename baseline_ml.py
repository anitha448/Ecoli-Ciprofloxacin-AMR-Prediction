import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. LOAD DATA
# ============================================================

file = "data/ecoli_4mer_features.csv"

df = pd.read_csv(file)

print("=" * 60)
print("E. COLI BASELINE ML")
print("=" * 60)

print("\nDataset shape:")
print(df.shape)


# ============================================================
# 2. SEPARATE FEATURES AND LABEL
# ============================================================

feature_columns = [
    column
    for column in df.columns
    if column not in [
        "assembly_ID",
        "phenotype"
    ]
]

X = df[feature_columns]

y = (
    df["phenotype"]
    .map({
        "susceptible": 0,
        "resistant": 1
    })
)


print("\nFeatures:", X.shape)
print("Labels:", y.shape)

print("\nClass distribution:")
print(
    df["phenotype"].value_counts()
)


# ============================================================
# 3. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    stratify=y,

    random_state=42
)


print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)

print(
    "X_train:",
    X_train.shape
)

print(
    "X_test:",
    X_test.shape
)

print("\nTraining labels:")
print(
    y_train.value_counts()
)

print("\nTest labels:")
print(
    y_test.value_counts()
)


# ============================================================
# 4. LOGISTIC REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("TRAINING LOGISTIC REGRESSION")
print("=" * 60)

model = LogisticRegression(

    class_weight="balanced",

    max_iter=5000,

    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Training completed.")


# ============================================================
# 5. PREDICTIONS
# ============================================================

y_probability = model.predict_proba(
    X_test
)[:, 1]

y_prediction = (
    y_probability >= 0.50
).astype(int)


# ============================================================
# 6. METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_prediction
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

pr_auc = average_precision_score(
    y_test,
    y_probability
)

f1 = f1_score(
    y_test,
    y_prediction
)

mcc = matthews_corrcoef(
    y_test,
    y_prediction
)


# ============================================================
# 7. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_prediction
)

tn, fp, fn, tp = cm.ravel()

sensitivity = (
    tp / (tp + fn)
)

specificity = (
    tn / (tn + fp)
)


# ============================================================
# 8. PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION RESULTS")
print("=" * 60)

print(
    f"Accuracy:    {accuracy:.4f}"
)

print(
    f"ROC-AUC:     {roc_auc:.4f}"
)

print(
    f"PR-AUC:      {pr_auc:.4f}"
)

print(
    f"F1-score:    {f1:.4f}"
)

print(
    f"MCC:         {mcc:.4f}"
)

print(
    f"Sensitivity: {sensitivity:.4f}"
)

print(
    f"Specificity: {specificity:.4f}"
)


print("\nConfusion Matrix:")

print(cm)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_prediction,
        target_names=[
            "Susceptible",
            "Resistant"
        ]
    )
)