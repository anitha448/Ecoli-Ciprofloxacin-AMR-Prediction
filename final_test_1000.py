import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
C = 0.3


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    "data/ecoli_4mer_features_1000.csv"
)

kmer_columns = [
    c for c in df.columns
    if len(c) == 4
    and set(c).issubset(set("ACGT"))
]

X = df[kmer_columns]

y = df["phenotype"].map({
    "susceptible": 0,
    "resistant": 1
})


print("=" * 60)
print("FINAL HELD-OUT TEST EVALUATION")
print("=" * 60)

print("\nDataset:", X.shape)

print("\nClass distribution:")
print(y.value_counts())


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)


print("\n" + "=" * 60)
print("FINAL TRAIN / TEST SPLIT")
print("=" * 60)

print(
    "\nTraining genomes:",
    len(X_train)
)

print(
    "Test genomes:",
    len(X_test)
)

print("\nTraining classes:")
print(y_train.value_counts())

print("\nTest classes:")
print(y_test.value_counts())


# ============================================================
# FINAL LOCKED MODEL
# ============================================================

model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "logistic",
        LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_STATE
        )
    )
])


print("\n" + "=" * 60)
print("TRAINING FINAL MODEL")
print("=" * 60)

print("\nModel: Logistic Regression")
print("C:", C)
print("Features:", len(kmer_columns))

model.fit(
    X_train,
    y_train
)

print("\nTraining completed.")


# ============================================================
# PREDICTIONS
# ============================================================

y_probability = model.predict_proba(
    X_test
)[:, 1]

y_prediction = (
    y_probability >= 0.5
).astype(int)


# ============================================================
# METRICS
# ============================================================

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

accuracy = accuracy_score(
    y_test,
    y_prediction
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_prediction
)

tn, fp, fn, tp = cm.ravel()


sensitivity = tp / (tp + fn)

specificity = tn / (tn + fp)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("FINAL HELD-OUT TEST RESULTS")
print("=" * 60)

print(
    f"\nROC-AUC:    {roc_auc:.4f}"
)

print(
    f"PR-AUC:     {pr_auc:.4f}"
)

print(
    f"F1-score:   {f1:.4f}"
)

print(
    f"MCC:        {mcc:.4f}"
)

print(
    f"Accuracy:   {accuracy:.4f}"
)

print(
    f"Sensitivity: {sensitivity:.4f}"
)

print(
    f"Specificity: {specificity:.4f}"
)


print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(
    "\n                Predicted"
)

print(
    "              Susceptible  Resistant"
)

print(
    f"Actual Susceptible    {tn:4d}        {fp:4d}"
)

print(
    f"Actual Resistant      {fn:4d}        {tp:4d}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_prediction,
        target_names=[
            "Susceptible",
            "Resistant"
        ],
        zero_division=0
    )
)


# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    y_probability
)

plt.figure(
    figsize=(7, 6)
)

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {roc_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "Final Held-Out Test ROC Curve"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "results/final_test_roc_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

precision, recall, pr_thresholds = precision_recall_curve(
    y_test,
    y_probability
)

plt.figure(
    figsize=(7, 6)
)

plt.plot(
    recall,
    precision,
    label=f"PR-AUC = {pr_auc:.3f}"
)

plt.xlabel(
    "Recall"
)

plt.ylabel(
    "Precision"
)

plt.title(
    "Final Held-Out Test Precision-Recall Curve"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "results/final_test_pr_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# SAVE PREDICTIONS
# ============================================================

test_results = df.loc[
    X_test.index,
    ["assembly_ID"]
].copy()

test_results["true_phenotype"] = y_test.values

test_results["predicted_phenotype"] = np.where(
    y_prediction == 1,
    "resistant",
    "susceptible"
)

test_results["resistant_probability"] = y_probability

test_results.to_csv(
    "results/final_test_predictions_1000.csv",
    index=False
)

# ============================================================
# SAVE METRICS
# ============================================================

metrics = pd.DataFrame({
    "Metric": [
        "ROC-AUC",
        "PR-AUC",
        "F1",
        "MCC",
        "Accuracy",
        "Sensitivity",
        "Specificity"
    ],
    "Value": [
        roc_auc,
        pr_auc,
        f1,
        mcc,
        accuracy,
        sensitivity,
        specificity
    ]
})

metrics.to_csv(
    "results/final_test_metrics_1000.csv",
    index=False
)


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(
    "\nresults/final_test_metrics_1000.csv"
)

print(
    "results/final_test_predictions_1000.csv"
)

print(
    "results/final_test_roc_curve.png"
)

print(
    "results/final_test_pr_curve.png"
)