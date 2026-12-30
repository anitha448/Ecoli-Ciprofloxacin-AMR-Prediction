import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    accuracy_score
)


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

X = df[kmer_columns].values

y = df["phenotype"].map({
    "susceptible": 0,
    "resistant": 1
}).values

print("=" * 60)
print("GENOMIC RELATEDNESS / GROUPED VALIDATION")
print("=" * 60)

print("\nDataset:", X.shape)
print("Resistant:", np.sum(y == 1))
print("Susceptible:", np.sum(y == 0))


# ============================================================
# STANDARDIZE 4-MER FEATURES
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ============================================================
# PCA
# ============================================================

print("\nRunning PCA...")

pca = PCA(
    n_components=20,
    random_state=42
)

X_pca = pca.fit_transform(X_scaled)

print(
    "Variance explained by 20 PCs:",
    round(pca.explained_variance_ratio_.sum(), 4)
)


# ============================================================
# CLUSTER GENOMES
# ============================================================

# We use 20 approximate genomic groups.
# Related genomes are therefore more likely to remain
# together during grouped cross-validation.

N_GROUPS = 20

print(
    f"\nClustering genomes into {N_GROUPS} groups..."
)

clusterer = AgglomerativeClustering(
    n_clusters=N_GROUPS,
    linkage="ward"
)

groups = clusterer.fit_predict(X_pca)


# ============================================================
# GROUP INFORMATION
# ============================================================

group_table = pd.DataFrame({
    "group": groups,
    "phenotype": y
})

print("\nGroup sizes:")
print(
    group_table["group"].value_counts().sort_index()
)

print("\nResistance distribution by group:")

group_summary = pd.crosstab(
    group_table["group"],
    group_table["phenotype"]
)

group_summary.columns = [
    "Susceptible",
    "Resistant"
]

print(group_summary)


# ============================================================
# GROUPED CROSS-VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("5-FOLD GROUPED CROSS-VALIDATION")
print("=" * 60)

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "logistic",
        LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        )
    )
])


results = []


for fold, (train_idx, test_idx) in enumerate(
    cv.split(
        X,
        y,
        groups=groups
    ),
    start=1
):

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])

    print("\n" + "-" * 60)
    print(f"FOLD {fold}")

    print(
        "Training genomes:",
        len(train_idx)
    )

    print(
        "Testing genomes:",
        len(test_idx)
    )

    print(
        "Training groups:",
        len(train_groups)
    )

    print(
        "Testing groups:",
        len(test_groups)
    )

    # Check that groups do not overlap
    overlap = train_groups.intersection(
        test_groups
    )

    print(
        "Group overlap:",
        len(overlap)
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    mcc = matthews_corrcoef(
        y_test,
        predictions
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(
        f"ROC-AUC: {roc_auc:.4f}"
    )

    print(
        f"PR-AUC:  {pr_auc:.4f}"
    )

    print(
        f"F1:      {f1:.4f}"
    )

    print(
        f"MCC:     {mcc:.4f}"
    )

    print(
        f"Accuracy:{accuracy:.4f}"
    )

    results.append({
        "fold": fold,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "F1": f1,
        "MCC": mcc,
        "Accuracy": accuracy
    })


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("GROUPED CV RESULTS")
print("=" * 60)

print(
    results_df.round(4).to_string(
        index=False
    )
)


print("\n" + "=" * 60)
print("MEAN ± SD")
print("=" * 60)

for metric in [
    "ROC-AUC",
    "PR-AUC",
    "F1",
    "MCC",
    "Accuracy"
]:

    print(
        f"{metric}: "
        f"{results_df[metric].mean():.4f} "
        f"+/- "
        f"{results_df[metric].std():.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    "results/relatedness_grouped_cv_1000.csv",
    index=False
)

group_summary.to_csv(
    "results/genomic_relatedness_groups_1000.csv"
)

print("\nSaved:")
print(
    "results/relatedness_grouped_cv_1000.csv"
)

print(
    "results/genomic_relatedness_groups_1000.csv"
)