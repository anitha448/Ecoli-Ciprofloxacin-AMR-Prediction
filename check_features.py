import pandas as pd
import numpy as np

# Load feature matrix
file = "data/ecoli_4mer_features.csv"

df = pd.read_csv(file)

print("=" * 60)
print("4-MER FEATURE QC")
print("=" * 60)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns[:10].tolist(), "...")

# ------------------------------------------------------------
# Check labels
# ------------------------------------------------------------

print("\nPhenotype counts:")
print(df["phenotype"].value_counts())

# ------------------------------------------------------------
# Separate features
# ------------------------------------------------------------

feature_columns = [
    column
    for column in df.columns
    if column not in ["assembly_ID", "phenotype"]
]

X = df[feature_columns]

# ------------------------------------------------------------
# Missing values
# ------------------------------------------------------------

print("\nMissing values:")
print(X.isna().sum().sum())

# ------------------------------------------------------------
# Check 4-mer frequencies
# ------------------------------------------------------------

print("\nFeature value range:")
print("Minimum:", X.min().min())
print("Maximum:", X.max().max())

# ------------------------------------------------------------
# Check frequency sums
# ------------------------------------------------------------

row_sums = X.sum(axis=1)

print("\n4-mer frequency sums:")

print(
    "Minimum:",
    row_sums.min()
)

print(
    "Maximum:",
    row_sums.max()
)

print(
    "Mean:",
    row_sums.mean()
)

# ------------------------------------------------------------
# Check duplicate genomes
# ------------------------------------------------------------

print("\nDuplicate feature rows:")

print(
    X.duplicated().sum()
)

# ------------------------------------------------------------
# Check zero-variance features
# ------------------------------------------------------------

zero_variance = (
    X.nunique() <= 1
).sum()

print(
    "\nZero-variance 4-mers:",
    zero_variance
)

print("\nQC completed.")