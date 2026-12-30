import pandas as pd

print("=" * 60)
print("1000-GENOME 4-MER FEATURE QC")
print("=" * 60)

df = pd.read_csv(
    "data/ecoli_4mer_features_1000.csv"
)

print("\nShape:")
print(df.shape)

# ------------------------------------------------------------
# Phenotype
# ------------------------------------------------------------

print("\nPhenotype counts:")
print(df["phenotype"].value_counts())

# ------------------------------------------------------------
# Identify 4-mers
# ------------------------------------------------------------

kmer_columns = [
    c for c in df.columns
    if len(c) == 4
    and set(c).issubset(set("ACGT"))
]

print(
    "\nNumber of 4-mers:",
    len(kmer_columns)
)

# ------------------------------------------------------------
# Missing values
# ------------------------------------------------------------

print("\nMissing values:")
print(
    df[kmer_columns].isna().sum().sum()
)

# ------------------------------------------------------------
# Feature range
# ------------------------------------------------------------

print("\nFeature value range:")

print(
    "Minimum:",
    df[kmer_columns].min().min()
)

print(
    "Maximum:",
    df[kmer_columns].max().max()
)

# ------------------------------------------------------------
# Frequency sums
# ------------------------------------------------------------

row_sums = df[kmer_columns].sum(axis=1)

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
# Duplicate feature rows
# ------------------------------------------------------------

print("\nDuplicate feature rows:")

print(
    df[kmer_columns].duplicated().sum()
)

# ------------------------------------------------------------
# Duplicate assembly IDs
# ------------------------------------------------------------

print("\nDuplicate assembly IDs:")

print(
    df["assembly_ID"].duplicated().sum()
)

# ------------------------------------------------------------
# Zero variance
# ------------------------------------------------------------

print("\nZero-variance 4-mers:")

print(
    (df[kmer_columns].nunique() <= 1).sum()
)

print("\nQC completed.")