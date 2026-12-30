import pandas as pd

df = pd.read_csv(
    "data/ecoli_ciprofloxacin_phenotype.csv"
)

# Remove missing assembly IDs
df = df.dropna(
    subset=["assembly_ID"]
).copy()

# Standardize phenotype
df["resistance_phenotype"] = (
    df["resistance_phenotype"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# Keep only Resistant/Susceptible
df = df[
    df["resistance_phenotype"].isin(
        ["resistant", "susceptible"]
    )
].copy()

# Remove conflicting assembly labels
conflicts = (
    df.groupby("assembly_ID")
    ["resistance_phenotype"]
    .nunique()
)

conflicting_ids = conflicts[
    conflicts > 1
].index

df = df[
    ~df["assembly_ID"].isin(
        conflicting_ids
    )
].copy()

# One record per assembly
df = df.drop_duplicates(
    subset=["assembly_ID"]
)

print("=" * 60)
print("CLEAN DATASET")
print("=" * 60)

print("\nTotal clean genomes:", len(df))

print("\nPhenotype counts:")
print(
    df["resistance_phenotype"]
    .value_counts()
)

print(
    "\nMaximum balanced dataset:",
    min(
        df["resistance_phenotype"]
        .value_counts()
    ) * 2
)