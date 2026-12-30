import pandas as pd

# ------------------------------------------------------------
# Load the E. coli ciprofloxacin phenotype data
# ------------------------------------------------------------

input_file = "data/ecoli_ciprofloxacin_phenotype.csv"

df = pd.read_csv(input_file)

print("Original records:", len(df))


# ------------------------------------------------------------
# Keep only records with an assembly ID
# ------------------------------------------------------------

df = df.dropna(subset=["assembly_ID"]).copy()

print("Records with assembly ID:", len(df))


# ------------------------------------------------------------
# Keep only Resistant and Susceptible
# ------------------------------------------------------------

df["resistance_phenotype"] = (
    df["resistance_phenotype"]
    .astype(str)
    .str.lower()
    .str.strip()
)

df = df[
    df["resistance_phenotype"].isin(
        ["resistant", "susceptible"]
    )
].copy()

print(
    "After keeping Resistant/Susceptible:",
    len(df)
)


# ------------------------------------------------------------
# Check phenotype distribution
# ------------------------------------------------------------

print("\nPhenotype distribution:")

print(
    df["resistance_phenotype"]
    .value_counts()
)


# ------------------------------------------------------------
# Check whether assemblies have conflicting labels
# ------------------------------------------------------------

conflicts = (
    df.groupby("assembly_ID")["resistance_phenotype"]
    .nunique()
)

conflicting_assemblies = conflicts[
    conflicts > 1
].index

print(
    "\nAssemblies with conflicting labels:",
    len(conflicting_assemblies)
)


# ------------------------------------------------------------
# Remove assemblies with conflicting labels
# ------------------------------------------------------------

df = df[
    ~df["assembly_ID"].isin(
        conflicting_assemblies
    )
].copy()

print(
    "Records after removing conflicts:",
    len(df)
)


# ------------------------------------------------------------
# Remove duplicate records for the same assembly
# ------------------------------------------------------------

df = df.drop_duplicates(
    subset=["assembly_ID"]
).copy()

print(
    "Unique assemblies after deduplication:",
    df["assembly_ID"].nunique()
)


# ------------------------------------------------------------
# Check final class counts
# ------------------------------------------------------------

print("\nFinal available classes:")

print(
    df["resistance_phenotype"]
    .value_counts()
)


# ------------------------------------------------------------
# Select 25 Resistant + 25 Susceptible
# ------------------------------------------------------------

resistant = df[
    df["resistance_phenotype"] == "resistant"
].sample(
    n=25,
    random_state=42
)

susceptible = df[
    df["resistance_phenotype"] == "susceptible"
].sample(
    n=25,
    random_state=42
)


# ------------------------------------------------------------
# Combine
# ------------------------------------------------------------

selected = pd.concat(
    [
        resistant,
        susceptible
    ],
    ignore_index=True
)


# Shuffle the dataset
selected = selected.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ------------------------------------------------------------
# Rename phenotype column
# ------------------------------------------------------------

selected = selected.rename(
    columns={
        "resistance_phenotype": "phenotype"
    }
)


# ------------------------------------------------------------
# Keep useful columns
# ------------------------------------------------------------

selected = selected[
    [
        "BioSample_ID",
        "assembly_ID",
        "organism",
        "antibiotic_name",
        "phenotype",
        "collection_year",
        "country"
    ]
]


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

output_file = (
    "data/ecoli_ciprofloxacin_50.csv"
)

selected.to_csv(
    output_file,
    index=False
)


# ------------------------------------------------------------
# Print final dataset
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FINAL DATASET")
print("=" * 60)

print(
    "Number of genomes:",
    len(selected)
)

print("\nPhenotypes:")

print(
    selected["phenotype"]
    .value_counts()
)

print("\nAssemblies:")

print(
    selected["assembly_ID"].tolist()
)

print(
    "\nSaved to:",
    output_file
)