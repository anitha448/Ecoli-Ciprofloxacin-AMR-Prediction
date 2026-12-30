import pandas as pd

# ============================================================
# SETTINGS
# ============================================================

INPUT = "data/ecoli_ciprofloxacin_phenotype.csv"

OUTPUT = "data/ecoli_ciprofloxacin_1000.csv"

N_PER_CLASS = 500

RANDOM_STATE = 42


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT)

print("=" * 60)
print("SELECTING LARGE DATASET")
print("=" * 60)

print("\nOriginal records:", len(df))


# ============================================================
# REMOVE MISSING ASSEMBLY IDs
# ============================================================

df = df.dropna(
    subset=["assembly_ID"]
).copy()


# ============================================================
# STANDARDIZE PHENOTYPE
# ============================================================

df["resistance_phenotype"] = (
    df["resistance_phenotype"]
    .astype(str)
    .str.lower()
    .str.strip()
)


# ============================================================
# KEEP ONLY RESISTANT / SUSCEPTIBLE
# ============================================================

df = df[
    df["resistance_phenotype"].isin(
        ["resistant", "susceptible"]
    )
].copy()


# ============================================================
# REMOVE CONFLICTING ASSEMBLIES
# ============================================================

conflicts = (
    df.groupby("assembly_ID")
    ["resistance_phenotype"]
    .nunique()
)

conflicting_ids = conflicts[
    conflicts > 1
].index

print(
    "\nConflicting assemblies removed:",
    len(conflicting_ids)
)

df = df[
    ~df["assembly_ID"].isin(
        conflicting_ids
    )
].copy()


# ============================================================
# ONE RECORD PER ASSEMBLY
# ============================================================

df = df.drop_duplicates(
    subset=["assembly_ID"]
)


# ============================================================
# SELECT 500 + 500
# ============================================================

resistant = df[
    df["resistance_phenotype"]
    == "resistant"
].sample(
    n=N_PER_CLASS,
    random_state=RANDOM_STATE
)

susceptible = df[
    df["resistance_phenotype"]
    == "susceptible"
].sample(
    n=N_PER_CLASS,
    random_state=RANDOM_STATE
)


selected = pd.concat(
    [
        resistant,
        susceptible
    ],
    ignore_index=True
)


# Shuffle
selected = selected.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)


# ============================================================
# RENAME LABEL
# ============================================================

selected = selected.rename(
    columns={
        "resistance_phenotype":
        "phenotype"
    }
)


# ============================================================
# KEEP RELEVANT COLUMNS
# ============================================================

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


# ============================================================
# SAVE
# ============================================================

selected.to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("DATASET CREATED")
print("=" * 60)

print(
    "\nTotal genomes:",
    len(selected)
)

print("\nPhenotype counts:")

print(
    selected["phenotype"]
    .value_counts()
)

print(
    "\nUnique assemblies:",
    selected["assembly_ID"].nunique()
)

print(
    "\nSaved:",
    OUTPUT
)

