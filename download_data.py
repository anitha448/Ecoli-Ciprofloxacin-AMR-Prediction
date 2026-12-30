import pandas as pd

url = "https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/2026-07/phenotype.parquet"

print("Reading AMR phenotype data...")

df = pd.read_parquet(url)

# ------------------------------------------------------------
# Select E. coli
# ------------------------------------------------------------

ecoli = df[
    df["species"].astype(str)
    .str.lower()
    .str.contains("escherichia coli", na=False)
].copy()

print("\nTotal E. coli records:", len(ecoli))


# ------------------------------------------------------------
# Select ciprofloxacin
# ------------------------------------------------------------

cipro = ecoli[
    ecoli["antibiotic_name"].astype(str).str.lower()
    == "ciprofloxacin"
].copy()

print("Ciprofloxacin records:", len(cipro))


# ------------------------------------------------------------
# Show resistance phenotype distribution
# ------------------------------------------------------------

print("\nResistance phenotype distribution:")

print(
    cipro["resistance_phenotype"]
    .value_counts(dropna=False)
)


# ------------------------------------------------------------
# Show unique assemblies
# ------------------------------------------------------------

print("\nUnique assemblies:")

print(
    cipro["assembly_ID"].nunique()
)


# ------------------------------------------------------------
# Show example records
# ------------------------------------------------------------

print("\nFirst 10 ciprofloxacin records:")

print(
    cipro[
        [
            "BioSample_ID",
            "assembly_ID",
            "organism",
            "antibiotic_name",
            "resistance_phenotype"
        ]
    ].head(10).to_string(index=False)
)


# ------------------------------------------------------------
# Save only ciprofloxacin phenotype data
# ------------------------------------------------------------

cipro.to_csv(
    "data/ecoli_ciprofloxacin_phenotype.csv",
    index=False
)

print(
    "\nSaved:"
    "\ndata/ecoli_ciprofloxacin_phenotype.csv"
)