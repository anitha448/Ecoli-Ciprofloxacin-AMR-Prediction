import pandas as pd
import numpy as np
import glob
import os
import time

# ============================================================
# SETTINGS
# ============================================================

METADATA_FILE = "data/ecoli_ciprofloxacin_1000.csv"

FASTA_DIR = "data/ncbi_genomes_1000/ncbi_dataset/data"

OUTPUT_FILE = "data/ecoli_4mer_features_1000.csv"

K = 4


# ============================================================
# GENERATE ALL 256 4-MERS
# ============================================================

bases = "ACGT"

kmers = [
    a + b + c + d
    for a in bases
    for b in bases
    for c in bases
    for d in bases
]

kmer_to_index = {
    kmer: i
    for i, kmer in enumerate(kmers)
}

print("=" * 60)
print("1000-GENOME 4-MER FEATURE EXTRACTION")
print("=" * 60)

print("\nNumber of 4-mers:", len(kmers))


# ============================================================
# READ FASTA
# ============================================================

def read_fasta(filename):

    sequence = []

    with open(filename, "r") as f:

        for line in f:

            line = line.strip()

            if line.startswith(">"):
                continue

            sequence.append(line.upper())

    return "".join(sequence)


# ============================================================
# CALCULATE 4-MER FREQUENCIES
# ============================================================

def calculate_kmer_frequency(sequence):

    counts = np.zeros(
        len(kmers),
        dtype=np.float32
    )

    valid_count = 0

    for i in range(
        len(sequence) - K + 1
    ):

        kmer = sequence[
            i:i + K
        ]

        index = kmer_to_index.get(kmer)

        if index is not None:

            counts[index] += 1

            valid_count += 1

    if valid_count > 0:

        counts /= valid_count

    return counts


# ============================================================
# LOAD METADATA
# ============================================================

metadata = pd.read_csv(
    METADATA_FILE
)

print(
    "Metadata genomes:",
    len(metadata)
)


# ============================================================
# PROCESS GENOMES
# ============================================================

feature_rows = []

start_time = time.time()

for number, (_, row) in enumerate(
    metadata.iterrows(),
    start=1
):

    assembly_id = str(
        row["assembly_ID"]
    )

    phenotype = row["phenotype"]

    # Find FASTA
    pattern = os.path.join(
        FASTA_DIR,
        assembly_id,
        "*_genomic.fna"
    )

    matches = glob.glob(pattern)

    if len(matches) != 1:

        print(
            f"ERROR: {assembly_id} "
            f"FASTA files found: {len(matches)}"
        )

        continue

    fasta_file = matches[0]

    # Read genome
    sequence = read_fasta(
        fasta_file
    )

    # Calculate 4-mer frequencies
    features = calculate_kmer_frequency(
        sequence
    )

    # Build row
    row_data = {
        "assembly_ID": assembly_id,
        "phenotype": phenotype
    }

    for kmer, value in zip(
        kmers,
        features
    ):

        row_data[kmer] = value

    feature_rows.append(
        row_data
    )

    # Progress every 50 genomes
    if number % 50 == 0:

        elapsed = time.time() - start_time

        print(
            f"{number}/1000 genomes processed "
            f"({elapsed / 60:.1f} min)"
        )


# ============================================================
# CREATE DATAFRAME
# ============================================================

feature_df = pd.DataFrame(
    feature_rows
)


# ============================================================
# SAVE
# ============================================================

feature_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

elapsed = time.time() - start_time

print("\n" + "=" * 60)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 60)

print(
    "\nFeature matrix shape:",
    feature_df.shape
)

print(
    "Expected:",
    "(1000, 258)"
)

print(
    "\nPhenotype counts:"
)

print(
    feature_df["phenotype"].value_counts()
)

print(
    "\nTotal time:",
    round(elapsed / 60, 2),
    "minutes"
)

print(
    "\nSaved:",
    OUTPUT_FILE
)