import pandas as pd
import numpy as np
import glob
import os
import time

# ============================================================
# SETTINGS
# ============================================================

METADATA_FILE = "data/ecoli_ciprofloxacin_50.csv"

FASTA_DIR = "data/ncbi_genomes/ncbi_dataset/data"

OUTPUT_FILE = "data/ecoli_4mer_features.csv"

K = 4


# ============================================================
# GENERATE ALL 4-MERS
# ============================================================

bases = "ACGT"

kmers = []

for a in bases:
    for b in bases:
        for c in bases:
            for d in bases:
                kmers.append(a + b + c + d)

print("Number of possible 4-mers:", len(kmers))


# ============================================================
# K-MER INDEX
# ============================================================

kmer_to_index = {
    kmer: i
    for i, kmer in enumerate(kmers)
}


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

            sequence.append(
                line.upper()
            )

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

        if kmer in kmer_to_index:

            counts[
                kmer_to_index[kmer]
            ] += 1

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
    "\nMetadata genomes:",
    len(metadata)
)


# ============================================================
# PROCESS EACH GENOME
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
            "ERROR:",
            assembly_id,
            "FASTA files found:",
            len(matches)
        )

        continue

    fasta_file = matches[0]

    # Read genome
    sequence = read_fasta(
        fasta_file
    )

    print(
        f"{number}/50",
        assembly_id,
        "length:",
        len(sequence)
    )

    # Calculate features
    features = calculate_kmer_frequency(
        sequence
    )

    # Create row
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
    "Feature matrix shape:",
    feature_df.shape
)

print(
    "Expected:",
    "(50, 258)"
)

print(
    "Time:",
    round(elapsed, 2),
    "seconds"
)

print(
    "\nPhenotypes:"
)

print(
    feature_df["phenotype"].value_counts()
)

print(
    "\nSaved to:",
    OUTPUT_FILE
)