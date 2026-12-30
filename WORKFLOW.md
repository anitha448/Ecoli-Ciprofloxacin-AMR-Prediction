
# Computational Workflow

## 1. Overview

This project investigates ciprofloxacin resistance prediction
in Escherichia coli using genomic 4-mer frequencies,
machine learning, statistical analysis and
composition-based grouped validation.

The project consists of two phases:

- Pilot analysis using 50 genomes.
- Expanded analysis using 1,000 genomes.

## 2. Environment Setup

Python version: 3.11.9

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data results
```

## 3. Main Analysis Pipeline

### Stage 1: Phenotype Data Acquisition

```bash
python download_data.py
```

Source: EBI AMR Portal, July 2026 release.

Output:
- data/ecoli_ciprofloxacin_phenotype.csv

### Stage 2: Dataset Preparation

```bash
python select_large_dataset.py
```

The dataset preparation script:

- Removes missing assembly identifiers.
- Standardises phenotype labels.
- Removes assemblies with conflicting phenotypes.
- Removes duplicate assembly identifiers.
- Randomly selects 500 resistant and 500 susceptible genomes.
- Uses random seed 42.

Output:
- data/ecoli_ciprofloxacin_1000.csv

### Stage 3: Genome Acquisition and Verification

Retrieve genome assemblies from NCBI using the assembly
identifiers in the selected metadata.

Expected genome directory:

data/ncbi_genomes_1000/ncbi_dataset/data/

The exact genome download command requires documentation.

After downloading the assemblies:

```bash
python check_genomes_1000.py
```

### Stage 4: Genomic Feature Extraction

```bash
python make_features_1000.py
python check_features_1000.py
```

Generate 256 normalised DNA 4-mer frequency features.

Output:
- data/ecoli_4mer_features_1000.csv

### Stage 5: Baseline Machine Learning

```bash
python baseline_1000_ml.py
```

Models:

- Logistic Regression
- Random Forest
- Linear Support Vector Machine

Validation: Five-fold stratified cross-validation.

### Stage 6: Statistical and Feature Analysis

```bash
python statistical_kmer_1000.py
python feature_size_cv_1000.py
```

Investigate statistical associations and evaluate
different feature subset sizes.

### Stage 7: Composition-Based Grouped Validation

```bash
python relatedness_cv_1000.py
python relatedness_robustness_1000.py
```

Methods:

- Feature standardisation
- Principal Component Analysis
- Agglomerative clustering
- Ward linkage
- Grouped cross-validation
- Robustness analysis using different cluster counts

These groups approximate genomic composition similarity
and do not represent confirmed phylogenetic lineages.


### Stage 8: Model Optimisation

```bash
python tune_logistic_1000.py
```

Evaluate nine logistic regression regularisation values:

0.001, 0.01, 0.1, 0.3, 1, 3, 10, 30 and 100.

Five-fold stratified cross-validation is used to compare
ROC-AUC, Average Precision, F1-score, MCC and accuracy.

C = 0.3 achieved the highest mean performance across
all five reported metrics.

Hyperparameter optimisation was performed using the
complete dataset and represents exploratory model selection.



### Stage 9: Retrospective Train-Test Evaluation

```bash
python final_test_1000.py
```

Model configuration:

- Logistic Regression
- Regularisation parameter C = 0.3
- Stratified 80:20 train-test split
- Random seed = 42
- Classification threshold = 0.5

Reported evaluation metrics:

- ROC-AUC
- Average Precision (AP)
- Binary F1-score for the resistant class
- Matthews correlation coefficient
- Accuracy
- Sensitivity
- Specificity

The StandardScaler and final logistic regression model
are fitted using the training partition only.

However, the complete dataset was previously used for
model comparison and hyperparameter optimisation.

Therefore, the test partition is not independent of
earlier model-selection decisions. The results represent
exploratory internal evaluation rather than independent
validation.

Some original scripts and figures use PR-AUC to refer
to Average Precision.


### Stage 10: Feature Interpretation

```bash
python feature_interpretation_1000.py
python ml_statistical_concordance_1000.py
python kmer_stability_1000.py
python final_candidate_kmers_1000.py
```

Investigate model coefficients, statistical concordance,
feature stability and candidate k-mer prioritisation.

### Stage 11: Genomic Context Analysis

```bash
python genomic_context_1000.py
```

Explore the genomic context of selected candidate k-mers.

## 4. Pilot Analysis Scripts

The following scripts belong to the exploratory
or development phase:

- prepare_dataset.py
- count_clean.py
- check_genomes.py
- make_features.py
- check_features.py
- baseline_ml.py
- compare_models.py
- cross_validation.py
- kmer_analysis.py
- significant_kmer_ml.py
- proper_kmer_cv.py
- test.py

## 5. Data Availability

Large genomic datasets, intermediate feature matrices
and generated results are excluded from version control.

Selected result visualisations are available in figures/.


## 6. Reproducibility Status

This document describes the computational workflow
based on the existing implementation.

Python syntax checks and installed dependency
compatibility checks have been completed.

All 20 recorded composition-grouped cross-validation
fold evaluations reported zero group overlap between
training and validation partitions.

However, exact script dependencies, genome retrieval
commands and complete end-to-end execution require
further verification.

## 7. Methodological Limitations

- Composition-based clusters are proxies for genomic
  similarity, not confirmed phylogenetic lineages.

- Group definition uses scaling, PCA and clustering
  on the complete feature dataset.

- Random cross-validation may include genetically
  similar isolates across training and validation folds.

- The retrospective test partition was not independent
  of earlier model-selection decisions.

- Nested cross-validation and independent external
  validation were not performed.

- Concatenating FASTA contigs may introduce artificial
  junction-spanning k-mers.

- Statistical associations do not establish causal
  resistance mechanisms.

## 8. Future Improvements

- Implement nested cross-validation.
- Perform independent external validation.
- Investigate validated genomic distance measures.
- Improve contig-aware k-mer extraction.
- Automate genome acquisition and workflow execution.

This project is an exploratory research prototype
intended for research and educational purposes,
not clinical decision-making.
