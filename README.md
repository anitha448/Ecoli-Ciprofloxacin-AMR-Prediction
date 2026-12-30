
# K-mer-Based Ciprofloxacin Resistance Prediction in *Escherichia coli*

![Python](https://img.shields.io/badge/Python-3.11.9-blue)
![Domain](https://img.shields.io/badge/Domain-Bioinformatics-green)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-yellow)

## Project Overview

A bioinformatics and machine learning research project investigating whether genome-wide DNA 4-mer frequencies can distinguish ciprofloxacin-resistant and susceptible *Escherichia coli* isolates.

The project integrates genomic feature extraction, machine learning, statistical analysis, composition-based grouped validation and biological interpretation.

## Objectives

- Curate a balanced genome-linked antimicrobial resistance phenotype dataset.
- Extract normalised 4-mer frequencies from genome assemblies.
- Compare machine learning classification algorithms.
- Investigate composition-based grouped validation.
- Explore statistical feature selection, feature stability and genomic interpretation.

## Dataset

**Phenotype source:** [EBI AMR Portal — July 2026 release](https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/2026-07/phenotype.parquet)

| Parameter | Description |
|---|---|
| Organism | Escherichia coli |
| Antibiotic | Ciprofloxacin |
| Selected genomes | 1,000 |
| Resistant isolates | 500 |
| Susceptible isolates | 500 |
| Genome format | FASTA |
| Feature representation | Normalised DNA 4-mer frequencies |
| Number of possible features | 256 |
| Random seed | 42 |

The selection script removes missing assembly identifiers, excludes phenotypes other than resistant and susceptible, removes assemblies with conflicting labels, deduplicates assembly identifiers and randomly samples 500 isolates per class.

Genome FASTA inputs are expected in the NCBI Datasets directory structure.

## Methodology

1. Retrieve phenotype data and select 1,000 genome assemblies.
2. Obtain genome FASTA files and validate inputs.
3. Generate 256 possible DNA 4-mers.
4. Normalise counts by the total number of valid 4-mers.
5. Compare logistic regression, random forest and linear SVM using five-fold stratified cross-validation.
6. Investigate grouped validation using standardised 4-mer frequencies, 20 PCA components and Ward agglomerative clustering.
7. Evaluate robustness across 10, 20, 30 and 50 genomic composition clusters.
8. Explore feature significance, stability and genomic context.
9. Evaluate the final logistic regression configuration (C = 0.3; test fraction = 0.20; seed = 42).

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Statsmodels
- Matplotlib
- PyArrow
- NCBI genome assemblies
- EBI AMR Portal

## Recorded Results

### Baseline Cross-Validation

Mean performance across five-fold stratified cross-validation.

| Model | ROC-AUC | PR-AUC | F1 | MCC | Accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8667 | 0.8681 | 0.7866 | 0.5767 | 0.7880 |
| Random Forest | 0.8330 | 0.8393 | 0.7440 | 0.4972 | 0.7480 |
| Linear SVM | 0.8478 | 0.8496 | 0.7696 | 0.5414 | 0.7700 |

Logistic regression achieved the highest mean performance across the reported baseline evaluation metrics.

### Held-Out Evaluation

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8559 |
| PR-AUC (as reported) | 0.8540 |
| F1-score | 0.7624 |
| MCC | 0.5201 |
| Accuracy | 0.7600 |
| Sensitivity | 0.7700 |
| Specificity | 0.7500 |

### Composition-Based Grouped Validation

Mean performance across different cluster configurations.

| Clusters | ROC-AUC | PR-AUC | F1 | MCC | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.8107 | 0.8041 | 0.7337 | 0.4852 | 0.7652 |
| 20 | 0.8324 | 0.8233 | 0.7707 | 0.5550 | 0.7778 |
| 30 | 0.8332 | 0.8325 | 0.7680 | 0.5376 | 0.7687 |
| 50 | 0.8448 | 0.8496 | 0.7559 | 0.5166 | 0.7567 |

These values represent previously recorded outputs and have not been independently reproduced.

## Results and Visualisations

### 1. Receiver Operating Characteristic (ROC) Curve

The final logistic regression model achieved a ROC-AUC of 0.8559 on the held-out test set.

<p align="center">
  <img src="figures/final_test_roc_curve.png" width="650" alt="ROC Curve">
</p>

### 2. Precision-Recall Curve

The model achieved a reported PR-AUC of 0.8540 on the held-out test set.

<p align="center">
  <img src="figures/final_test_pr_curve.png" width="650" alt="Precision-Recall Curve">
</p>

### 3. Top 20 K-mer Coefficients

Logistic regression coefficients illustrate associations between selected 4-mer features and ciprofloxacin resistance predictions.

<p align="center">
  <img src="figures/top20_kmer_coefficients_1000.png" width="750" alt="K-mer Coefficients">
</p>

### 4. Resistance and Susceptibility-Associated K-mers

Visualisation of k-mer features associated with resistant and susceptible phenotypes.

<p align="center">
  <img src="figures/resistance_susceptibility_kmers_1000.png" width="750" alt="Resistance and Susceptibility">
</p>

## Installation

Recorded Python version: 3.11.9.

Clone the repository:

```bash
git clone https://github.com/anitha448/Ecoli-Ciprofloxacin-AMR-Prediction.git
cd Ecoli-Ciprofloxacin-AMR-Prediction
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create the required directories:

```bash
mkdir -p data results models
```

## Running the Core Analysis

Download phenotype data and prepare the dataset:

```bash
python download_data.py
python select_large_dataset.py
```

Retrieve the selected genome assemblies from NCBI and place the corresponding FASTA files under:

`data/ncbi_genomes_1000/ncbi_dataset/data/`

The exact genome retrieval procedure still requires documentation.

Run feature extraction and baseline analysis:

```bash
python make_features_1000.py
python baseline_1000_ml.py
python relatedness_cv_1000.py
python relatedness_robustness_1000.py
```

Additional scripts cover statistical analysis, feature-size evaluation, model tuning, final testing and biological interpretation.

The commands above represent a provisional core workflow rather than a verified end-to-end reproduction guide.

## Documentation

For environment setup, script descriptions and the computational pipeline, refer to the [Workflow Guide](WORKFLOW.md).

## Limitations

- 4-mer composition is a proxy for genomic similarity, not a validated phylogeny or SNP distance.
- Group definition uses scaling, PCA and clustering on the full feature dataset. Predictive preprocessing and model selection require a separate leakage audit.
- The FASTA reader concatenates contigs, potentially counting artificial junction-spanning 4-mers.
- The balanced sample does not necessarily represent clinical resistance prevalence.
- Independence of the final test set from earlier model selection has not yet been verified.
- External clinical validation has not been established.
- Large datasets and generated results are excluded from version control.

This project is a research prototype intended for research and educational purposes, not clinical decision-making.

## Author

**Anitha Gavali**

M.Sc. Bioinformatics

