
# K-mer-Based Ciprofloxacin Resistance Prediction in *Escherichia coli*

![Python](https://img.shields.io/badge/Python-3.11.9-blue)
![Domain](https://img.shields.io/badge/Domain-Bioinformatics-green)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-yellow)

## Project Overview

An exploratory bioinformatics and machine learning research project investigating whether genome-wide DNA 4-mer frequencies can distinguish ciprofloxacin-resistant and susceptible *Escherichia coli* isolates.

The project integrates genomic feature extraction, machine learning, statistical analysis, composition-based grouped cross-validation, hyperparameter optimisation and biological interpretation.

## Objectives

- Curate a balanced genome-linked antimicrobial resistance phenotype dataset.
- Extract normalised 4-mer frequencies from genome assemblies.
- Compare machine learning classification algorithms.
- Investigate the effect of composition-based grouping on cross-validation performance.
- Optimise logistic regression hyperparameters.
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
6. Investigate feature-size selection using training-fold statistical feature ranking.
7. Perform composition-based grouped cross-validation using standardised 4-mer frequencies, 20 PCA components and Ward agglomerative clustering.
8. Evaluate robustness across 10, 20, 30 and 50 composition-based clusters.
9. Optimise logistic regression regularisation using nine C values.
10. Evaluate the selected logistic regression configuration using a retrospective stratified 80:20 train-test split.
11. Explore feature significance, stability and genomic context.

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

| Model | ROC-AUC | AP | F1 | MCC | Accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8667 | 0.8681 | 0.7866 | 0.5767 | 0.7880 |
| Random Forest | 0.8330 | 0.8393 | 0.7440 | 0.4972 | 0.7480 |
| Linear SVM | 0.8478 | 0.8496 | 0.7696 | 0.5414 | 0.7700 |

Logistic regression achieved the highest mean performance across the reported baseline evaluation metrics.

### Hyperparameter Optimisation

Nine regularisation configurations were evaluated using five-fold stratified cross-validation.

| C | ROC-AUC | AP | F1 | MCC | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 0.7864 | 0.7827 | 0.7054 | 0.4027 | 0.7010 |
| 0.01 | 0.8440 | 0.8456 | 0.7456 | 0.4965 | 0.7480 |
| 0.1 | 0.8678 | 0.8710 | 0.7817 | 0.5706 | 0.7850 |
| **0.3** | **0.8703** | **0.8722** | **0.7940** | **0.5925** | **0.7960** |
| 1 | 0.8667 | 0.8681 | 0.7866 | 0.5767 | 0.7880 |
| 3 | 0.8587 | 0.8599 | 0.7857 | 0.5730 | 0.7860 |
| 10 | 0.8466 | 0.8490 | 0.7642 | 0.5297 | 0.7640 |
| 30 | 0.8359 | 0.8399 | 0.7599 | 0.5218 | 0.7600 |
| 100 | 0.8270 | 0.8331 | 0.7554 | 0.5103 | 0.7540 |

C = 0.3 achieved the highest mean performance across all five reported metrics within the tested search space. Statistical significance of the improvement was not established.

### Retrospective Train-Test Evaluation

The selected logistic regression model was fitted using an 80% training partition and evaluated on the remaining 20%.

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8559 |
| Average Precision | 0.8540 |
| F1-score | 0.7624 |
| MCC | 0.5201 |
| Accuracy | 0.7600 |
| Sensitivity | 0.7700 |
| Specificity | 0.7500 |

**Evaluation caveat:** The complete dataset was previously used for model comparison and hyperparameter optimisation. Although the final model was fitted only on the training partition, the test partition was not independent of earlier model-selection decisions. These results should therefore be interpreted as exploratory internal performance estimates, not independent validation.

### Composition-Based Grouped Cross-Validation

Mean performance across different cluster configurations.

| Clusters | ROC-AUC | AP | F1 | MCC | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.8107 | 0.8041 | 0.7337 | 0.4852 | 0.7652 |
| 20 | 0.8324 | 0.8233 | 0.7707 | 0.5550 | 0.7778 |
| 30 | 0.8332 | 0.8325 | 0.7680 | 0.5376 | 0.7687 |
| 50 | 0.8448 | 0.8496 | 0.7559 | 0.5166 | 0.7567 |

All 20 recorded fold evaluations reported zero cluster overlap between training and validation partitions.

Grouped validation produced lower mean ROC-AUC than conventional random cross-validation for all four tested cluster configurations. This suggests sensitivity to composition-based partitioning, but does not establish phylogenetic leakage or evolutionary independence.

### Metric Definitions

- **ROC-AUC:** Area under the receiver operating characteristic curve.
- **AP:** Average Precision, calculated using scikit-learn's `average_precision_score`. Some original scripts and figures label this metric as PR-AUC.
- **F1:** Binary F1-score for the resistant class.
- **MCC:** Matthews correlation coefficient.
- **Accuracy:** Proportion of correctly classified isolates.

The numerical results are retained from the original computational analysis and have not been independently reproduced.

## Results and Visualisations

### 1. Receiver Operating Characteristic (ROC) Curve

The selected logistic regression model achieved a ROC-AUC of 0.8559 on the retrospective test partition.

<p align="center">
  <img src="figures/final_test_roc_curve.png" width="650" alt="ROC Curve">
</p>

### 2. Precision-Recall Curve

The model achieved an Average Precision of 0.8540 on the retrospective test partition.

<p align="center">
  <img src="figures/final_test_pr_curve.png" width="650" alt="Precision-Recall Curve">
</p>

The original figure uses the term PR-AUC for Average Precision.

### 3. Top 20 K-mer Coefficients

Logistic regression coefficients illustrate model-based associations between selected 4-mer features and ciprofloxacin resistance predictions.

<p align="center">
  <img src="figures/top20_kmer_coefficients_1000.png" width="750" alt="K-mer Coefficients">
</p>

### 4. Resistance and Susceptibility-Associated K-mers

Visualisation of k-mer features associated with resistant and susceptible phenotypes. These associations do not establish causal resistance mechanisms.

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

Run feature extraction and exploratory model evaluation:

```bash
python make_features_1000.py
python baseline_1000_ml.py
python relatedness_cv_1000.py
python relatedness_robustness_1000.py
python tune_logistic_1000.py
python final_test_1000.py
```

Additional scripts cover statistical analysis, feature-size evaluation, feature stability and biological interpretation.

The commands above represent a provisional core workflow rather than a verified end-to-end reproduction guide.

## Documentation

For environment setup, script descriptions and the computational pipeline, refer to the [Workflow Guide](WORKFLOW.md).

## Limitations

- DNA 4-mer composition is a proxy for genomic similarity, not a validated phylogeny or SNP-based genetic distance.
- Composition-based groups are defined using scaling, PCA and clustering on the complete feature dataset.
- Random cross-validation may place genetically similar isolates in training and validation partitions.
- Model comparison and hyperparameter optimisation were performed before the final train-test split, introducing a risk of model-selection bias.
- Nested cross-validation and independent external validation were not performed.
- The FASTA reader concatenates contigs, potentially counting artificial junction-spanning 4-mers.
- The balanced sample does not necessarily represent clinical resistance prevalence.
- Statistical associations and model coefficients do not establish causal resistance mechanisms.
- Large datasets and generated results are excluded from version control.
- Complete end-to-end reproducibility has not yet been independently verified.

## Future Improvements

- Implement nested random and composition-grouped cross-validation.
- Evaluate the model using an independent external dataset.
- Compare composition-based grouping with validated phylogenetic or genomic distance measures.
- Count k-mers separately within individual contigs.
- Improve automated genome retrieval and workflow reproducibility.

## Intended Use

This project is an exploratory research prototype intended for educational and research purposes, not clinical decision-making.

## Author

**Anitha Gavali**

M.Sc. Bioinformatics

