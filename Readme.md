# Residential Property Classification (`furnishingstatus`)

A comparative supervised machine learning study predicting residential property furnishing states (`furnished`, `semi-furnished`, `unfurnished`) from structural and amenity attributes (`housing_data2.csv`). The project contrasts **distance-based (KNN)**, **probabilistic (Gaussian & Hybrid Naive Bayes)**, and **tree-based (CART & C4.5-style Decision Trees)** classifiers using standardized preprocessing, cross-validation, and class-imbalance-aware evaluation metrics.

---

## Table of Contents
1. [Problem Statement & Dataset](#problem-statement--dataset)
2. [Repository Structure](#repository-structure)
3. [Methodology & Preprocessing Pipeline](#methodology--preprocessing-pipeline)
4. [Models & Hyperparameter Tuning](#models--hyperparameter-tuning)
5. [Experimental Results & Benchmark](#experimental-results--benchmark)
6. [Key Analytical Takeaways](#key-analytical-takeaways)
7. [Installation & Usage](#installation--usage)

---

## Problem Statement & Dataset

* **Objective:** Classify residential properties into one of three furnishing categories (`furnishingstatus`) using physical building specifications and exterior amenities.
* **Target Variable (`y`):** `furnishingstatus` — 3-class imbalanced target (`semi-furnished`, `unfurnished`, `furnished`), encoded via `LabelEncoder` (`0: furnished`, `1: semi-furnished`, `2: unfurnished`).
* **Predictor Features (`X`):**
  * **Continuous / Discrete Numeric:** `price`, `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
  * **Binary Categorical (`yes`/`no`):** `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`
* **Dataset Split:** 545 total observations split via stratified 80/20 sampling (`436` training samples, `109` test samples, `random_state=42`) preserved identically across all notebooks for strict apples-to-apples benchmarking.

---

## Repository Structure

```text
residential-property-classification-ml/
├── data/
│   ├── housing_data2.csv                 # Raw residential housing dataset
│   └── housing_data2_cleaned.csv         # Cleaned dataset exported after EDA & preprocessing
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb    # Exploratory data analysis, distributions, correlations & cleaning
│   ├── 02_knn_and_naive_bayes.ipynb      # KNN tuning, Gaussian NB, Hybrid NB & confusion matrices
│   └── 03_decision_trees_c45_cart.ipynb  # Unpruned baselines, GridSearchCV pruning, CART & C4.5 rules
├── src/
│   └── decision_tree_model.py            # Modular Python implementation for decision tree workflows
├── Readme.md                             # Project documentation
└── requirements.txt                      # Python package dependencies
```

---

## Methodology & Preprocessing Pipeline

1. **Data Cleaning (`01_eda_and_preprocessing.ipynb`):**
   * Inspected missing values, duplicate entries, and feature distributions (noting right-skewness in `price` and `area` and multi-collinearity among `price`, `area`, `bathrooms`, and `airconditioning`).
   * Exported standardized dataset to `data/housing_data2_cleaned.csv`.
2. **Feature & Target Encoding:**
   * Separated predictors `X = df.drop(columns=["furnishingstatus"])` from target `y = df["furnishingstatus"]` to prevent target leakage.
   * Applied `LabelEncoder` to `y` and `pd.get_dummies(X, drop_first=True)` to convert binary `yes`/`no` columns into `0`/`1` indicators.
3. **Leakage-Free Train/Test Split & Scaling:**
   * Executed `train_test_split(..., test_size=0.2, random_state=42, stratify=y_encoded)` prior to scaling.
   * Applied `StandardScaler` fit strictly on `X_train` and transformed `X_test` for distance- and distribution-sensitive models (KNN and Naive Bayes). Tree-based models (CART and C4.5) trained directly on unscaled features.

---

## Models & Hyperparameter Tuning

### 1. K-Nearest Neighbors (`KNN`)
* **Distance Metric:** Euclidean distance on standardized features.
* **Tuning:** 5-fold cross-validation across odd neighbor counts $k \in \{1, 3, 5, \dots, 23\}$ optimizing **Weighted F1-score**.
* **Optimal Configuration:** $k = 11$ (CV Weighted F1 = `0.4715`), smoothing out local noise observed at $k \in \{1, 3, 5\}$.

### 2. Naive Bayes (`GaussianNB` & Hybrid `GaussianNB + BernoulliNB`)
* **Gaussian Naive Bayes:** Models continuous likelihoods $P(x_i \mid C_k)$ via class-conditional means and variances alongside empirical class priors $P(C_k)$.
* **Hybrid Naive Bayes:** Decouples continuous numeric features (`price`, `area`, `bedrooms`, `bathrooms`, `stories`, `parking` via `GaussianNB`) from binary flags (`BernoulliNB`), combining joint log-posteriors (`log_prior = np.log(gnb_num.class_prior_)`).

### 3. Decision Trees (`CART` & `C4.5-Style`)
* **CART (`criterion="gini"`):** Binary recursive partitioning minimizing Gini impurity ($1 - \sum p_i^2$).
* **C4.5-Style (`criterion="entropy"`):** Information Gain splitting ($-\sum p_i \log_2 p_i$) approximating C4.5 decision rules.
* **Pruning & Regularization (`GridSearchCV`):** Evaluated unpruned overfitting baselines against 5-fold cross-validated pre-pruning and cost-complexity post-pruning grids (`max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha`), followed by rule extraction (`export_text`) and feature importance comparison.

---

## Experimental Results & Benchmark

All models were evaluated on the identical 109-sample stratified test set (`furnished`: 28, `semi-furnished`: 46, `unfurnished`: 35):

| Model | Test Accuracy | Weighted F1 | Macro F1 | Per-Class Recall (`F` / `SF` / `UF`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **KNN ($k=11$, Euclidean)** | **51.38%** | **0.4806** | **0.45** | `0.18` / `0.78` / `0.43` | Best overall accuracy; strong majority-class bias toward `semi-furnished`. |
| **Gaussian Naive Bayes** | 39.45% | 0.3921 | 0.39 | `0.43` / `0.30` / `0.49` | Higher minority recall, but penalized by correlated features and binary inputs. |
| **Hybrid Naive Bayes** | *Update* | *Update* | *Update* | *Update* | Separates Gaussian numeric likelihoods from Bernoulli binary likelihoods. |
| **CART Decision Tree (Gini)** | *Update* | *Update* | *Update* | *Update* | Pruned via `GridSearchCV`; splits primarily on `price` and `area`. |
| **C4.5 Decision Tree (Entropy)** | *Update* | *Update* | *Update* | *Update* | Pruned via `GridSearchCV`; provides interpretable `if-else` decision paths. |

*(Replace `*Update*` placeholders with your exact test metrics from Notebook 2 Cell 18 and Notebook 3.)*

---

## Key Analytical Takeaways

* **Inherent Feature-to-Target Ceiling (~50%–55%):** All predictor variables describe structural building specs and exterior amenities rather than interior contents. While `price` and `area` correlate weakly with furnishing tier, substantial overlap across the middle `semi-furnished` class creates a natural Bayes error ceiling around ~50%–55%.
* **Model Behavior & Trade-offs:**
  * **KNN ($k=11$):** Excels in dense local regions of the feature space, capturing 78% of `semi-furnished` homes, but misclassifies 50% (14/28) of `furnished` homes into `semi-furnished`.
  * **Gaussian Naive Bayes:** Violated conditional independence (e.g., `price` correlated with `area` and `airconditioning`) causes redundant evidence multiplication, pushing predictions toward the extreme classes (`furnished` and `unfurnished`) while under-predicting `semi-furnished`.
  * **Decision Trees (CART vs. C4.5):** Require zero feature scaling, handle mixed numeric and binary features natively, and yield human-readable decision rules and feature importance rankings, though strict pruning (`max_depth`, `ccp_alpha`) is essential to prevent memorizing small training splits.

---

## Installation & Usage

```bash
# 1. Clone the repository
git clone [https://github.com/aya-nt/residential-property-classification-ml.git](https://github.com/aya-nt/residential-property-classification-ml.git)
cd residential-property-classification-ml

# 2. Create a virtual environment (optional) and install dependencies
pip install -r requirements.txt

# 3. Run the Jupyter notebooks in order
jupyter notebook notebooks/
```