![Iris Flower Classification Banner](./banner.png)

<div align="center">

<!-- Badges -->
[![CodeAlpha](https://img.shields.io/badge/CodeAlpha-Data%20Science%20Internship-1b9e77?style=for-the-badge&logo=target&logoColor=white)](https://www.codealpha.tech/)
[![Task](https://img.shields.io/badge/Task%201-Iris%20Classification-3498db?style=for-the-badge&logo=checkmarx&logoColor=white)](#-codealpha-task-1-requirements-mapping)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](./Iris_Flower_Classification.ipynb)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualizations-11557c?style=flat-square)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-4c72b0?style=flat-square)](https://seaborn.pydata.org/)
[![Best Accuracy](https://img.shields.io/badge/Top%20Test%20Accuracy-96.67%25-2ecc71?style=flat-square)](#-results--model-comparison)
[![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)](#-project-structure)

</div>

---

## Table of Contents

1. [Project Overview](#-project-overview)
2. [CodeAlpha Task-1 Requirements Mapping](#-codealpha-task-1-requirements-mapping)
3. [Dataset Description (`Iris.csv`)](#-dataset-description-iriscsv)
4. [Complete Data Science & Machine Learning Concepts (From Absolute Scratch)](#-complete-data-science--machine-learning-concepts-from-absolute-scratch)
   - [4.1 What is Machine Learning & Classification?](#41-what-is-machine-learning--classification)
   - [4.2 Core Python Libraries Used](#42-core-python-libraries-used)
   - [4.3 Data Understanding, Cleaning & Leakage Prevention](#43-data-understanding-cleaning--leakage-prevention)
   - [4.4 Descriptive Statistics & Outlier Detection (IQR)](#44-descriptive-statistics--outlier-detection-iqr)
   - [4.5 Exploratory Data Analysis (EDA) & Visualization Guide](#45-exploratory-data-analysis-eda--visualization-guide)
   - [4.6 Data Preprocessing: Encoding, Splitting & Scaling](#46-data-preprocessing-encoding-splitting--scaling)
   - [4.7 Classification Algorithms Explained Simply](#47-classification-algorithms-explained-simply)
   - [4.8 Model Evaluation Metrics Explained From Scratch](#48-model-evaluation-metrics-explained-from-scratch)
5. [Step-by-Step Code Walkthrough (Notebook Guide)](#-step-by-step-code-walkthrough-notebook-guide)
6. [Results & Model Comparison](#-results--model-comparison)
7. [Key Insights & Takeaways](#-key-insights--takeaways)
8. [Project Structure & How to Run](#-project-structure--how-to-run)

---

## 📌 Project Overview

This repository folder contains the complete end-to-end solution for **Task 1: Iris Flower Classification** under the **CodeAlpha Data Science Internship (Module M1)**.

Imagine walking into a botanical garden and finding an Iris flower. Can a computer automatically identify whether it is **`Iris-setosa`**, **`Iris-versicolor`**, or **`Iris-virginica`** just by measuring four numbers—its **sepal length, sepal width, petal length, and petal width**?

That is exactly what this project builds from absolute scratch:
1. Loading the raw **`Iris.csv`** dataset.
2. Auditing data quality (types, missing values, duplicates, outliers, and dropping non-predictive `Id`).
3. Performing deep **Exploratory Data Analysis (EDA)** with **21 embedded visualizations** (bar & donut charts, KDE histograms, boxplots, violin + strip plots, scatter plots, pairplot, correlation heatmap, parallel coordinates, decision tree flowchart, ROC curves, and 2D decision boundaries).
4. Preparing data cleanly (Label Encoding, Stratified 80/20 Train-Test Split, and `StandardScaler`).
5. Training, tuning, and comparing **6 Machine Learning classifiers** (Logistic Regression, KNN, SVM, Gaussian Naive Bayes, Decision Tree, and Random Forest).
6. Predicting species for brand-new unseen flowers with class probability confidence scores.

### The End-to-End Data Science Workflow (Big Picture)

Every real-world Data Science project follows a structured pipeline. Think of this pipeline like cooking a meal from raw ingredients:

```text
1. Raw Data (Iris.csv)
       │
       ▼
2. Data Cleaning & Auditing  ──► Check missing cells, duplicates, drop leakage columns ('Id')
       │
       ▼
3. Exploratory Data Analysis ──► Plot charts & summary stats to discover patterns
       │
       ▼
4. Data Preprocessing        ──► Label Encoding + Stratified Train/Test Split + Feature Scaling
       │
       ▼
5. Model Training & Tuning   ──► Fit 6 classifiers & tune hyperparameters (e.g., K in KNN)
       │
       ▼
6. Model Evaluation          ──► Confusion Matrix, Accuracy, F1, 5-Fold CV, ROC-AUC
       │
       ▼
7. Inference on New Data     ──► Predict species + probabilities for brand-new flowers
```

Skipping steps (for example, jumping straight to training a model without cleaning `Id` or exploring feature distributions) is one of the most common beginner mistakes in machine learning. Both [`Iris_Flower_Classification.ipynb`](./Iris_Flower_Classification.ipynb) and this `README.md` walk through **every single stage** cleanly from scratch.

---

## ✅ CodeAlpha Task-1 Requirements Mapping

| Requirement from CodeAlpha M1 PDF | How It Is Accomplished in `Task-1` |
| :--- | :--- |
| **Use measurements of Iris flowers (`setosa`, `versicolor`, `virginica`) as input data** | Loaded directly from [`Iris.csv`](./Iris.csv) containing 150 flowers across all 3 species. |
| **Train a machine learning model to classify the species based on these measurements** | Trained **6 classifiers**: Logistic Regression, KNN (`K=5`), SVM (`RBF`), Gaussian Naive Bayes, Decision Tree, and Random Forest. |
| **Use libraries like Scikit-learn for easy dataset access and model building** | Built cleanly using `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`. |
| **Evaluate the model's accuracy and performance using test data** | Evaluated on a stratified 20% unseen test set (`30` samples) + 5-fold Cross-Validation using Accuracy, Precision, Recall, F1-Score, Confusion Matrices, and Multi-Class ROC-AUC curves. |
| **Understand basic classification concepts in machine learning** | Covered thoroughly inside both [`Iris_Flower_Classification.ipynb`](./Iris_Flower_Classification.ipynb) and the theory-from-scratch guide below. |

---

## 🌸 Dataset Description (`Iris.csv`)

The dataset ([`Iris.csv`](./Iris.csv)) has **150 rows** and **6 columns**. Each row represents one individual Iris flower measured in centimeters:

- **Sepal:** The outer green leaf-like parts that protect the flower bud before it blooms.
- **Petal:** The inner colorful parts of the flower that attract pollinators.

### How a Data Scientist Reads a Tabular Dataset
In tabular machine learning data:
- Each **row** is one **sample / observation / instance** (one physical Iris flower).
- The measurement columns (`SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`) are **independent variables / features (`X`)**—the clues we give the model.
- The `Species` column is the **dependent variable / target (`y`)**—the answer we want the model to predict.

| Column | Meaning | Data Type | Range in Dataset |
| :--- | :--- | :--- | :--- |
| `Id` | Unique flower row ID (`1` to `150`) — *dropped before modeling* | `int64` | `1 – 150` |
| `SepalLengthCm` | Length of the sepal in centimeters | `float64` | `4.3 – 7.9 cm` |
| `SepalWidthCm` | Width of the sepal in centimeters | `float64` | `2.0 – 4.4 cm` |
| `PetalLengthCm` | Length of the petal in centimeters | `float64` | `1.0 – 6.9 cm` |
| `PetalWidthCm` | Width of the petal in centimeters | `float64` | `0.1 – 2.5 cm` |
| `Species` | Flower species label (**Target Variable**) | `str` | 3 classes (`50` each) |

### Species-Wise Average Measurements (cm)

| Species | Count | Sepal Length | Sepal Width | Petal Length | Petal Width |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Iris-setosa`** | 50 (33.33%) | `5.006` | `3.418` | **`1.464`** | **`0.244`** |
| **`Iris-versicolor`** | 50 (33.33%) | `5.936` | `2.770` | **`4.260`** | **`1.326`** |
| **`Iris-virginica`** | 50 (33.33%) | `6.588` | `2.974` | **`5.552`** | **`2.026`** |

> **First Clues from the Table Above:**  
> Even before plotting a single chart, look at the petal averages: `Iris-setosa` has tiny petals (`1.464 cm × 0.244 cm`), `Iris-versicolor` has medium petals (`4.260 cm × 1.326 cm`), and `Iris-virginica` has large petals (`5.552 cm × 2.026 cm`). Meanwhile, `SepalWidthCm` (`3.418`, `2.770`, `2.974`) is much closer across species. This immediately hints that **petal measurements** will be our strongest clues!

---

## 🧠 Complete Data Science & Machine Learning Concepts (From Absolute Scratch)

If you are reading this as a complete beginner, every concept used in [`Iris_Flower_Classification.ipynb`](./Iris_Flower_Classification.ipynb) is explained here in plain English.

---

### 4.1 What is Machine Learning & Classification?

Traditional programming gives a computer explicit rules (`if petal_length < 2.0: return "setosa"`). **Machine Learning (ML)** flips that around: we feed the computer **examples + answers**, and the algorithm discovers the mathematical rules on its own.

#### Where Classification Fits in Machine Learning
Machine Learning is broadly divided into three main branches:
1. **Supervised Learning (Used Here):** Every training row has a known correct answer ("label"). Like studying with an answer key.
2. **Unsupervised Learning:** There are *no* labels—the algorithm groups similar records by itself (e.g., K-Means Clustering).
3. **Reinforcement Learning:** An agent learns by trial and error through rewards and penalties (e.g., game-playing AI).

Inside **Supervised Learning**, there are two primary tasks:
- **Supervised Learning:** Training a model on labeled data where we already know the correct answer (`Species`).
- **Classification vs. Regression:**
  - **Regression** predicts a *continuous number* (e.g., predicting house price = `$250,000`, car price, or temperature).
  - **Classification** predicts a *discrete category / label* (e.g., `Iris-setosa`, `Iris-versicolor`, or `Iris-virginica`).
    - *Binary Classification:* 2 possible outcomes (e.g., Spam vs. Not Spam).
    - *Multi-Class Classification (Our Task):* 3 or more mutually exclusive categories (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`). Since there are **3 species**, this task is **Multi-Class Classification**.
- **Features (`X`) vs. Target (`y`):**
  - **Features (`X`)** are the input clues (`SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`), forming a 2D table of shape `(150, 4)`.
  - **Target (`y`)** is the answer we want to predict (`Species`), forming a 1D vector of shape `(150,)`.

---

### 4.2 Core Python Libraries Used

| Library | Role in Data Science | Analogy | Key Functions Used in Notebook |
| :--- | :--- | :--- | :--- |
| **`pandas`** | Loads CSV files into **DataFrames** (tables with rows & columns) and runs filtering, grouping, and statistics. | Excel on steroids inside Python | `read_csv()`, `head()`, `info()`, `describe()`, `groupby()`, `drop()` |
| **`numpy`** | Fast arrays, mathematical operations, argmax, binning, and meshgrids. | High-speed calculator engine | `bincount()`, `argmax()`, `linspace()`, `meshgrid()` |
| **`matplotlib`** | Low-level plotting library that builds axes, figures, titles, and saves charts. | Canvas and paintbrush | `subplots()`, `pie()`, `axvline()`, `contourf()`, `show()` |
| **`seaborn`** | High-level statistical plotting built on top of Matplotlib (heatmaps, violin plots, pairplots). | Pre-designed smart chart studio | `countplot()`, `histplot()`, `boxplot()`, `violinplot()`, `pairplot()`, `heatmap()` |
| **`scikit-learn`** | Industry-standard ML toolkit for encoding, scaling, splitting, training models, and scoring metrics. | Complete ML factory | `LabelEncoder`, `StandardScaler`, `train_test_split`, `cross_val_score`, 6 models, metrics |

---

### 4.3 Data Understanding, Cleaning & Leakage Prevention

Real-world datasets can contain missing cells, wrong types, duplicate entries, or ID columns. Even on clean datasets, we always run a standard audit:

1. **Inspection (`head()`, `tail()`, `shape`, `info()`):** Confirms rows (`150`), columns (`6`), and data types (`float64`, `int64`, `str`). Checking both `head()` and `tail()` ensures the dataset isn't sorted or corrupted at the bottom.
2. **Missing Values (`df.isnull().sum()`):** Missing `NaN` values crash most ML algorithms because math operations like mean or Euclidean distance cannot compute on empty cells. If nulls existed, we would either drop rows or impute them with mean/median/mode. Here, all columns have **`0` missing values**.
3. **Dropping `Id` (Preventing Data Leakage):**  
   In `Iris.csv`, rows `1–50` are `Iris-setosa`, `51–100` are `Iris-versicolor`, and `101–150` are `Iris-virginica`. If we kept `Id` as a feature, a model could cheat by learning *"if `Id <= 50` -> Setosa"* instead of learning flower measurements! This cheating is called **Data Leakage**—the model scores 100% in lab tests and fails completely on real unseen flowers (which don't come tagged with an `Id` from 1 to 150!).
4. **Duplicate Check (`df.duplicated().sum()`):** Before dropping `Id`, duplicates = `0` (because `Id` is unique). After dropping `Id`, 3 exact measurement pairs appear (`(4.9, 3.1, 1.5, 0.1)` and `(5.8, 2.7, 5.1, 1.9)`). Since flowers rounded to 0.1 cm can naturally share identical dimensions, we keep all 150 rows to preserve the 50-50-50 balance.

---

### 4.4 Descriptive Statistics & Outlier Detection (IQR)

Before plotting, descriptive statistics summarize each column with single numbers:
- **Mean ($\mu$):** Sum of all values divided by count. Sensitive to extreme outliers.
- **Median ($Q_2$ / 50th percentile):** The middle value when sorted. Robust to outliers. When Mean $\approx$ Median, data is fairly symmetric.
- **Standard Deviation ($\sigma$):** How spread out values are around the mean. Small $\sigma$ = values tightly clustered; large $\sigma$ = widely spread.
- **Quartiles & IQR (Interquartile Range):**
  - $Q_1$ (25th percentile) and $Q_3$ (75th percentile) bound the middle 50% of the data.
  - $\text{IQR} = Q_3 - Q_1$
  - **1.5 × IQR Outlier Rule:** Any point below $Q_1 - 1.5 \times \text{IQR}$ or above $Q_3 + 1.5 \times \text{IQR}$ is flagged as a statistical outlier.
  - **Worked Example on `SepalWidthCm` from `Iris.csv`:**
    - From `df.describe()`: $Q_1 = 2.80\text{ cm}$ and $Q_3 = 3.30\text{ cm}$
    - $\text{IQR} = 3.30 - 2.80 = 0.50\text{ cm}$
    - $\text{Lower Bound} = 2.80 - (1.5 \times 0.50) = 2.05\text{ cm}$
    - $\text{Upper Bound} = 3.30 + (1.5 \times 0.50) = 4.05\text{ cm}$
  - In `Iris.csv`, only `SepalWidthCm` has **4 mild outliers** outside `[2.05, 4.05]` cm—natural flower variations, not measurement errors, so we keep all 150 flowers.

---

### 4.5 Exploratory Data Analysis (EDA) & Visualization Guide

**EDA** means "interrogating the data visually and statistically before modeling." Numbers alone can trick you—two datasets can have the exact same mean and standard deviation yet look completely different when plotted. Each chart in [`Iris_Flower_Classification.ipynb`](./Iris_Flower_Classification.ipynb) answers a specific question:

| Chart Type | Analysis Type | Question It Answers |
| :--- | :--- | :--- |
| **Bar Chart + Donut Chart** | Univariate (Target) | Are the 3 classes balanced? *(Yes: 50 / 50 / 50 = 33.33% each)* |
| **Histogram + KDE Curve** | Univariate (Numeric) | Is each feature bell-shaped or multi-peaked? *(Petal features are bimodal!)* |
| **Boxplot** | Bivariate (Cat + Num) | What is each species' median, IQR spread, and outlier presence? |
| **Violin + Strip Plot** | Bivariate (Cat + Num) | Where are actual data points densely concentrated inside each species? |
| **Scatter Plot** | Bivariate (Num + Num) | How well do Sepal pairs vs. Petal pairs separate the 3 species? |
| **Pairplot** | Multivariate | How does *every* possible pair of features behave together? |
| **Correlation Heatmap** | Multivariate | Which features move together? *(Petal Length & Petal Width = `0.96`)* |
| **Grouped Bar + Parallel Coordinates** | Multivariate | How does each individual flower's 4-feature signature compare across species? |

#### Textbook Breakdown of Every Visualization Used in the Notebook
1. **Univariate vs. Bivariate vs. Multivariate Analysis:**
   - **Univariate (1 variable):** Looks at one column alone (e.g., `PetalLengthCm` distribution or `Species` count).
   - **Bivariate (2 variables):** Looks at relationships between two columns (e.g., `PetalLengthCm` vs `PetalWidthCm`, or `PetalLengthCm` grouped by `Species`).
   - **Multivariate (3+ variables):** Looks at all 4 measurements simultaneously colored by `Species` (Pairplot, Correlation Heatmap, Parallel Coordinates).
2. **Histogram + KDE Curve:** Histogram bars bin counts; KDE draws a smooth curve. Notice in the notebook that `PetalLengthCm` and `PetalWidthCm` have **two humps (bimodal)**—the left hump is `Iris-setosa` and the right hump is `Iris-versicolor` + `Iris-virginica`.
3. **Boxplot vs. Violin + Strip Plot:** A boxplot marks `Q1`, `Median`, `Q3`, whiskers, and outlier dots; a violin plot shows the full density width, and adding a strip plot overlays every individual flower dot so you never miss sample clusters.
4. **Pearson Correlation ($r$) Heatmap:** Ranges from **`-1`** (perfect inverse relationship) through **`0`** (no linear relationship) to **`+1`** (perfect positive linear relationship). Because `PetalLengthCm` and `PetalWidthCm` have $r = 0.963$, longer petals almost always mean wider petals.
5. **Parallel Coordinates Plot:** Places all 4 features as vertical axes side by side and connects each flower's 4 values with a line—letting humans inspect **4D space on a 2D screen**.
6. **Diagnostic ML Visuals (Steps 5 & 6):** Confusion Matrices (exact error locations), KNN Tuning Curve (`K=1..20` bias-variance tradeoff), Decision Tree Flowchart (`plot_tree` rules in cm), Random Forest Feature Importance, Multi-Class ROC-AUC Curves, and 2D Decision Boundaries.

---

### 4.6 Data Preprocessing: Encoding, Splitting & Scaling

Raw CSV tables are not yet ready for mathematical optimization. Step 4 prepares the data cleanly in three stages:

#### 1. Label Encoding (`LabelEncoder`)
Machine learning math works on numbers, not words. `LabelEncoder` converts species strings alphabetically into integers:
- `Iris-setosa` → `0`
- `Iris-versicolor` → `1`
- `Iris-virginica` → `2`

> **Why not assign random numbers or keep text?** `scikit-learn` classifiers expect numeric class IDs `0, 1, ..., C-1` for matrix indexing and probability arrays, and `le.inverse_transform([0])` lets us convert `0` right back to `'Iris-setosa'` when presenting predictions to users.

#### 2. Stratified Train-Test Split (`train_test_split`)
If we grade a student on the exact same questions they memorized while studying, we cannot measure real understanding. Similarly, we split the 150 flowers into:
- **Training Set (80% = 120 flowers):** Used to teach the models.
- **Testing Set (20% = 30 flowers):** Locked away until evaluation to simulate unseen real-world flowers.
- **`stratify=y`:** Guarantees both train (`40/40/40`) and test (`10/10/10`) contain equal proportions of all 3 species. Without `stratify=y`, a random 20% draw could accidentally put 14 Setosa and only 6 Virginica in the test set!
- **`random_state=42`:** Locks the random shuffle seed so results are reproducible.

#### 3. Feature Scaling (`StandardScaler`)
Imagine comparing `PetalLengthCm` (up to `6.9`) with `PetalWidthCm` (up to `2.5`). Features with larger numerical ranges can dominate Euclidean distance calculations in KNN or gradient optimization in Logistic Regression/SVM.

`StandardScaler` standardizes every feature to **mean = 0** and **standard deviation = 1**:
$$z = \frac{x - \mu}{\sigma}$$

- **Worked Example:** In `X_train`, if a feature value equals the training mean ($x = \mu$), its scaled value becomes $z = 0.0$. If it is 1 standard deviation above the mean, $z = +1.0$.
- **Which Models Need Scaling?** Distance-based (**KNN**), margin-based (**SVM**), and linear/gradient (**Logistic Regression**) models **need scaling**. Tree-based models (**Decision Tree**, **Random Forest**) split one feature at a time using thresholds (`PetalLengthCm <= 2.45`), so scaling does **not** change their splits.

> **Golden Rule (No Data Leakage):** Call `scaler.fit_transform(X_train)` on training data, then `scaler.transform(X_test)` on test data. Never call `fit` on `X_test`, or test mean/std leaks into training!

---

### 4.7 Classification Algorithms Explained Simply

| # | Algorithm | Simple Intuition | Needs Scaling? | Strengths | Watch-Outs |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | **Logistic Regression** | Fits weighted linear equations and turns scores into probabilities via the Softmax function. | **Yes** | Fast, interpretable probabilities, strong baseline. | Assumes linear decision boundaries. |
| 2 | **K-Nearest Neighbors (KNN)** | Looks at the **`K` closest training flowers** in space and predicts by majority vote. | **Yes** | Simple, zero training assumptions, captures curved boundaries. | Sensitive to `K` choice and feature scale; slower on huge datasets. |
| 3 | **Support Vector Machine (SVM)** | Finds the boundary (**hyperplane**) with the **widest safety margin** between classes. The **RBF kernel** allows smooth curves. | **Yes** | Very accurate on small/medium clean datasets; resists overfitting. | Harder to interpret; requires tuning `C` and scaling. |
| 4 | **Gaussian Naive Bayes** | Uses **Bayes' Theorem** assuming each feature follows a bell curve (Gaussian) independently per species. | Optional | Extremely fast, works well even on tiny datasets. | Assumes features are independent (which petal length & width violate slightly). |
| 5 | **Decision Tree** | Learns a flowchart of **if-else threshold rules** (e.g. `PetalWidthCm <= 0.8`) by minimizing **Gini Impurity**. | **No** | Human-readable flowchart; handles non-linear splits naturally. | Single deep trees can easily overfit small datasets. |
| 6 | **Random Forest** | Builds **100 Decision Trees** on random samples/features (**Bagging**) and takes a majority vote. | **No** | Reduces overfitting, gives reliable **Feature Importance** scores. | Less interpretable than a single tree; overkill can slightly vary on tiny `N=30` test splits. |

#### Deep-Dive Textbook Intuition for Each Algorithm

1. **Logistic Regression (Linear + Probabilistic):**  
   Despite its name, Logistic Regression is a **classification** algorithm. For each species $k$, it computes a weighted sum $z_k = w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + b_k$ and converts those three scores into probabilities summing to `100%` using the **Softmax** function. Geometrically, it draws **flat straight boundaries** between species.
2. **K-Nearest Neighbors — KNN (Instance-Based / Lazy Learner):**  
   KNN does almost zero work during `fit()`—it simply stores the 120 scaled training flowers. When a new flower arrives, it measures the **Euclidean distance** $d = \sqrt{\sum (x_i - y_i)^2}$ to every training flower, grabs the `K` nearest neighbors, and picks the majority species.
   - **Choosing Optimal `K` in KNN:**
     - Too small (`K=1`): noisy, memorizes outliers (**overfitting**).
     - Too large (`K=20`): blurs class boundaries (**underfitting**).
     - We loop `K = 1` to `20`, evaluate **5-Fold Cross-Validation**, and plot the accuracy curve—finding **`K = 5`** achieves the highest CV accuracy (`96.67%`).
3. **Support Vector Machine — SVM (Maximum-Margin Classifier):**  
   Imagine two clusters of flowers separated by an alley. Many lines can split them, but SVM picks the line/surface that creates the **widest possible street (margin)** between the closest borderline flowers (**Support Vectors**). Using the **RBF (Radial Basis Function) kernel**, SVM bends space smoothly so curved borders between `Iris-versicolor` and `Iris-virginica` are handled cleanly.
4. **Gaussian Naive Bayes (Probabilistic Bayes' Rule):**  
   Uses **Bayes' Theorem**: $P(\text{Species} \mid X) \propto P(\text{Species}) \times \prod P(x_i \mid \text{Species})$. It models each feature inside each species as a Gaussian (normal bell curve) using that species' mean and variance. It is called *"naive"* because it pretends the 4 features are independent—yet even when correlated, it works remarkably well (`96.67%` test accuracy here!).
5. **Decision Tree Classifier (Rule-Based Flowchart):**  
   Builds an upside-down tree of yes/no questions (for instance, `PetalLengthCm <= 2.45`). At each split, it chooses the feature and threshold that minimizes **Gini Impurity** ($G = 1 - \sum p_i^2$, where `0.0` means a 100% pure single-species group). Setting `max_depth=4` prevents the tree from memorizing individual outliers.
6. **Random Forest Classifier (Ensemble / Wisdom of the Crowd):**  
   One Decision Tree can be sensitive to small changes in training data. Random Forest fixes this via **Bagging (Bootstrap Aggregating)**: it builds `100` diverse trees, each trained on a random bootstrapped subset of flowers and random feature candidates, then averages their votes. It also measures how much each feature reduced impurity across all 100 trees (**Feature Importance**).

---

### 4.8 Model Evaluation Metrics Explained From Scratch

#### 1. Confusion Matrix
A grid comparing **Actual Species** (rows) vs **Predicted Species** (columns):
- **Diagonal cells:** Correct predictions!
- **Off-diagonal cells:** Misclassifications (errors).

#### 2. Accuracy, Precision, Recall, and F1-Score
For any class (say `Iris-versicolor`):
- **True Positive (TP):** Predicted Versicolor, actually Versicolor.
- **False Positive (FP):** Predicted Versicolor, actually Virginica.
- **False Negative (FN):** Actually Versicolor, predicted Virginica.
- **True Negative (TN):** Neither predicted nor actually Versicolor (correctly classified as Setosa/Virginica).

$$\text{Accuracy} = \frac{\text{Total Correct Predictions}}{\text{Total Predictions}}$$

$$\text{Precision} = \frac{TP}{TP + FP} \quad \text{("When the model predicts this species, how often is it right?")}$$

$$\text{Recall} = \frac{TP}{TP + FN} \quad \text{("Out of all real flowers of this species, how many did it catch?")}$$

$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} \quad \text{(Harmonic mean balancing Precision and Recall)}$$

- **Worked Example (Using Our Real SVM Test Results):**
  - On the `30` test flowers (`10` per species), SVM predicted `29/30` correctly (`96.67%` Accuracy): `10/10` Setosa, `9/10` Versicolor (`1` misclassified as Virginica), and `10/10` Virginica.
  - For **`Iris-virginica`**: `TP = 10`, `FP = 1` (the Versicolor mistake), `FN = 0`:
    - $\text{Precision} = 10 / (10 + 1) = 0.91$ (`91%`)
    - $\text{Recall} = 10 / (10 + 0) = 1.00$ (`100%`)
  - **Macro Avg vs. Weighted Avg:** Macro average takes the simple unweighted mean across all 3 species; Weighted average weights by class support (`10` each here, so both are equal on a balanced test set!).

#### 3. 5-Fold Cross-Validation (CV)
With only 30 flowers in a single test split, 1 flower equals `3.33%` accuracy! **5-Fold Cross-Validation** splits the 120 training flowers into 5 equal parts (`24` each), trains 5 times holding out a different fold each time, and averages the 5 scores. This gives a much more trustworthy estimate of real-world generalization.

```text
Fold 1: [ TEST ] [Train] [Train] [Train] [Train]  -> Score 1
Fold 2: [Train] [ TEST ] [Train] [Train] [Train]  -> Score 2
Fold 3: [Train] [Train] [ TEST ] [Train] [Train]  -> Score 3
Fold 4: [Train] [Train] [Train] [ TEST ] [Train]  -> Score 4
Fold 5: [Train] [Train] [Train] [Train] [ TEST ]  -> Score 5
                                                   ─────────
                         Final CV Mean Accuracy = Average(1..5)
```

#### 4. Multi-Class ROC-AUC Curve (One-vs-Rest)
Plots **True Positive Rate** vs **False Positive Rate** across all probability thresholds for each species against the rest. **`AUC = 1.00`** means perfect probability ranking, while `AUC = 0.50` is no better than random guessing.

---

## 💻 Step-by-Step Code Walkthrough (Notebook Guide)

Below is the exact human-typed Python workflow implemented inside [`Iris_Flower_Classification.ipynb`](./Iris_Flower_Classification.ipynb), explained line by line in plain English so beginners can follow how theory turns into working code:

<details>
<summary><b>Click to expand Step 1 & 2: Importing Libraries, Loading & Cleaning Iris.csv</b></summary>

```python
# Load dataset
df = pd.read_csv("Iris.csv")
print("Dataset Shape:", df.shape)  # (150, 6)

# Check missing values and drop non-predictive Id column
print(df.isnull().sum())
df = df.drop(columns=['Id'])

# Grouped summary by Species
df.groupby('Species').mean().round(3)
```
- **Why:** Verifies zero nulls, removes `Id` to prevent row-order leakage, and inspects species-level averages.
- **Line-by-Line Explanation:**
  1. `pd.read_csv("Iris.csv")` reads the CSV table from disk into a Pandas DataFrame variable named `df`.
  2. `df.shape` returns a tuple `(rows, columns)` -> `(150, 6)`.
  3. `df.isnull().sum()` scans every cell for missing `NaN` values (`True=1`, `False=0`) and sums them per column.
  4. `df.drop(columns=['Id'])` creates a clean copy without `Id`, leaving the 4 flower measurements + `Species`.
  5. `df.groupby('Species').mean().round(3)` splits the table into 3 species groups and computes the average of each measurement rounded to 3 decimal places.
  6. In the notebook, we also compute `df.groupby('Species').median()`, `.std()`, and run the `1.5 * IQR` loop across `numeric_cols` to confirm only 4 mild biological variations exist in `SepalWidthCm`.

</details>

<details>
<summary><b>Click to expand Step 3: EDA & High-End Visualizations</b></summary>

```python
# 1. Species Balance: sns.countplot() + Donut Pie Chart
# 2. Univariate: 2x2 sns.histplot(..., kde=True) with Mean & Median lines
# 3. Species Spread: 2x2 sns.boxplot() + 2x2 sns.violinplot() + sns.stripplot()
# 4. Bivariate: Sepal vs Petal sns.scatterplot()
# 5. Multivariate: sns.pairplot(df, hue='Species', diag_kind='kde')
# 6. Correlation: sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm')
# 7. Profiles: Grouped Bar Chart + pd.plotting.parallel_coordinates(df, 'Species')
```
- **Why:** Visually proves `Iris-setosa` is completely separable and petal dimensions separate all three species cleanly.
- **Line-by-Line Explanation:**
  1. `plt.subplots(1, 2, ...)` or `plt.subplots(2, 2, ...)` creates multi-panel figures so related charts can be compared side by side.
  2. `sns.countplot()` + `axes[1].pie(...)` with a white `plt.Circle` center builds the bar & donut charts confirming `50 / 50 / 50` balance.
  3. `sns.histplot(..., kde=True)` + `axvline(mean)` / `axvline(median)` reveals bimodal distributions in petal dimensions.
  4. `sns.boxplot()` + `sns.violinplot()` + `sns.stripplot()` combine summary quartiles, density shapes, and raw flower points.
  5. `sns.scatterplot(..., hue='Species', style='Species')` compares Sepal 2D overlap against crisp Petal 2D clustering.
  6. `sns.pairplot()` plots all 6 feature-pair combinations at once; `sns.heatmap(corr_matrix, annot=True)` prints exact Pearson correlation values (`0.96` between petal length & width).
  7. `pd.plotting.parallel_coordinates()` traces all 150 flowers across all 4 normalized axes simultaneously.

</details>

<details>
<summary><b>Click to expand Step 4: Encoding, Stratified Splitting & StandardScaler</b></summary>

```python
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
y_text = df['Species']

le = LabelEncoder()
y = le.fit_transform(y_text)  # {'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```
- **Why:** Encodes strings to integers, creates balanced `120 / 30` splits, and standardizes features without leaking test statistics.
- **Line-by-Line Explanation:**
  1. `X` selects only the 4 numeric input columns; `y_text` isolates the `Species` target column.
  2. `le.fit_transform(y_text)` learns the alphabetical mapping (`0, 1, 2`) and returns numeric array `y`.
  3. `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` puts 80% (`120` rows) in training and 20% (`30` rows) in testing while preserving exact `40/40/40` and `10/10/10` species balance.
  4. `scaler.fit_transform(X_train)` computes the mean & standard deviation *only* from `X_train` and scales `X_train`.
  5. `scaler.transform(X_test)` scales `X_test` using the **same** training mean & std—never refitting on test data!

</details>

<details>
<summary><b>Click to expand Step 5 & 6: Training 6 Models, Tuning K & Plotting Boundaries</b></summary>

```python
# Model 1: Logistic Regression
lr_model = LogisticRegression(max_iter=200, random_state=42)
lr_model.fit(X_train_scaled, y_train)

# Model 2: KNN (after tuning K = 1..20 -> best_k = 5)
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

# Model 3: Support Vector Machine (RBF Kernel)
svm_model = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
svm_model.fit(X_train_scaled, y_train)

# Model 4: Gaussian Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)

# Model 5: Decision Tree (unscaled cm features for readable flowchart)
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_model.fit(X_train, y_train)

# Model 6: Random Forest (100 trees)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
```
- Plus `plot_tree(dt_model, ...)` flowchart, Random Forest `feature_importances_`, One-vs-Rest Multi-Class ROC curves, and `np.meshgrid` 2D decision boundaries on `(PetalLengthCm, PetalWidthCm)`.
- **Line-by-Line Explanation:**
  1. Every Scikit-Learn classifier follows the exact same 3-method pattern: **Instantiate** (`Model(...)`) → **Train** (`.fit(X_train, y_train)`) → **Predict** (`.predict(X_test)`).
  2. Notice `evaluate_model()` in the notebook wraps `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `cross_val_score(..., cv=5)`, `classification_report`, and `sns.heatmap(confusion_matrix(...))` into one clean reusable helper so we don't duplicate plotting code 6 times.
  3. In Step 5.2a, a `for k in range(1, 21):` loop trains 20 KNN models and tracks both Test Accuracy and 5-Fold CV Accuracy, automatically selecting `best_k = 5`.
  4. In Step 6.4, `label_binarize(y_test, classes=[0, 1, 2])` converts `0, 1, 2` into 3 one-vs-rest binary columns so `roc_curve` and `auc` can be plotted per species.
  5. In Step 6.5, `np.meshgrid` builds a dense `250 × 250` grid of `(PetalLengthCm, PetalWidthCm)` points, predicts the species at every pixel, and shades colored decision regions via `contourf()`.

</details>

<details>
<summary><b>Click to expand Step 7: Predicting Unseen Flower Measurements</b></summary>

```python
def predict_iris_species(sepal_length, sepal_width, petal_length, petal_width, model=svm_model):
    new_flower = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
    )
    new_flower_scaled = scaler.transform(new_flower)
    pred_class = model.predict(new_flower_scaled)[0]
    pred_probs = model.predict_proba(new_flower_scaled)[0]
    species_name = le.inverse_transform([pred_class])[0]
    return species_name
```
- **Why:** Reuses the exact `scaler` and `LabelEncoder` from training to classify new flowers and report confidence percentages.
- **Line-by-Line Explanation:**
  1. Wraps the 4 user numbers inside a 1-row `pd.DataFrame` with the exact column names seen during training.
  2. Applies `scaler.transform(new_flower)` using the *already-fitted* training scaler (critical: a new flower must be scaled on the exact same ruler as training data!).
  3. `model.predict()` returns the numeric class (`0`, `1`, or `2`), while `model.predict_proba()` returns the model's confidence percentage for each of the 3 species.
  4. `le.inverse_transform([pred_class])[0]` converts the number back into a human-readable species name (`'Iris-setosa'`, `'Iris-versicolor'`, or `'Iris-virginica'`).

</details>

---

## 📊 Results & Model Comparison

All numbers below are **exact observed outputs** from executing [`Iris_Flower_Classification.ipynb`](./Iris_Flower_Classification.ipynb):

| Rank | Classification Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | 5-Fold CV Mean Acc | CV Std |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Support Vector Machine (SVM)** | **96.67%** | **96.97%** | **96.67%** | **96.66%** | **96.67%** | ±3.12% |
| 🥈 | **K-Nearest Neighbors (`K=5`)** | 93.33% | 94.44% | 93.33% | 93.27% | **96.67%** | ±3.12% |
| 🥉 | **Gaussian Naive Bayes** | **96.67%** | **96.97%** | **96.67%** | **96.66%** | 95.83% | ±2.64% |
| 4 | **Logistic Regression** | 93.33% | 93.33% | 93.33% | 93.33% | 95.83% | ±2.64% |
| 5 | **Random Forest Classifier** | 90.00% | 90.24% | 90.00% | 89.97% | 95.00% | ±1.67% |
| 6 | **Decision Tree Classifier** | 93.33% | 93.33% | 93.33% | 93.33% | 94.17% | ±2.04% |

### Random Forest Feature Importance Ranking

| Rank | Feature | Importance Score |
| :-: | :--- | :---: |
| 1 | **`PetalWidthCm`** | **43.72%** (`0.437`) |
| 2 | **`PetalLengthCm`** | **43.15%** (`0.431`) |
| 3 | `SepalLengthCm` | 11.63% (`0.116`) |
| 4 | `SepalWidthCm` | 1.50% (`0.015`) |

### How to Interpret the Model Comparison Table
- **Never judge by Test Accuracy alone:** On a 30-sample test set, even 1 single borderline flower changes Test Accuracy by `3.33%` (which is why Random Forest shows `90.00%` on Test vs. `95.00%` on 5-Fold CV).
- **CV Mean Accuracy + CV Std:** Looking at **5-Fold Cross-Validation Mean Accuracy** alongside **CV Std** tells you both how accurate *and* how consistent a model is across different data splits. Here, **SVM (`RBF`)** leads cleanly with **`96.67%`** on both Test and 5-Fold CV!

### Sample Predictions on Unseen Flowers (Top-Ranked SVM Model)

| Input `(SL, SW, PL, PW)` in cm | Predicted Species | Confidence Probability |
| :--- | :--- | :---: |
| `(5.0, 3.4, 1.5, 0.2)` | **`Iris-setosa`** | **97.2%** |
| `(6.0, 2.8, 4.3, 1.3)` | **`Iris-versicolor`** | **97.9%** |
| `(6.8, 3.1, 5.7, 2.2)` | **`Iris-virginica`** | **98.5%** |

---

## 💡 Key Insights & Takeaways

1. **Petal features do almost all the heavy lifting:** Together, `PetalWidthCm` (43.72%) and `PetalLengthCm` (43.15%) account for **86.87%** of Random Forest's predictive power and share a **`0.963`** Pearson correlation.
2. **Every single model achieved 100% precision & recall on `Iris-setosa`:** Because Setosa's petals are far smaller (`1.0 – 1.9 cm`), it sits completely separated in feature space.
3. **Why Cross-Validation matters on small datasets:** On a 30-flower test split, 1 misclassified flower changes accuracy by `3.33%`. Using **5-Fold Cross-Validation** shows all 6 models generalize consistently between **`94.17%` and `96.67%`**, with **SVM (RBF Kernel)** ranking #1 overall (`96.67%` Test & `96.67%` CV accuracy).
4. **Core Data Science Lessons Learned:**
   - Always inspect and drop non-predictive IDs (`Id`) before modeling to prevent **Data Leakage**.
   - Always fit scalers (`StandardScaler`) and encoders cleanly on training data before transforming test or unseen inputs.
   - Pairing visual **EDA** with multiple algorithms and **Cross-Validation** produces models you can explain, trust, and defend.

---

## 📁 Project Structure & How to Run

```text
Task-1/
├── banner.png                         # Custom high-res README hero banner
├── Iris.csv                           # Raw dataset (150 samples, 6 columns)
├── Iris_Flower_Classification.ipynb   # Complete executed notebook with 21 visualizations
└── README.md                          # Theory-from-scratch + code documentation
```

### Run Locally in 3 Steps

1. **Install required Python libraries:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
2. **Navigate to the `Task-1` directory:**
   ```bash
   cd "Task-1"
   ```
3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook Iris_Flower_Classification.ipynb
   ```

---

<div align="center">

**CodeAlpha Data Science Internship — Module 1 (Task 1: Iris Flower Classification)**  
*Built cleanly from scratch for clarity, reproducibility, and complete conceptual understanding.*

</div>
