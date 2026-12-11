![CodeAlpha Data Science Tasks Banner](./banner.png)

<div align="center">

<!-- Badges -->
[![CodeAlpha](https://img.shields.io/badge/CodeAlpha-Data%20Science%20Internship-0284c7?style=for-the-badge&logo=target&logoColor=white)](https://www.codealpha.tech/)
[![Tasks Completed](https://img.shields.io/badge/Tasks%20Completed-2%20%2F%204%20(Criteria%20Met)-10b981?style=for-the-badge&logo=checkmarx&logoColor=white)](#-internship-task-tracker)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](#-featured-project-showcases)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Supervised%20%26%20Unsupervised-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](#-skills--tech-stack-demonstrated)

[![Pandas](https://img.shields.io/badge/Pandas-Data%20Engineering-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Custom%20Visuals-11557c?style=flat-square)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-4c72b0?style=flat-square)](https://seaborn.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Hypothesis%20%26%20Clustering-8CAAE6?style=flat-square&logo=scipy&logoColor=white)](https://scipy.org/)
[![Visualizations](https://img.shields.io/badge/Embedded%20Charts-45%20Visual%20Panels-7c3aed?style=flat-square)](#-featured-project-showcases)
[![GitHub Repo](https://img.shields.io/badge/GitHub-charan21042005%2Fcodealpha__tasks-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/charan21042005/codealpha_tasks)

<br />

> **End-to-End Data Science Portfolio** — From raw messy CSV auditing, statistical hypothesis testing, and **45 embedded visualizations** to supervised classification, regression benchmarking, unsupervised clustering, and beginner-friendly textbook documentation.

</div>

---

## 📑 Table of Contents

1. [About This Repository](#-about-this-repository)
2. [Internship Task Tracker](#-internship-task-tracker)
3. [Featured Project Showcases](#-featured-project-showcases)
   - [Task 1: Iris Flower Classification](#-task-1-iris-flower-classification)
   - [Task 2: Unemployment Analysis in India (Covid-19 & Policy)](#-task-2-unemployment-analysis-in-india-covid-19--policy)
4. [Skills & Tech Stack Demonstrated](#-skills--tech-stack-demonstrated)
5. [Repository Structure](#-repository-structure)
6. [How to Run Locally](#-how-to-run-locally)
7. [Author & Submission Info](#-author--submission-info)

---

## 🚀 About This Repository

This repository houses the completed **Data Science Internship (Module M1)** projects for **CodeAlpha**, crafted by **Tokachichu SriCharan**.

Every task goes beyond minimal boilerplate to deliver a complete, self-contained, human-readable **Data Science learning & production workflow**:
- **Clean, Beginner-Friendly Python:** Human-typed step-by-step notebooks with zero opaque shortcuts.
- **Visual-First Storytelling:** **45 embedded multi-panel visualizations** (`21` in Task 1 + `24` in Task 2), each paired with a pre-plot **"Why We Use It / How to Read It"** guide and a post-plot **Data Insight**.
- **Textbook-Grade Documentation:** Every project folder includes an exhaustive, illustrated `README.md` explaining all statistical, economic, and machine learning concepts from absolute scratch.

---

## ✅ Internship Task Tracker

Per the official **CodeAlpha Data Science Tasks & Instructions (M1)** guidelines, interns must complete **a minimum of 2 or 3 tasks out of 4** for internship certification eligibility:

| Task | Project Title | Core Domain | Notebook | Documentation | Status |
| :-: | :--- | :--- | :---: | :---: | :---: |
| **Task 1** | **Iris Flower Classification** | Supervised Multi-Class Classification (`6` Models) | [`Iris_Flower_Classification.ipynb`](./Task-1/Iris_Flower_Classification.ipynb) | [`Task-1/README.md`](./Task-1/README.md) | ✅ **Completed** |
| **Task 2** | **Unemployment Analysis with Python** | Real-World Cleaning, Covid-19 EDA, Clustering & Regression | [`Unemployment_Analysis.ipynb`](./Task-2/Unemployment_Analysis.ipynb) | [`Task-2/README.md`](./Task-2/README.md) | ✅ **Completed** |
| **Task 3** | Car Price Prediction with ML | Feature Engineering & Regression | — | — | 🗓️ *Optional* |
| **Task 4** | Sales Prediction using Python | Marketing Analytics & Forecasting | — | — | 🗓️ *Optional* |

---

## 🌟 Featured Project Showcases

### 🌸 Task 1: Iris Flower Classification

![Task 1 Banner](./Task-1/banner.png)

> **Goal:** Classify three Iris species (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`) from four physical petal and sepal measurements (`Iris.csv`, `150` samples), build intuition via deep EDA, and benchmark **6 supervised ML classifiers**.

#### Highlights & Verified Results
- **Data Audit & Leakage Prevention:** Verified zero missing values, inspected `1.5 × IQR` outliers, and dropped non-predictive `Id` so models learn genuine botanical measurements rather than row order.
- **21 Embedded Visualizations:** Species bar & donut charts, 2×2 Histogram + KDE grids with Mean/Median lines, Boxplots, Violin + Strip plots, Sepal vs. Petal scatter plots, Multivariate Pairplot, Correlation Heatmap (`PetalLengthCm` & `PetalWidthCm` = `0.963`), Parallel Coordinates, KNN `K=1..20` tuning curve, Decision Tree Flowchart (`plot_tree`), Feature Importance, One-vs-Rest Multi-Class ROC-AUC curves, and 2D Decision Boundaries.
- **6-Model Benchmark (80/20 Stratified Split + 5-Fold Cross-Validation):**

| Rank | Classification Model | Test Accuracy | Macro F1 | 5-Fold CV Mean |
| :-: | :--- | :---: | :---: | :---: |
| 🥇 | **Support Vector Machine (SVM — RBF)** | **`96.67%`** | **`96.66%`** | **`96.67%`** |
| 🥈 | **K-Nearest Neighbors (`K=5` Tuned)** | `93.33%` | `93.27%` | **`96.67%`** |
| 🥉 | **Gaussian Naive Bayes** | **`96.67%`** | **`96.66%`** | `95.83%` |
| 4 | **Logistic Regression** | `93.33%` | `93.33%` | `95.83%` |
| 5 | **Random Forest Classifier (`100` Trees)** | `90.00%` | `89.97%` | `95.00%` |
| 6 | **Decision Tree Classifier (`max_depth=4`)** | `93.33%` | `93.33%` | `94.17%` |

- **Key Discovery:** `PetalWidthCm` (`43.72%`) and `PetalLengthCm` (`43.15%`) account for **`86.87%`** of Random Forest's predictive importance; unseen test flower predictions (`predict_iris_species`) achieved **`97.2%`–`98.5%`** confidence.

🔗 **Explore Task 1:** [**Open Notebook**](./Task-1/Iris_Flower_Classification.ipynb) · [**Read Full Textbook Guide**](./Task-1/README.md) · [**View Dataset**](./Task-1/Iris.csv)

---

### 📈 Task 2: Unemployment Analysis in India (Covid-19 & Policy)

![Task 2 Banner](./Task-2/banner.png)

> **Goal:** Clean and analyze real-world Indian unemployment survey datasets (`Unemployment in India.csv` & `Unemployment_Rate_upto_11_2020.csv`), statistically prove the **Covid-19 lockdown shock**, isolate **2019 seasonal patterns vs. 2020 YoY disruption**, cluster states via Unsupervised ML, and propose actionable **economic & social policies**.

#### Highlights & Verified Results
- **Real-World Data Engineering:** Stripped hidden whitespace from headers & strings, dropped `28` blank `NaN` rows (`768 → 740`), renamed duplicate `Region.1 → Zone`, caught & fixed **swapped `latitude` / `longitude` columns** in the 2020 CSV, and engineered `Year`, `Month`, `Quarter`, `Employed_Millions`, and `Lockdown_Phase`.
- **24 Embedded Multi-Panel Visualizations:** Univariate KDE histograms, 14-month National Timeline, Rural vs. Urban trends, 3-Panel Labour Triad (`Unemployment %`, `Employed`, `LPR %`), Lockdown Phase Boxplot + Top-12 Shock Dumbbell Chart, State × Month Heatmap (`27 × 10`), 2019 Seasonality vs. YoY Comparison, Fixed-Coordinate Geospatial Map of India, 4-Quadrant Policy Matrix, 3-Month Rolling Mean + MoM Change, Quarterly Macro Comparison, State Urban–Rural Parity Scatter, Post-Lockdown Recovery Speed, K-Means Elbow + Cluster Scatter, Ward Hierarchical Dendrogram, ECDF Curves, Stability vs. Volatility Matrix, Zone × Phase Dual Heatmaps, 10-State Small Multiples, and 4-Model Regression Diagnostics.
- **Key Statistical, ML & Policy Findings:**
  - **Covid-19 Shock Proven Statistically:** Mean unemployment jumped from **`9.51%`** (`May 2019–Feb 2020`) to **`17.77%`** (`Mar–Jun 2020`) — Welch's `t = 7.5168`, **`p = 1.10 × 10⁻¹²`**. National peak hit **`24.88%`** in **May 2020** (`+12.9%` MoM jump in April, `-13.0%` rebound in June), while Labour Participation Rate (`LPR`) fell from `43.72%` to `35.14%`.
  - **Urban vs. Rural & Seasonality:** Urban (`13.17%`) exceeded Rural (`10.32%`), with `May` jumping **~2.8× YoY** (`8.87%` in 2019 → `24.88%` in 2020); only **4 states** (`Odisha`, `Karnataka`, `Kerala`, `Telangana`) had `Rural > Urban`.
  - **State Clusters (`K-Means K=3` & `Ward Dendrogram`):** Automatically segmented states into **Chronic High-Stress** (`6` states: `Haryana`, `Tripura`, `Delhi`, `J&K`, `Himachal Pradesh`, `Rajasthan`), **Resilient/Moderate** (`16` states), and **High-Shock Rebounders** (`4` states: `Puducherry`, `Tamil Nadu`, `Bihar`, `Jharkhand` — `Puducherry` & `Tamil Nadu` recovered `81%` post-lockdown).
  - **4-Model Regression Benchmark (`Shuffled 5-Fold CV`):** **Gradient Boosting** achieved **`Test R² = 0.566` (`MAE = 4.463%`, `RMSE = 6.390%`)**, while **Random Forest** achieved **`CV R² = 0.373`** (`Test R² = 0.500`).

🔗 **Explore Task 2:** [**Open Notebook**](./Task-2/Unemployment_Analysis.ipynb) · [**Read Full Textbook Guide**](./Task-2/README.md) · [**Area Dataset**](./Task-2/Unemployment%20in%20India.csv) · [**2020 Geo Dataset**](./Task-2/Unemployment_Rate_upto_11_2020.csv)

---

## 🛠️ Skills & Tech Stack Demonstrated

| Category | Techniques & Tools Applied |
| :--- | :--- |
| **Data Wrangling & Cleaning** | `pandas`, whitespace normalization, `dropna()`, duplicate header resolution, coordinate sanity validation, `datetime` parsing, feature engineering |
| **Statistical & Trend Analysis** | Descriptive stats (`mean`, `median`, `std`, `IQR`), Skewness & Kurtosis, ECDF, **Welch's t-test** (`scipy.stats`), YoY/MoM/Quarterly/Rolling 3M windows |
| **Data Visualization (`45` Panels)** | `matplotlib`, `seaborn` — KDE, Boxplots, Violin+Strip, Pairplots, Heatmaps, Parallel Coordinates, Dumbbell Charts, Geospatial Bubble Maps, Dendrograms, Decision Boundaries, ROC-AUC |
| **Supervised ML** | `LogisticRegression`, `KNeighborsClassifier` (K-tuning), `SVC` (RBF), `GaussianNB`, `DecisionTreeClassifier` (`plot_tree`), `RandomForestClassifier/Regressor`, `GradientBoostingRegressor`, `LinearRegression` |
| **Unsupervised ML** | `StandardScaler`, `KMeans` + Elbow Inertia Optimization, Agglomerative Hierarchical Clustering (`ward` linkage) |
| **Evaluation & Validation** | Stratified `train_test_split`, `KFold` & 5-Fold Cross-Validation, Confusion Matrices, Precision/Recall/F1, One-vs-Rest ROC-AUC, `R²`, `MAE`, `RMSE`, Residual Plots |

---

## 📁 Repository Structure

```text
codealpha_tasks/
├── banner.png                                  # Root portfolio hero banner
├── README.md                                   # Portfolio overview & submission guide (this file)
├── Task-1/
│   ├── banner.png                              # Task-1 botanical hero banner
│   ├── Iris.csv                                # Iris flower dataset (150 rows, 6 cols)
│   ├── Iris_Flower_Classification.ipynb        # Executed notebook (41 code cells, 21 charts)
│   └── README.md                               # Textbook ML classification guide & results
└── Task-2/
    ├── banner.png                              # Task-2 macro analytics hero banner
    ├── Unemployment in India.csv               # Area-level dataset (May 2019 – Jun 2020)
    ├── Unemployment_Rate_upto_11_2020.csv      # State/Zone & Geo dataset (Jan – Oct 2020)
    ├── Unemployment_Analysis.ipynb             # Executed notebook (35 code cells, 24 charts)
    └── README.md                               # Textbook EDA, stats, clustering & policy guide
```

---

## ⚡ How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/charan21042005/codealpha_tasks.git
   cd codealpha_tasks
   ```
2. **Install all required Python packages:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
   ```
3. **Launch Jupyter Notebook and open either task:**
   ```bash
   jupyter notebook
   ```
   - Open `Task-1/Iris_Flower_Classification.ipynb` for **Task 1**
   - Open `Task-2/Unemployment_Analysis.ipynb` for **Task 2**

---

<div align="center">

### 👤 Author & Internship Submission
**Tokachichu SriCharan** — *CodeAlpha Data Science Intern*  
GitHub: **[@charan21042005](https://github.com/charan21042005)** · Repository: **[`codealpha_tasks`](https://github.com/charan21042005/codealpha_tasks)**

*Built end-to-end with clean Python, rigorous validation, and beginner-friendly documentation.*

</div>
