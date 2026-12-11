![Unemployment Analysis in India Banner](./banner.png)

<div align="center">

<!-- Badges -->
[![CodeAlpha](https://img.shields.io/badge/CodeAlpha-Data%20Science%20Internship-e74c3c?style=for-the-badge&logo=target&logoColor=white)](https://www.codealpha.tech/)
[![Task](https://img.shields.io/badge/Task%202-Unemployment%20Analysis-f39c12?style=for-the-badge&logo=checkmarx&logoColor=white)](#-codealpha-task-2-requirements-mapping)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](./Unemployment_Analysis.ipynb)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-KMeans%20%26%20RF-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Statistical%20Tests-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org/)

[![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning%20%26%20EDA-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Time%20Series%20%26%20Maps-11557c?style=flat-square)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Visuals-4c72b0?style=flat-square)](https://seaborn.pydata.org/)
[![Lockdown Peak](https://img.shields.io/badge/May%202020%20Peak-24.88%25-c0392b?style=flat-square)](#-key-findings--statistical-results)
[![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)](#-project-structure--how-to-run)

</div>

---

## Table of Contents

1. [Project Overview](#-project-overview)
2. [CodeAlpha Task-2 Requirements Mapping](#-codealpha-task-2-requirements-mapping)
3. [Dataset Descriptions (Both CSV Files)](#-dataset-descriptions-both-csv-files)
4. [Complete Data Science & Economic Concepts (From Absolute Scratch)](#-complete-data-science--economic-concepts-from-absolute-scratch)
   - [4.1 Economic Definitions: Unemployment Rate, Employed & LPR](#41-economic-definitions-unemployment-rate-employed--lpr)
   - [4.2 Real-World Data Cleaning & Auditing Concepts](#42-real-world-data-cleaning--auditing-concepts)
   - [4.3 Datetime Parsing & Temporal Feature Engineering](#43-datetime-parsing--temporal-feature-engineering)
   - [4.4 Descriptive Statistics, Skewness & Outlier Interpretation](#44-descriptive-statistics--skewness--outlier-interpretation)
   - [4.5 Hypothesis Testing: Welch's t-test & p-values Explained Simply](#45-hypothesis-testing-welchs-t-test--p-values-explained-simply)
   - [4.6 Visualization Theory: Reading Every Chart Used in Task 2](#46-visualization-theory-reading-every-chart-used-in-task-2)
   - [4.7 Seasonal vs. Cyclical vs. Crisis Shock (YoY Analysis)](#47-seasonal-vs-cyclical-vs-crisis-shock-yoy-analysis)
   - [4.8 Rolling Moving Averages, MoM Deltas, Quarterly Aggregation & Recovery Speed](#48-rolling-moving-averages-mom-deltas-quarterly-aggregation--recovery-speed)
   - [4.9 Unsupervised Machine Learning: K-Means State Clustering & Elbow Method](#49-unsupervised-machine-learning-k-means-state-clustering--elbow-method)
   - [4.10 Predictive Feature-Impact Modeling (Random Forest Regressor, R² & MAE)](#410-predictive-feature-impact-modeling-random-forest-regressor-r²--mae)
   - [4.11 Empirical CDF (ECDF), Skewness & Kurtosis Explained From Scratch](#411-empirical-cdf-ecdf-skewness--kurtosis-explained-from-scratch)
   - [4.12 State Stability vs. Volatility Matrix (Mean vs. Standard Deviation)](#412-state-stability-vs-volatility-matrix-mean-vs-standard-deviation)
   - [4.13 Hierarchical Clustering & Ward Linkage Dendrograms](#413-hierarchical-clustering--ward-linkage-dendrograms)
   - [4.14 Multi-Model Regression Comparison & Residual Diagnostics](#414-multi-model-regression-comparison--residual-diagnostics)
5. [Step-by-Step Code Walkthrough (Notebook Guide)](#-step-by-step-code-walkthrough-notebook-guide)
6. [Key Findings & Statistical Results](#-key-findings--statistical-results)
7. [Economic & Social Policy Recommendations](#-economic--social-policy-recommendations)
8. [Project Structure & How to Run](#-project-structure--how-to-run)

---

## 📌 Project Overview

This folder contains the complete end-to-end Data Science analysis for **Task 2: Unemployment Analysis with Python** under the **CodeAlpha Data Science Internship (Module M1)**.

Unlike clean toy datasets, real-world macroeconomic data comes with messy whitespace, blank rows, duplicate column headers, and even swapped geographical coordinates. In this project, we systematically audit and clean **both** unemployment datasets provided in `Task-2`, uncover the **Covid-19 lockdown shock** across India's rural, urban, state, and zonal labour markets, isolate **2019 seasonal patterns vs. 2020 pandemic disruption**, and translate findings into concrete **economic and social policy recommendations**.

### End-to-End Analytics Workflow (Big Picture)

```text
1. Raw Data Ingestion      ──► Load both CSVs (Area-Level 2019–2020 & State/Zone 2020)
       │
       ▼
2. Real-World Data Cleaning──► Strip spaces, drop 28 NaN rows, rename 'Region.1', fix swapped Lat/Lon
       │
       ▼
3. Feature Engineering     ──► Parse Dates, extract Year/Month/Quarter, tag Lockdown Phases
       │
       ▼
4. Exploratory Visuals     ──► 24 multi-panel charts (Timelines, ECDF, Small Multiples, Maps)
       │
       ▼
5. Statistical & ML Models ──► Welch's t-test, K-Means + Hierarchical Clustering & 4 Regressors
       │
       ▼
6. Policy Insights         ──► 4-Quadrant Matrix, Stability Matrix, Recovery & Recommendations
```

---

## ✅ CodeAlpha Task-2 Requirements Mapping

| Requirement from CodeAlpha M1 PDF | How It Is Accomplished in `Task-2` |
| :--- | :--- |
| **Analyze unemployment rate data representing unemployed people percentage** | Analyzed both [`Unemployment in India.csv`](./Unemployment%20in%20India.csv) (`740` clean rows) and [`Unemployment_Rate_upto_11_2020.csv`](./Unemployment_Rate_upto_11_2020.csv) (`267` clean rows) end-to-end. |
| **Use Python for data cleaning, exploration, and visualization of unemployment trends** | Fixed hidden header spaces, 28 blank rows, duplicate column names, and swapped `latitude`/`longitude` coordinates; built **24 high-end multi-panel charts** inside [`Unemployment_Analysis.ipynb`](./Unemployment_Analysis.ipynb). |
| **Investigate the impact of Covid-19 on unemployment rates** | Quantified Pre-Covid (`9.51%`) vs. Covid Period (`17.77%`) with Welch's t-test ($p = 1.10 \times 10^{-12}$), tracked the **April–May 2020 spike (`24.88%`)**, MoM surges (`+12.9%` / `-13.0%`), **Zone × Phase Heatmaps**, and ranked top-shocked states via a **Dumbbell Chart**. |
| **Identify key patterns or seasonal trends in the data** | Separated 2019 pre-pandemic monthly seasonality (`8.87%–9.90%`) from YoY May/June shocks, analyzed **3-Month Rolling Averages**, **Quarterly trends (`2019 Q2–2020 Q2`)**, **ECDF distributions**, **Rural-Urban Parity Gaps**, **Volatility vs. Mean Stability**, **Post-Lockdown Recovery Speeds**, and **10-State Small Multiples**. |
| **Present insights that could inform economic or social policies** | Built a **4-Quadrant Policy Targeting Matrix**, applied **K-Means (`K=3`) & Hierarchical Ward Clustering**, compared **4 Regression Models** with residual diagnostics, and delivered 5 data-backed recommendations. |

---

## 📊 Dataset Descriptions (Both CSV Files)

Both files originate from CMIE (Centre for Monitoring Indian Economy) monthly labour surveys across Indian states and union territories:

### 1. [`Unemployment in India.csv`](./Unemployment%20in%20India.csv) *(Area-Level Dataset)*
- **Raw Shape:** `768 rows × 7 columns` → **Clean Shape:** `740 rows` (`28` blank `NaN` rows removed)
- **Time Span:** **May 2019 – June 2020** (`14` months)
- **Coverage:** **28 States/UTs** split into **`Area`** = `Urban` (`381` rows) and `Rural` (`359` rows)
- **Best Used For:** Pre-Covid 2019 baseline vs. Covid 2020 comparison, Year-over-Year (May & June) checks, and **Rural vs. Urban** gap analysis.

### 2. [`Unemployment_Rate_upto_11_2020.csv`](./Unemployment_Rate_upto_11_2020.csv) *(2020 State & Zone Dataset)*
- **Raw Shape:** `267 rows × 9 columns` → **Clean Shape:** `267 rows` (`0` missing values)
- **Time Span:** **January 2020 – October 2020** (`10` months)
- **Coverage:** **27 States** grouped into **5 Geographical Zones** (`North`, `South`, `East`, `West`, `Northeast`) with `Latitude` & `Longitude` coordinates.
- **Best Used For:** Tracking the full **2020 Pandemic Arc** (`Pre-Lockdown` → `Lockdown Shock` → `Unlock Recovery`), Zone trends, State × Month Heatmap, and **Geospatial India Mapping**.

| Cleaned Column Name | Original CSV Name(s) | Meaning |
| :--- | :--- | :--- |
| `State` | `Region` | Indian State or Union Territory |
| `Date` | `' Date'` | Survey month-end date (parsed to `datetime64`) |
| `Frequency` | `' Frequency'` | Survey frequency (`Monthly` / `M`) |
| `Unemployment_Rate` | `' Estimated Unemployment Rate (%)'` | Percentage of active labour force that is unemployed |
| `Employed` / `Employed_Millions` | `' Estimated Employed'` | Estimated number of employed people (and in Millions) |
| `Labour_Participation_Rate` | `' Estimated Labour Participation Rate (%)'` | Percentage of working-age population active in labour force |
| `Area` *(Dataset 1)* | `Area` | `Rural` or `Urban` |
| `Zone` *(Dataset 2)* | `Region.1` *(2nd `Region` col)* | Geographical region (`North`, `South`, `East`, `West`, `Northeast`) |
| `Latitude` / `Longitude` *(Dataset 2)* | `longitude` / `latitude` *(swapped in CSV!)* | Corrected geographic coordinates (`10.85°–33.78°N`, `71.19°–92.94°E`) |

---

## 🧠 Complete Data Science & Economic Concepts (From Absolute Scratch)

This section explains every economic, statistical, and Python Data Science concept used in [`Unemployment_Analysis.ipynb`](./Unemployment_Analysis.ipynb) from the ground up.

---

### 4.1 Economic Definitions: Unemployment Rate, Employed & LPR

Beginners often confuse **Unemployment Rate** with "percentage of all citizens without a job." Economists define three distinct groups inside the **Working-Age Population** (typically ages 15+):
1. **Employed:** People currently working for pay or profit.
2. **Unemployed:** People *without* a job who are **actively looking and available for work**.
3. **Out of the Labour Force:** Students, retirees, homemakers, or **discouraged workers** who stopped looking for jobs.

From these, two critical percentages are calculated:

$$\text{Labour Participation Rate (LPR)} = \frac{\text{Employed} + \text{Unemployed}}{\text{Working-Age Population}} \times 100$$

$$\text{Unemployment Rate} = \frac{\text{Unemployed}}{\text{Employed} + \text{Unemployed}} \times 100$$

- **Worked Textbook Example:** Suppose a state has `1,000` working-age adults: `380` are Employed, `40` are actively looking for jobs (Unemployed), and `580` are students/retirees/homemakers (Out of Labour Force).
  - Active Labour Force $= 380 + 40 = 420$
  - $\text{LPR} = (420 / 1000) \times 100 = 42.0\%$
  - $\text{Unemployment Rate} = (40 / 420) \times 100 = 9.52\%$
  - Notice that if `60` employed people lose their jobs and **give up searching**, the Unemployment Rate barely changes while **LPR drops sharply**!

> **Why Tracking Both Matters (Crucial Policy Lesson!):**  
> During a severe lockdown, if millions of workers lose jobs *and stop actively searching* because factories are closed, **LPR drops** (`43.72%` → `35.14%` in April 2020) while **Unemployment Rate** captures those still seeking work (`23.64%`). Looking at all 3 indicators together (**Step 3.4 Triad Chart**) prevents underestimating true economic distress!

---

### 4.2 Real-World Data Cleaning & Auditing Concepts

Before plotting a single chart, data scientists audit data quality. Here are the **4 real bugs** found and fixed inside `Task-2`:

1. **Leading Whitespace in Column Headers & Strings:**  
   In both CSVs, columns had leading spaces like `' Date'` and `' Estimated Unemployment Rate (%)'`. Trying `df['Date']` raises a `KeyError`! Fix: `df.columns = df.columns.str.strip()` and `.str.strip()` on string columns.
2. **Missing (`NaN`) Blank Rows:**  
   `Unemployment in India.csv` had **28 completely blank trailing rows** (`768` → `740`). Fix: `df_area.dropna().reset_index(drop=True)`.
3. **Duplicate Column Header (`Region` → `Region.1`):**  
   `Unemployment_Rate_upto_11_2020.csv` accidentally named two columns `Region`. Pandas automatically renamed the second to `Region.1`. Fix: rename `Region` → `State` and `Region.1` → `Zone`.
4. **Swapped Latitude & Longitude Headers (Domain Sanity Check!):**  
   In the raw 2020 CSV, `longitude` ranged from `10.85` to `33.78` and `latitude` ranged from `71.19` to `92.94`. Knowing India sits roughly between **8°–37° North (Latitude)** and **68°–97° East (Longitude)** immediately reveals the two column names were swapped! Fix: rename `longitude` → `Latitude` and `latitude` → `Longitude`.

---

### 4.3 Datetime Parsing & Temporal Feature Engineering

When `pd.read_csv()` loads `"31-05-2019"`, Python treats it as plain text (`str`), meaning `"01-01-2020"` would sort alphabetically before `"31-05-2019"`!

Converting via `pd.to_datetime(df['Date'], dayfirst=True)` unlocks **Temporal Feature Engineering**:
- `.dt.year` → extracts `2019` or `2020` (for **Year-over-Year** comparisons).
- `.dt.month` & `.dt.strftime('%b')` → extracts `1–12` and `'Jan'..'Dec'` (for **Seasonality**).
- `.dt.to_period('Q')` → groups months into quarters (`2020Q1`, `2020Q2`).
- **Domain Phase Tagging (`Lockdown_Phase`):** Classifies 2020 into `1. Pre-Lockdown (Jan–Feb)`, `2. Lockdown Shock (Mar–May)`, and `3. Unlock Recovery (Jun–Oct)`.

---

### 4.4 Descriptive Statistics, Skewness & Outlier Interpretation

- **Mean vs. Median & Skewness:**
  - In `df_area`, **Mean Unemployment = `11.79%`** while **Median = `8.35%`**.
  - Whenever **Mean > Median**, the distribution is **right-skewed** (pulled upward by extreme lockdown spikes up to `76.74%`).
- **IQR Outlier Rule ($1.5 \times \text{IQR}$):**
  - $\text{IQR} = Q_3 - Q_1$. For `df_area`, $Q_1 = 4.66\%$, $Q_3 = 15.89\%$, $\text{IQR} = 11.23\%$, giving Upper Bound $= 15.89 + 1.5(11.23) = 32.73\%$.
  - **Key Data Science Principle:** Never blindly delete statistical outliers! Those `35` rows above `32.73%` are **real April–May 2020 pandemic shutdowns** in states like Puducherry, Jharkhand, and Bihar. Deleting them would erase the very Covid-19 crisis we want to study!

---

### 4.5 Hypothesis Testing: Welch's t-test & p-values Explained Simply

Seeing a higher average in a chart is good—proving mathematically that it wasn't random luck is even better!

- **Null Hypothesis ($H_0$):** Average unemployment during the Covid-19 period (`Mar–Jun 2020`) is the *same* as the Pre-Covid baseline (`May 2019–Feb 2020`).
- **Alternative Hypothesis ($H_1$):** Average unemployment changed significantly during Covid-19.
- **Why Welch's t-test (`equal_var=False`)?** Unlike Student's t-test, Welch's t-test does **not** assume both groups have equal sample sizes (`536` vs. `204`) or equal variance (pandemic months are far more volatile!).
- **How to Read the `p-value`:** If $p < 0.05$, we reject $H_0$. Our test returned **`t = 7.5168`** and **`p = 1.10 × 10⁻¹²`** (less than 1 in 100 billion chance of occurring by luck!), proving the lockdown surge is overwhelmingly statistically significant.

---

### 4.6 Visualization Theory: Reading Every Chart Used in Task 2

| Chart Used in Notebook | When & Why Data Scientists Use It | What It Revealed in Task 2 |
| :--- | :--- | :--- |
| **Histogram + KDE + Mean/Median** | Check distribution shape and skewness of a single numeric column | `Unemployment_Rate` is right-skewed (`Median 8.35% < Mean 11.79%`) due to lockdown tail |
| **Time-Series Line Chart + Shaded Window** | Track metric changes over time and highlight crisis periods | National unemployment doubled from `~9.5%` to **`24.88%`** in May 2020 |
| **Dual Line + Violin/Boxplot** | Compare two subgroups (`Rural` vs. `Urban`) over time and spread | Urban (`13.17%`) suffered higher average & sharper lockdown spikes than Rural (`10.32%`) |
| **3-Panel Synchronized Triad** | Show how connected macroeconomic indicators move simultaneously | Apr 2020 saw Unemployment surge (`23.64%`), Employed drop (`403M -> 269.5M`), and LPR drop (`43.7% -> 35.1%`) |
| **Dumbbell / Slope Chart** | Compare two time points (`Pre-Lockdown` vs. `Lockdown`) across states | Highlighted exact percentage-point jumps (`Puducherry +43.9%`, `Tamil Nadu +28.0%`, `Jharkhand +27.0%`) |
| **Horizontal Bar Charts** | Rank many categories (`Top 10 Highest` vs `Lowest States`) cleanly | Highest 2020 means: `Haryana 27.48%`, `Tripura 25.06%`; Lowest: `Meghalaya 3.87%`, `Assam 4.86%` |
| **State × Month Heatmap** | Scan 270 state-month cells simultaneously using color intensity | Bright red crisis band across Apr–May 2020 + year-round orange in Haryana/Tripura |
| **Seasonality Curve + YoY Grouped Bar** | Isolate natural calendar cycles from true external shocks | 2019 stayed steady (`8.87%–9.90%`), while May YoY jumped **2.8×** (`8.87%` → `24.88%`) |
| **Geospatial Bubble Map** | Plot state metrics at true `(Longitude, Latitude)` coordinates | Visualized Northern/Northeastern structural belt vs. Eastern/Southern pandemic spikes |
| **Correlation Heatmap + Phase Scatter** | Measure pairwise linear strength and cluster shifts across phases | `Lockdown` shifted points into high-unemployment / low-LPR zone |
| **4-Quadrant Policy Matrix** | Segment states by `Baseline` vs. `Shock` using median crosshairs | Separated **Dual-Crisis** states from **Shock-Sensitive** states for targeted policy |
| **3-Month Rolling Mean + MoM Bar Chart** | Smooth short-term noise & spot exact monthly acceleration/rebound | Showed `+12.9%` Apr surge, `-13.0%` Jun rebound, and wide lockdown `±1 Std` volatility |
| **Quarterly Bar & LPR Line Charts** | Aggregate monthly noise into standard fiscal quarters (`2019 Q2 – 2020 Q2`) | Proved `2020 Q2` broke 4 flat baseline quarters (`~19.5%` Urban, `~16.0%` Rural) |
| **Urban–Rural Gap Bar & Parity Scatter** | Test if Urban > Rural holds in every state via `y = x` parity line | Proved Urban > Rural in most states (`Jharkhand +10.7%`), while 4 states (`Odisha`, `Karnataka`, `Kerala`, `Telangana`) had `Rural > Urban` |
| **Post-Lockdown Recovery Dumbbell** | Compare `Lockdown Mean` vs. `Unlock Mean` to rank bounce-back speed | `Puducherry` & `Tamil Nadu` recovered `81%`, while `Haryana` recovered only `19%` |
| **K-Means Elbow + Cluster Scatter** | Unsupervised grouping of states by 4-phase performance | Discovered 3 clean state clusters (`Chronic High-Stress`, `Resilient`, `High-Shock Rebounders`) |
| **Actual vs. Predicted + RF Importance** | Quantify how much variance macro/regional features explain | `RandomForestRegressor` (`R2 = 0.50`, `MAE = 4.81%`) ranked `Employed_Millions` (`48.5%`) & `LPR` (`24.1%`) as top predictors |
| **ECDF Curves (`ecdfplot`)** | Compare exact cumulative percentiles across phases/areas without bin bias | Below `10%` threshold: `~66%` Pre-Lockdown vs. `~31%` Lockdown vs. `~60%` Unlock |
| **Mean vs. Volatility Matrix** | Separate chronic steady unemployment from crisis-volatile shocks | `Puducherry` (`Std ~24%`) = high shock volatility; `Haryana` (`Mean 27.5%, Std ~6.8%`) = chronic steady |
| **Hierarchical Ward Dendrogram** | Build a full similarity family-tree of all states without presetting `K` | Cutting at `Height = 5.5` confirms the exact 3 macro state clusters |
| **Regression Comparison + Residuals** | Benchmark linear vs. tree models and inspect prediction errors | **Gradient Boosting (`R2 = 0.566`, `MAE = 4.46%`)** & **Random Forest (`CV R2 = 0.373`)** beat Linear Regression |
| **Zone × Phase Dual Heatmaps** | Compare Unemployment & LPR side-by-side across all 5 Zones × 3 Phases | `East` (`26.05%`) & `South` (`21.79%`) spiked highest; `North` LPR dropped to `36.73%` |
| **2×5 Small-Multiples Trajectories** | Inspect individual 10-month curves for Top 5 Highest vs. Bottom 5 Lowest states | Contrasted flat plateaus (`Haryana`, `Tripura`) vs. sharp April–May mountains (`Jharkhand`, `Bihar`) |

---

### 4.7 Seasonal vs. Cyclical vs. Crisis Shock (YoY Analysis)

In time-series analysis, movements come from three forces:
1. **Seasonal Patterns:** Predictable calendar cycles repeating every year (e.g., monsoon farming vs. post-harvest/festive demand in `May–Dec 2019`).
2. **Structural Baseline:** Long-term regional differences (e.g., Haryana's consistently elevated rate).
3. **External Shocks (Black Swan Events):** Sudden non-seasonal disruptions like **Covid-19 lockdowns**.

By running a **Year-over-Year (YoY)** comparison on identical months (`May 2019` vs. `May 2020`, `June 2019` vs. `June 2020`), we remove calendar seasonality completely and isolate the pure Covid-19 shock (`8.87%` → `24.88%` in May).

---

### 4.8 Rolling Moving Averages, MoM Deltas, Quarterly Aggregation & Recovery Speed

1. **Rolling Moving Average (`rolling(window=3).mean()`):**  
   A **3-Month Moving Average** averages the current month with the prior 2 months. This filters out one-month noise and shows whether the underlying economic trend is flattening, rising, or falling. Adding a **`±1 Std Dev` shaded band** visualizes **cross-state dispersion**—when the band widens, inequality across states is growing.
2. **Month-over-Month (MoM) Change (`.diff()`):**  
   Computes $\text{Value}_t - \text{Value}_{t-1}$. While a line chart shows the *level* (`23.64%`), MoM bars show the *speed and direction of change* (`+12.9%` shock in April vs. `-13.0%` rebound in June).
3. **Quarterly Aggregation (`.to_period('Q')`):**  
   Macroeconomists evaluate policy in **3-month Quarters (`Q1: Jan–Mar`, `Q2: Apr–Jun`, `Q3: Jul–Sep`, `Q4: Oct–Dec`)**. Comparing `2019 Q2–2020 Q1` against `2020 Q2` proves the pandemic caused a sudden structural break rather than a gradual drift.
4. **Post-Lockdown Recovery Speed Formula:**  
   Measuring peak shock alone misses resilience. We compute:
   $$\text{Recovery Drop} = \text{Lockdown Mean (Mar–May)} - \text{Unlock Mean (Jun–Oct)}$$
   $$\text{Recovery Percentage} = \frac{\text{Recovery Drop}}{\text{Lockdown Mean (Mar–May)}} \times 100$$
   States with `81%+` recovery (e.g., Puducherry, Tamil Nadu, Karnataka) experienced **temporary shutdown shocks**, whereas states with `16%–19%` recovery (Haryana, J&K) face **deep structural unemployment**.

---

### 4.9 Unsupervised Machine Learning: K-Means State Clustering & Elbow Method

Instead of manually deciding thresholds, **K-Means Clustering** lets the data group India's states automatically:
1. **Why Feature Scaling (`StandardScaler`) Comes First:** K-Means uses Euclidean distance; scaling ensures `Mean_LPR` (`~40%`) and `Pre-Lockdown` (`~6%`) contribute fairly.
2. **How K-Means Works:** Places `K` cluster centers randomly, assigns each state to its nearest center, moves each center to the mean of its assigned states, and repeats until clusters stabilize.
3. **How to Choose `K` (Elbow Method & Inertia):** **Inertia** measures total squared distance from every state to its cluster center (lower = tighter clusters). Plotting Inertia for `K = 1..8` reveals a sharp bend ("elbow") at **`K = 3`**, splitting states cleanly into:
   - **Cluster 0 — Chronic High-Stress (`6` states):** `Delhi`, `Haryana`, `Himachal Pradesh`, `Jammu & Kashmir`, `Rajasthan`, `Tripura` (`Pre: 20.49%`, `Lockdown: 22.81%`, `Unlock: 17.92%`).
   - **Cluster 1 — Resilient / Moderate (`16` states):** `Meghalaya`, `Assam`, `Gujarat`, `Maharashtra`, `Karnataka`, etc. (`Pre: 5.77%`, `Lockdown: 12.62%`, `Unlock: 6.62%`).
   - **Cluster 2 — High-Shock Rebounders (`4` states):** `Bihar`, `Jharkhand`, `Puducherry`, `Tamil Nadu` (`Pre: 6.17%`, `Lockdown: 37.27%`, `Unlock: 9.74%`).

---

### 4.10 Predictive Feature-Impact Modeling (Random Forest Regressor, R² & MAE)

Unlike Task 1 (predicting *categories* = **Classification**), predicting a continuous percentage (`Unemployment_Rate`) is **Regression**.
- **One-Hot Encoding (`pd.get_dummies(..., drop_first=True)`):** Converts text categories (`Zone`, `Lockdown_Phase`) into binary `0/1` indicator columns so regression math can use them.
- **Evaluation Metrics:**
  - **$R^2$ Score (`0.500`):** Explains `50.0%` of the variance in unseen state-month unemployment rates using only macro/survey columns (the remaining `50%` comes from unobserved state-specific lockdown stringency and industry mix!).
  - **MAE — Mean Absolute Error (`4.81%`):** On average, predictions lie within `±4.81` percentage points of actual rates.
- **Feature Importance:** Ranks how strongly each variable reduced prediction error across 150 decision trees (`Employed_Millions: 48.5%`, `Labour_Participation_Rate: 24.1%`, `Lockdown_Phase: 11.4%`, `Month: 7.6%`, `Zone_North: 5.8%`).

---

### 4.11 Empirical CDF (ECDF), Skewness & Kurtosis Explained From Scratch

1. **Why ECDF Beats Histograms for Threshold Questions:**  
   A histogram groups data into arbitrary bins—changing `bins=15` to `bins=25` changes how the bars look. An **ECDF (Empirical Cumulative Distribution Function)** plots the exact proportion of observations $\le x$ for every value $x$. To answer *"What percentage of lockdown records stayed under 10% unemployment?"*, simply trace `x = 10` up to the curve (`~31%` vs. `~66%` Pre-Lockdown!).
2. **Skewness (`2.22–2.23` here):** Measures asymmetry. `0` means perfectly symmetric; positive skewness (`> +1`) means a long right tail caused by extreme crisis spikes.
3. **Kurtosis (`7.16–7.70` here):** Measures "tailedness" (how prone a distribution is to extreme outliers compared to a normal bell curve, which has excess kurtosis `0`). High kurtosis confirms rare but massive lockdown shocks (`50%–76%`).

---

### 4.12 State Stability vs. Volatility Matrix (Mean vs. Standard Deviation)

In finance and macroeconomics, **Mean** measures average level while **Standard Deviation ($\sigma$)** measures instability/volatility. Plotting them together reveals two completely different kinds of high-unemployment states:
- **High Mean + Low/Moderate Volatility (`Haryana`: Mean `27.48%`, Std `~6.8%`):** Consistently elevated unemployment every month—requires long-term job creation & structural reform.
- **Moderate Mean + Extreme Volatility (`Puducherry`: Mean `17.9%`, Std `~24%`; `Tamil Nadu`: Std `~15.5%`):** Normally healthy, but vulnerable to sudden shutdowns—requires emergency business-continuity insurance & rapid relief.

---

### 4.13 Hierarchical Clustering & Ward Linkage Dendrograms

Unlike K-Means (which requires specifying `K` beforehand), **Agglomerative Hierarchical Clustering** works bottom-up:
1. Start with each of the `26` states as its own single-item cluster.
2. Repeatedly merge the two closest clusters using **Ward Linkage** (which minimizes total within-cluster variance increase at every merge).
3. Draw the full merging history as an upside-down tree (**Dendrogram**), where the vertical Y-axis shows how far apart two clusters were when merged.
4. Drawing a horizontal cut line at **`Height = 5.5`** slices the tree into **3 clean macro families**, independently confirming our K-Means clusters!

---

### 4.14 Multi-Model Regression Comparison & Residual Diagnostics

To ensure our predictive analysis isn't tied to one lucky algorithm, we benchmark **4 distinct regressors**:
1. **Linear Regression:** Fits a single straight weighted equation across all features (`Test R2 = 0.421`, `MAE = 5.48%`).
2. **Decision Tree Regressor (`max_depth=4`):** Learns interpretable if-else rules (`Test R2 = 0.386`, `MAE = 5.77%`).
3. **Random Forest Regressor (Bagging, 150 trees):** Averages 150 randomized trees (`Test R2 = 0.500`, **`CV R2 = 0.373`**).
4. **Gradient Boosting Regressor (Sequential Boosting, 120 trees):** Trains each new tree to correct the mistakes of previous trees, achieving the lowest test error (**`Test R2 = 0.566`**, **`Test MAE = 4.46%`**, **`Test RMSE = 6.39%`**).

- **MAE vs. RMSE:** **MAE** averages absolute errors equally; **RMSE** squares errors before averaging, penalizing big mistakes (like missing a `45%` lockdown spike) much more heavily.
- **Why Shuffled `KFold` Matters on State-Sorted Data:** Because `df_2020` is sorted alphabetically by state, unshuffled 5-Fold CV accidentally holds out entire unseen high-stress states (like Haryana/Tripura) in one fold. Using `KFold(n_splits=5, shuffle=True, random_state=42)` gives an unbiased out-of-sample CV benchmark.
- **Residual Plot (`Actual - Predicted`):** Ideally scatters randomly around the `0` dashed line—any large positive dots highlight extreme localized lockdown anomalies not captured by macro survey columns alone.

---

## 💻 Step-by-Step Code Walkthrough (Notebook Guide)

Below is the exact human-typed Python workflow implemented inside [`Unemployment_Analysis.ipynb`](./Unemployment_Analysis.ipynb), explained line by line:

<details>
<summary><b>Click to expand Step 1 & 2: Loading, Stripping Spaces, Fixing Swapped Lat/Lon & Feature Engineering</b></summary>

```python
# Load both CSV files
df_area = pd.read_csv("Unemployment in India.csv")
df_2020 = pd.read_csv("Unemployment_Rate_upto_11_2020.csv")

# Strip hidden leading spaces from column headers and drop 28 NaN rows in df_area
df_area.columns = df_area.columns.str.strip()
df_area = df_area.dropna().reset_index(drop=True)

# Clean df_2020 headers, rename duplicate 'Region.1' -> 'Zone', and fix swapped coordinates
df_2020.columns = df_2020.columns.str.strip()
df_2020 = df_2020.rename(columns={
    'Region': 'State',
    'Estimated Unemployment Rate (%)': 'Unemployment_Rate',
    'Estimated Employed': 'Employed',
    'Estimated Labour Participation Rate (%)': 'Labour_Participation_Rate',
    'Region.1': 'Zone',
    'longitude': 'Latitude',
    'latitude': 'Longitude'
})

# Parse datetime and engineer Year, Month, Quarter & Employed_Millions
df_2020['Date'] = pd.to_datetime(df_2020['Date'].str.strip(), dayfirst=True)
df_2020['Month_Name'] = df_2020['Date'].dt.strftime('%b')
df_2020['Employed_Millions'] = df_2020['Employed'] / 1e6
```
- **Why:** Fixes real CSV bugs upfront so every downstream groupby, time-series line, and geospatial map works cleanly without silent errors.

</details>

<details>
<summary><b>Click to expand Step 3.1 – 3.5: Distributions, National Timeline, Rural vs Urban, Triad & Welch's t-test</b></summary>

```python
# Welch's t-test comparing Pre-Covid vs Covid Period
pre_covid = df_area[df_area['Date'] < '2020-03-01']['Unemployment_Rate']
during_covid = df_area[df_area['Date'] >= '2020-03-01']['Unemployment_Rate']
t_stat, p_val = stats.ttest_ind(during_covid, pre_covid, equal_var=False)

# Pivot table for Dumbbell Chart (Pre-Lockdown vs Lockdown Shock)
phase_pivot = df_2020.pivot_table(
    index='State', columns='Lockdown_Phase', values='Unemployment_Rate', aggfunc='mean'
).dropna()
phase_pivot['Shock_Increase'] = phase_pivot['2. Lockdown Shock (Mar–May)'] - phase_pivot['1. Pre-Lockdown (Jan–Feb)']
```
- **Line-by-Line:** `equal_var=False` runs Welch's t-test safely on unequal sample sizes; `pivot_table` reshapes long monthly data into a wide state comparison matrix for plotting horizontal dumbbell connectors (`plt.hlines`).

</details>

<details>
<summary><b>Click to expand Step 3.6 – 3.12: Rankings, Zones, Heatmap, YoY Seasonality, Geospatial Map & Policy Quadrant</b></summary>

```python
# State x Month Heatmap (chronological column sorting)
heatmap_data = df_2020.pivot_table(index='State', columns='Month_Name', values='Unemployment_Rate', aggfunc='mean')
heatmap_data = heatmap_data[['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct']]

# Geospatial Bubble Map using fixed Longitude (X) & Latitude (Y)
plt.scatter(geo_df['Longitude'], geo_df['Latitude'],
            s=geo_df['Mean_Unemp'] * 38, c=geo_df['Peak_Unemp'], cmap='YlOrRd')

# 4-Quadrant Policy Matrix split at national medians
x_med = quad_df['1. Pre-Lockdown (Jan–Feb)'].median()
y_med = quad_df['2. Lockdown Shock (Mar–May)'].median()
```
- **Line-by-Line:** Ordering months chronologically prevents alphabetical sorting (`Apr, Aug, Feb...`); multiplying `Mean_Unemp * 38` scales scatter bubble areas cleanly; splitting at medians (`6.21%` and `14.87%`) classifies states objectively into 4 policy quadrants.

</details>

<details>
<summary><b>Click to expand Step 3.13 – 3.18: Rolling Trends, Recovery Speed, K-Means Clustering & RF Regression</b></summary>

```python
# 1. Rolling 3-Month Mean & Month-over-Month (MoM) Change
monthly_stats = df_area.groupby('Date')['Unemployment_Rate'].agg(['mean', 'std']).reset_index()
monthly_stats['Rolling_3M'] = monthly_stats['mean'].rolling(window=3, min_periods=1).mean()
monthly_stats['MoM_Change'] = monthly_stats['mean'].diff()

# 2. Post-Lockdown Recovery Speed (%)
rec_df['Recovery_Drop'] = rec_df['2. Lockdown Shock (Mar–May)'] - rec_df['3. Unlock Recovery (Jun–Oct)']
rec_df['Recovery_Pct'] = (rec_df['Recovery_Drop'] / rec_df['2. Lockdown Shock (Mar–May)']) * 100

# 3. K-Means Clustering of States (K=3 after Elbow Method)
X_clust = StandardScaler().fit_transform(cluster_df[cluster_features])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_df['Cluster'] = kmeans.fit_predict(X_clust)

# 4. Random Forest Regressor for Feature Importance
X_reg = pd.get_dummies(model_df.drop(columns=['Unemployment_Rate']), drop_first=True)
X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
rf_reg = RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42)
rf_reg.fit(X_tr, y_tr)
```
- **Line-by-Line:** `rolling(window=3, min_periods=1)` computes 3-month smoothed trends without losing the first 2 months; `.diff()` computes MoM deltas; `StandardScaler()` + `KMeans(n_clusters=3)` clusters states fairly across equal-scale features; `pd.get_dummies(..., drop_first=True)` one-hot encodes `Zone` & `Lockdown_Phase` for regression feature importance.

</details>

<details>
<summary><b>Click to expand Step 3.19 – 3.24: ECDF, Volatility Matrix, Hierarchical Dendrogram, 4-Model Regression, Zone×Phase & Small Multiples</b></summary>

```python
# 1. ECDF Curves + Skewness & Kurtosis
sns.ecdfplot(data=df_2020, x='Unemployment_Rate', hue='Lockdown_Phase')
print(df_2020['Unemployment_Rate'].skew(), df_2020['Unemployment_Rate'].kurtosis())

# 2. Hierarchical Clustering Dendrogram (Ward Linkage)
linked = linkage(X_clust, method='ward')
dendrogram(linked, labels=list(cluster_df.index), color_threshold=5.5)

# 3. Multi-Model Regression Comparison with Shuffled 5-Fold CV
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for m_name, m_obj in reg_models.items():
    m_obj.fit(X_tr, y_tr)
    y_p = m_obj.predict(X_te)
    cv_r2 = cross_val_score(m_obj, X_reg, y_reg, cv=kf, scoring='r2').mean()

# 4. Zone x Phase Dual Heatmaps
zone_u_pivot = df_2020.pivot_table(index='Zone', columns='Lockdown_Phase', values='Unemployment_Rate', aggfunc='mean')
zone_lpr_pivot = df_2020.pivot_table(index='Zone', columns='Lockdown_Phase', values='Labour_Participation_Rate', aggfunc='mean')
```
- **Line-by-Line:** `linkage(X_clust, method='ward')` computes agglomerative distances; `KFold(shuffle=True)` prevents alphabetical state-order bias in cross-validation; `2×5` small-multiples subplots share Y-axes (`sharey=True`) so state curves can be compared on an identical scale.

</details>

---

## 📈 Key Findings & Statistical Results

All metrics below are **exact observed outputs** from executing [`Unemployment_Analysis.ipynb`](./Unemployment_Analysis.ipynb):

### 1. Overall Dataset & Covid-19 Surge Summary
| Metric | Pre-Covid (`May 2019–Feb 2020`) | Covid Period (`Mar–Jun 2020`) | Statistical Verdict |
| :--- | :---: | :---: | :--- |
| **Mean Unemployment (`df_area`)** | **`9.51%`** (`n = 536`) | **`17.77%`** (`n = 204`) | **`+8.26` percentage points** |
| **Welch's t-test** | — | — | `t = 7.5168`, **`p = 1.10 × 10⁻¹²`** *(Significant)* |
| **Peak Month (`df_area`)** | `9.96%` (`Feb 2020`) | **`24.88%`** (`May 2020`) | `Apr 2020` was `23.64%`; `Jun 2020` recovered to `11.90%` |
| **Total Employed (`df_area`)** | `403.01M` (`Feb 2020`) | **`269.45M`** (`Apr 2020`) | Recovered to `369.35M` by `Jun 2020` |
| **Mean LPR (`df_area`)** | `43.72%` (`Feb 2020`) | **`35.14%`** (`Apr 2020`) | Recovered to `40.55%` by `Jun 2020` |

### 2. Rural vs. Urban & Year-over-Year (YoY) Summary (`df_area`)
| Segment / Comparison | Mean Unemployment | Median | Max Spike | Mean LPR |
| :--- | :---: | :---: | :---: | :---: |
| **Rural India (`n = 359`)** | `10.32%` | `6.76%` | `74.51%` | `44.46%` |
| **Urban India (`n = 381`)** | **`13.17%`** | **`9.97%`** | **`76.74%`** | `40.90%` |
| **May YoY (`2019` vs. `2020`)** | `8.87%` → **`24.88%`** | — | — | **~2.8× pandemic jump** |
| **June YoY (`2019` vs. `2020`)** | `9.30%` → **`11.90%`** | — | — | `+2.60` percentage points |

### 3. Top & Bottom States + Zone Averages (`df_2020`, Jan–Oct 2020)

| Top 5 Highest Mean States (2020) | Mean % | Bottom 5 Lowest Mean States (2020) | Mean % | Zone Summary (Mean / Median / Peak) |
| :--- | :---: | :--- | :---: | :--- |
| **1. Haryana** | `27.48%` | **1. Meghalaya** | `3.87%` | **North:** `15.89%` / `15.50%` / `43.22%` |
| **2. Tripura** | `25.06%` | **2. Assam** | `4.86%` | **East:** `13.92%` / `10.45%` / `59.23%` |
| **3. Jharkhand** | `19.54%` | **3. Gujarat** | `6.38%` | **Northeast:** `10.95%` / `5.15%` / `41.23%` |
| **4. Bihar** | `19.47%` | **4. Odisha** | `6.46%` | **South:** `10.45%` / `6.04%` / `75.85%` |
| **5. Delhi** | `18.41%` | **5. Telangana** | `6.83%` | **West:** `8.24%` / `6.30%` / `21.98%` |

- **Biggest Lockdown Shocks (`Mar–May` minus `Jan–Feb`):** **Puducherry (`+43.91%`)**, **Tamil Nadu (`+27.97%`)**, **Jharkhand (`+26.95%`)**, and **Bihar (`+25.56%`)**.

### 4. Rolling Dynamics, Urban-Rural Gaps, Recovery Speed & ML Findings
- **MoM Shock & Bounce-Back:** `April 2020` jumped **`+12.9%`** in a single month, followed by a **`-13.0%`** rebound in `June 2020`.
- **State Urban–Rural Divergence:** Largest `Urban > Rural` gaps appeared in **Jharkhand (`+10.7%`)**, **Rajasthan (`+6.3%`)**, **Himachal Pradesh (`+6.1%`)**, and **Puducherry (`+5.5%`)**; only **4 states** had `Rural > Urban`: **Odisha (`-1.91%`)**, **Karnataka (`-1.10%`)**, **Kerala (`-0.43%`)**, and **Telangana (`-0.25%`)**.
- **Post-Lockdown Recovery Leaders vs. Sticky States:** **Puducherry (`81%` recovered, `-36.7 pts`)**, **Tamil Nadu (`81%`, `-24.0 pts`)**, **Karnataka (`81%`, `-14.4 pts`)**, and **Odisha (`86%`, `-13.8 pts`)** bounced back quickly; **Haryana (`19%`)**, **Jammu & Kashmir (`16%`)**, and **Himachal Pradesh (`1%`)** showed sticky elevated rates.
- **K-Means State Clusters (`K=3`):**
  - **Cluster 0 (Chronic High-Stress, 6 states):** `Pre 20.49%` → `Lockdown 22.81%` → `Unlock 17.92%` (`Delhi`, `Haryana`, `Himachal Pradesh`, `J&K`, `Rajasthan`, `Tripura`).
  - **Cluster 1 (Resilient / Moderate, 16 states):** `Pre 5.77%` → `Lockdown 12.62%` → `Unlock 6.62%`.
  - **Cluster 2 (High-Shock Rebounders, 4 states):** `Pre 6.17%` → `Lockdown 37.27%` → `Unlock 9.74%`, lowest `Mean LPR 37.71%` (`Bihar`, `Jharkhand`, `Puducherry`, `Tamil Nadu`).
- **Random Forest Regressor Feature Importance (`R² = 0.500`, `MAE = 4.81%`):** `Employed_Millions` (`48.5%`), `Labour_Participation_Rate` (`24.1%`), `Lockdown_Phase` (`11.4%`), `Month` (`7.6%`), and `Zone_North` (`5.8%`).

### 5. Multi-Model Regression Comparison, ECDF & Zone × Phase Summary

| Rank | Regression Model | Test R² | Test MAE (%) | Test RMSE (%) | Shuffled 5-Fold CV R² |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 🥇 | **Gradient Boosting Regressor** | **`0.566`** | **`4.463`** | **`6.390`** | `0.309` |
| 🥈 | **Random Forest Regressor** | `0.500` | `4.811` | `6.860` | **`0.373`** |
| 🥉 | **Linear Regression** | `0.421` | `5.480` | `7.378` | `0.233` |
| 4 | **Decision Tree Regressor** | `0.386` | `5.765` | `7.603` | `0.184` |

- **Distribution Shape (`Skewness / Kurtosis`):** `df_area` All (`2.22 / 7.47`), Rural (`2.22 / 7.16`), Urban (`2.23 / 7.70`), `df_2020` (`2.22 / 7.25`) — heavy upper-tail pandemic spikes.
- **Zone × Lockdown Phase Peaks:** `East` hit **`26.05%`** (`LPR 38.41%`), `South` hit **`21.79%`** (`LPR 37.81%`), `North` hit **`18.64%`** (`LPR 36.73%`), `Northeast` hit **`15.50%`** (`LPR 50.29%`), and `West` stayed lowest at **`11.83%`** (`LPR 38.64%`).

---

## 🏛️ Economic & Social Policy Recommendations

1. **Urban Employment Safety Nets & Migrant Protection:** Because Urban unemployment (`13.17%`) consistently exceeded Rural unemployment (`10.32%`) and surged harder during lockdown, governments should establish **urban public-works job guarantees**, emergency MSME payroll support, and portable social security for interstate migrant workers.
2. **Differentiated 4-Quadrant State Interventions:**
   - **Dual-Crisis States** *(Pre-Lockdown > `6.21%` and Lockdown > `14.87%`: Haryana, Bihar, Jharkhand, Delhi, Tripura, Rajasthan, UP, Himachal Pradesh, J&K)* require both immediate income relief and long-term industrial/skill diversification.
   - **Shock-Sensitive States** *(Low baseline, steep lockdown spike: Puducherry, Tamil Nadu, Karnataka, Odisha)* recover fastest with temporary credit bridges and safe supply-chain reopening.
3. **Monitor LPR Alongside Unemployment Rate:** April 2020 saw LPR fall from `43.72%` to `35.14%`. Tracking LPR ensures policymakers spot discouraged workers exiting the workforce instead of relying on headline unemployment alone.
4. **Counter-Cyclical Rural Buffers for Seasonal Dips:** Pre-Covid 2019 seasonality (`8.87%–9.90%`) highlights the importance of timely rural employment programs (e.g., MGNREGA) during agricultural off-seasons and reverse-migration waves.
5. **Zone-Level Early-Warning Dashboards:** Monthly state-and-area monitoring enables targeted fiscal relief in higher-baseline **North** and **East** zones before localized shocks compound.

---

## 📁 Project Structure & How to Run

```text
Task-2/
├── banner.png                              # Custom high-res README hero banner
├── Unemployment in India.csv               # Area-level dataset (May 2019 – Jun 2020)
├── Unemployment_Rate_upto_11_2020.csv      # 2020 State/Zone & Geo dataset (Jan – Oct 2020)
├── Unemployment_Analysis.ipynb             # Complete executed notebook with 24 visual panels
└── README.md                               # Textbook theory, code guide, results & policy insights
```

### Run Locally in 3 Steps

1. **Install required Python libraries:**
   ```bash
   pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
   ```
2. **Navigate to the `Task-2` directory:**
   ```bash
   cd "Task-2"
   ```
3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook Unemployment_Analysis.ipynb
   ```

---

<div align="center">

**CodeAlpha Data Science Internship — Module 1 (Task 2: Unemployment Analysis with Python)**  
*Clean real-world data engineering, rigorous statistical analysis, and policy-driven storytelling.*

</div>
