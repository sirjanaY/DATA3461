# DATA3461

# Early Warning of Neighborhood Poverty Increases Using U.S. Census Data

DATA 3461: Machine Learning, Final Project (Fall 2026)
Team: Sirjana Yadav and Sadman Farib

## 1. Project Overview

This project asks whether a census tract's 2012–2016 social, economic, housing and demographic characteristics can predict whether its estimated poverty rate rose by **at least 3 percentage points** by 2018–2022. It is a binary classification problem with an imbalanced target.


Data source : U.S. Census Bureau, American Community Survey (ACS) 5-year estimates

Unit of analysis : Census tract (about 4,000 residents) 

Observations : 31,235 tracts with identical boundaries in both periods 

Features   : 441 variables from ACS Data Profiles DP02–DP05 (2012–2016) 

Target : 1 if the poverty rate rose by 3+ percentage points (18.8% of tracts), else 0 

Primary metric : Average precision

Final model | Soft-voting ensemble of XGBoost and logistic regression with a spline on starting poverty 


![](images/3point.png)

## 2. Repository Structure

```
DATA3461-Poverty-Early-Warning/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_merge_acs_and_build_target.ipynb   Raw Census files to merged features and target
│   ├── 02_data_cleaning.ipynb                Data inspection and cleaning
│   └── 03_modeling_final.ipynb               Modeling, model selection, final evaluation, demo
├── data/
│   ├── README.md                             Raw data download instructions
│   ├── ACS_2016_2022_Poverty_Target.xlsx     Target table (output of notebook 01)
│   └── model_data_clean.zip                  Cleaned modeling dataset (output of notebook 02)
├── images/                                   Figures used in this README
├── report/
│   └── DATA3461_Final_Report.pdf
└── presentation/
```

## 3. Requirements and Setup

**Environment:** Python 3.10 or later. The notebooks can run in Jupyter or Google Colab.

**Required packages:**

| Package | Minimum version |
|---|---|
| pandas | 2.0 |
| numpy | 1.24 |
| scikit-learn | 1.3 |
| xgboost | 2.0 |
| matplotlib | 3.7 |
| openpyxl | 3.1 |
| jupyter | any |

**Installation:**

```bash
git clone <repository-url>
cd DATA3461-Poverty-Early-Warning
pip install -r requirements.txt
```

Google Colab includes all required packages, so no installation is needed there.

## 4. How to Run

### 4.1 Reproduce the main results (recommended, about 8 minutes)

The cleaned dataset is included, so the final results can be reproduced without downloading the raw data.

1. Unzip `data/model_data_clean.zip` to get `model_data_clean.csv`.
2. Open `notebooks/03_modeling_final.ipynb`.
   - **Google Colab:** upload `model_data_clean.csv` to the Files panel (`/content`).
   - **Local Jupyter:** place `model_data_clean.csv` in the `notebooks/` folder and start Jupyter from that folder.
3. Run all cells in order.

The notebook produces all validation and test results, figures, and the tract-level demonstration reported below.

### 4.2 Full pipeline from raw data

| Step | Notebook | Input | Output |
|---|---|---|---|
| 1 | `01_merge_acs_and_build_target.ipynb` | Six raw Census files (see `data/README.md`) | `ACS_2016_All_Features.csv`, `ACS_2016_2022_Poverty_Target.xlsx` |
| 2 | `02_data_cleaning.ipynb` | Both outputs of step 1 | `model_data_clean.csv` |
| 3 | `03_modeling_final.ipynb` | `model_data_clean.csv` | All results and figures |

Notebook 01 is designed for Google Colab and reads its inputs from `/content`. Notebooks 02 and 03 read their inputs from their working directory. The raw files (about 1.2 GB) and the merged feature file (about 310 MB) exceed repository size limits and are not included; `data/README.md` gives download instructions.

## 5. Methodology

1. **Tract matching:** only tracts with identical 2010 and 2020 boundaries were kept, using the Census tract relationship file, so each comparison describes the same area.
2. **Data cleaning:**
   - removed special land-use tracts and tracts with fewer than 500 residents
   - converted Census annotation codes such as `(X)` to missing values
   - kept one column per variable (percentage or estimate)
   - removed columns missing in more than 20% of tracts and duplicate columns
3. **Leakage prevention:**
   - 2018–2022 values are used only to construct the target
   - imputation and scaling are fit inside each model pipeline on training data only
4. **Data split:** grouped by county with `GroupShuffleSplit` (seeds 42 and 43), so no county appears in more than one set.
   - Training: 19,779 tracts (63%)
   - Validation: 6,811 tracts (22%)
   - Test: 4,645 tracts (15%)
5. **Baseline:** a majority-class classifier (validation AP 0.181).
6. **Models compared:**
   - logistic regression (economic features only, and all features)
   - random forest (all features, economic features only, and top 50 features)
   - XGBoost
   - logistic regression with a spline on starting poverty
   - an ensemble of XGBoost and the spline logistic regression
     
![](images/matrix.png)

7. **Model selection:** the model with the highest validation AP was selected; the decision threshold was set by the best validation F1. The selected model was refit on training and validation data and evaluated on the test set once.

## 6. Results

### 6.1 Exploratory finding

![Share of tracts with a poverty increase by starting poverty rate](images/increase_by_starting_poverty.png)

**Figure 1.** Share of training tracts whose poverty rate rose by 3+ percentage points, by starting (2012–2016) poverty rate. Tracts with the lowest starting poverty were most likely to see an increase (27%), and tracts with the highest were least likely (11%). This is consistent with regression to the mean.

### 6.2 Model iteration and selection

![Training versus validation average precision](images/train_vs_validation_ap.png)

**Figure 2.** Training and validation average precision. The random forests overfit (training AP up to 0.95, validation AP about 0.38). Restricting the forest to its top 50 features changed validation AP by only +0.001. Shallow boosted trees and a spline for the curved effect of starting poverty generalized better, and their ensemble achieved the highest validation AP (0.409).

### 6.3 Final test performance

Test set: 4,645 tracts in counties not used for training or model selection.

| Model | AP | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Random guessing | 0.196 | 0.500 | – | – | – |
| Random forest, top 50 features | 0.362 | 0.697 | 0.316 | 0.612 | 0.416 |
| XGBoost | 0.398 | 0.727 | 0.337 | 0.645 | 0.443 |
| Logistic regression + poverty spline | 0.395 | 0.727 | 0.328 | 0.674 | 0.441 |
| **Ensemble (final model)** | **0.407** | **0.735** | **0.336** | **0.662** | **0.446** |

![Precision-recall curves on the test set](images/test_precision_recall.png)

**Figure 3.** Precision-recall curves on the test set. The ensemble outperforms the best original model at nearly every recall level, and both exceed random guessing.

The final model identified 602 of the 910 tracts where poverty increased (recall 66%), and 34% of its alerts were correct, compared with a 20% base rate.

### 6.4 Model interpretation

![Learned effect of starting poverty](images/learned_poverty_curve.png)

**Figure 4.** Learned effect of the starting poverty rate in the spline logistic regression, with other features held at their training medians. The risk score falls steeply between about 5% and 20% starting poverty and then flattens, a non-linear pattern that a standard linear model cannot represent. Scores indicate relative risk and are not calibrated probabilities.

## 7. Limitations

- ACS tract-level estimates have large margins of error, so some measured increases reflect sampling error.
- Only tracts with unchanged boundaries are included (31,235 of 74,001), and Connecticut is not represented.
- The 2018–2022 period includes the COVID-19 pandemic, which increased margins of error in affected estimates.
- Results are based on a single validation split and a single test split.

## 8. Reproducibility

- Random seeds are fixed: 42 for the test split and models, 43 for the validation split.
- Results were produced with Python 3.13, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, XGBoost 3.4.1, matplotlib 3.11.2 and openpyxl 3.1.5.
- Other package versions may change some scores at the third decimal place.

## 9. Data Source

- U.S. Census Bureau, American Community Survey 5-year estimates, Data Profiles DP02–DP05 (2012–2016) and DP03 (2018–2022): https://data.census.gov
- U.S. Census Bureau, 2020 Census tract to 2010 Census tract relationship file: https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_natl.txt

Census data are public. Full references are in `report/DATA3461_Final_Report.pdf`.
