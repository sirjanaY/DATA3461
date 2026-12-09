# Early Warning of Neighborhood Poverty Increases Using U.S. Census Data

DATA 3461: Machine Learning, Final Project (Fall 2026)
Team: Sirjana Yadav and Sadman Farib

## 1. Project Overview

Can a census tract's 2012–2016 characteristics predict whether its poverty rate rose by **at least 3 percentage points** by 2018–2022? This is a binary classification problem with an imbalanced target.

| | |
|---|---|
| **Data** | U.S. Census Bureau, American Community Survey (ACS) 5-year estimates |
| **Unit** | Census tract (about 4,000 residents) |
| **Observations** | 31,235 tracts with identical boundaries in both periods |
| **Features** | 441 variables from ACS Data Profiles DP02–DP05 (2012–2016) |
| **Target** | 1 if poverty rose by 3+ points (18.8% of tracts), else 0 |
| **Main metric** | Average precision (AP) |
| **Final model** | Ensemble of XGBoost and logistic regression with a spline on starting poverty |

![](images/3point.png)

## 2. Repository Structure

```
DATA3461/
├── README.md
├── notebook/
│   └── DATA3461_Codebook.ipynb              Full project: data preparation, exploration, modeling, results
├── data/
│   ├── 2010 rel.txt                         Census 2020-to-2010 tract relationship file
│   ├── ACS_2016_2022_Poverty_Target.xlsx    Matched tracts with 2016 and 2022 poverty rates and the target
│   └── model_data_clean.zip                 Cleaned modeling dataset (31,235 tracts, 441 features)
├── images/                                  Figures used in this README
├── presentation/
│   └── Data3461_Grp9.pptx                   Class presentation
└── report/                                  Final report (PDF)
```

The five ACS data files (about 1.2 GB) are too large for GitHub and are not included. Section 8 explains how to download them.

## 3. Requirements

| Package | Minimum version |
|---|---|
| pandas | 2.0 |
| numpy | 1.24 |
| scikit-learn | 1.3 |
| xgboost | 2.0 |
| matplotlib | 3.7 |

Google Colab already includes all of these. To run locally:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib jupyter
```

## 4. How to Run

1. Download the six input files (see Section 8):
   - `ACSDP5Y2016.DP02-Data.csv`, `ACSDP5Y2016.DP03-Data.csv`, `ACSDP5Y2016.DP04-Data.csv`, `ACSDP5Y2016.DP05-Data.csv`
   - `ACSDP5Y2022.DP03-Data.csv`
   - `2010 rel.txt` (already in the `data/` folder)
2. Open `notebook/DATA3461_Codebook.ipynb` in Google Colab.
3. Upload the six files to the Colab Files panel (`/content`).
4. Click **Runtime > Run all**.

The notebook checks that all six files are present before running and stops with a clear message if one is missing.

## 5. Method

1. **Tract matching:** kept only tracts with identical 2010 and 2020 boundaries, so each row compares the same place.
2. **Cleaning:** removed special land-use tracts and tracts under 500 people, turned Census codes such as `(X)` into missing values, kept one column per variable, and removed columns that were mostly missing or duplicated.
3. **No leakage:** 2018–2022 data are used only to build the target. Missing values are filled and features are scaled inside each model, using training data only.
4. **Split by county**, so no county appears in more than one set:
   - Training: 19,779 tracts (63%)
   - Validation: 6,811 tracts (22%)
   - Test: 4,645 tracts (15%)
5. **Models:** majority-class baseline, logistic regression, random forest, XGBoost, logistic regression with a poverty spline, and an ensemble (average of XGBoost and the spline model).
6. **Selection:** the model with the highest validation AP was chosen, refit on training + validation data, and tested once on the test counties.

![](images/matrix.png)

## 6. Results

### 6.1 Exploration

![Share of tracts with a poverty increase by starting poverty rate](images/increase_by_starting_poverty.png)

**Figure 1.** Tracts that started with the lowest poverty were the most likely to see a 3+ point increase (27%), and tracts with the highest poverty were the least likely (11%). This is consistent with regression to the mean.

### 6.2 Model comparison (validation)

![Training versus validation average precision](images/train_vs_validation_ap.png)

**Figure 2.** The random forest overfit (training AP 0.95, validation AP 0.38). XGBoost with shallow trees and logistic regression with a poverty spline generalized better, and their ensemble scored highest.

| Model | Validation AP |
|---|---|
| Majority baseline | 0.181 |
| Logistic regression (all features) | 0.374 |
| Random forest (all features) | 0.379 |
| Logistic regression + poverty spline | 0.386 |
| Random forest (top 50 features) | 0.386 |
| XGBoost | 0.406 |
| **Ensemble (selected)** | **0.410** |

### 6.3 Final test results

On 4,645 tracts in counties the model never saw:

| Model | AP | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Random guessing | 0.196 | 0.500 | – | – | – |
| **Ensemble** | **0.406** | **0.734** | **0.336** | **0.669** | **0.448** |

The model caught 609 of the 910 tracts where poverty rose (67%). About 1 in 3 of its alerts were correct, compared with 1 in 5 by chance.

![Precision-recall curves on the test set](images/test_precision_recall.png)

**Figure 3.** Precision-recall curve on the test set. The model stays above random guessing at every recall level.

### 6.4 What the model learned

![Learned effect of starting poverty](images/learned_poverty_curve.png)

**Figure 4.** The risk score drops sharply between about 5% and 20% starting poverty, then levels off. A straight-line model cannot capture this curve. Scores show relative risk, not exact probabilities.

## 7. Limitations

- ACS tract estimates have large margins of error, so some measured increases are sampling noise.
- Only tracts with unchanged boundaries are included (31,235 of 74,001), and Connecticut is missing.
- The 2018–2022 period includes COVID-19, which increased margins of error.
- Results come from a single validation split and a single test split.

## 8. Data Sources

All data are free and public from the U.S. Census Bureau.

- **ACS 5-year Data Profiles:** on [data.census.gov](https://data.census.gov), download tables DP02, DP03, DP04 and DP05 for 2016 (the 2012–2016 release), and DP03 for 2022 (the 2018–2022 release). Choose **Census Tract > All Census Tracts within United States** and download as CSV.
- **Tract relationship file:** https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_natl.txt (rename to `2010 rel.txt`, or keep the original name; the notebook accepts both).
