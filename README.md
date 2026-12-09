# Early Warning of Neighborhood Poverty Increases Using U.S. Census Data

DATA 3461: Machine Learning, Final Project (Fall 2026)
Team: Sirjana Yadav and Sadman Farib

## 1. The Problem

Growing up in a high-poverty neighborhood affects children's long-term outcomes, including college attendance and adult income (Chetty et al., 2016). But official poverty numbers only show that poverty rose **after** it has already happened. If a neighborhood's earlier characteristics can signal a future rise, planners and agencies could look at those places sooner.

**Research question:** Can a neighborhood's social, economic, housing and demographic characteristics from 2012–2016 predict whether its poverty rate will rise by **3 or more percentage points** by 2018–2022?

**How we set it up:**

- **Neighborhood:** each row is one **census tract**, a small area of about 4,000 people.
- **Inputs (features):** 441 characteristics from the 2012–2016 American Community Survey (ACS), such as income, employment, education, rent, home value, household size and age.
- **Output (target):** 1 if the tract's poverty rate rose by 3+ points from 2012–2016 to 2018–2022, otherwise 0. We use 3 points so that small changes, which are often just survey noise, are not counted as real increases.
- **Type of problem:** binary classification with **imbalanced classes**. Only 18.8% of tracts had an increase, so a model that always says "no increase" is about 81% accurate but finds nothing.

This is a test of whether a useful early-warning signal exists, not a tool for making decisions about specific places.

![](images/3point.png)

## 2. Data

All data are public and come from the U.S. Census Bureau.

| Data | Years | Used for |
|---|---|---|
| ACS 5-year Data Profiles DP02 (social), DP03 (economic), DP04 (housing), DP05 (demographic) | 2012–2016 | Model inputs |
| ACS 5-year Data Profile DP03, poverty rate only | 2018–2022 | Target only |
| 2020-to-2010 Census tract relationship file | — | Matching tracts across years |

**Final dataset:** 31,235 census tracts × 441 features.

The 2018–2022 data are used **only** to build the target, never as inputs. This keeps future information out of the model.

## 3. Method

### 3.1 Matching the same neighborhoods across years

Census tract boundaries were redrawn in 2020, so a tract in 2016 may not cover the same area in 2022. Using the Census relationship file, we kept only tracts whose land and water area stayed **exactly the same** (32,177 matches). This way, every comparison is about the same place.

### 3.2 Cleaning the data

We looked through the data first and fixed the problems we found:

- **Unreliable tracts:** we removed special land-use tracts (parks, airports, prisons) and tracts with fewer than 500 people. With so few residents, poverty can jump from 0% to 100%.
- **Census codes:** some cells held codes like `(X)` (not applicable) or `N` (not enough data). We turned these into missing values. Capped values such as `250,000+` were kept at their capped number.
- **One column per variable:** each ACS variable comes as a count (E) and a percentage (PE). We kept the percentage, so large and small tracts can be compared fairly, and the count for medians and averages.
- **Removed columns:** a copy of the starting poverty rate, 7 columns missing in more than 20% of tracts, and 3 exact duplicates.
- **Missing values:** filled with the training median, and features scaled, inside each model using **training data only**.

### 3.3 Splitting the data

Nearby tracts tend to change together. A random split would put near-copies of test tracts into training and make the scores look better than they really are. So we split by **county**, meaning no county appears in more than one set:

| Set | Tracts | Share | Counties | Tracts with an increase |
|---|---|---|---|---|
| Training | 19,779 | 63% | 1,670 | 18.8% |
| Validation | 6,811 | 22% | 358 | 18.1% |
| Test | 4,645 | 15% | 358 | 19.6% |

- **Training** is used to fit the models.
- **Validation** is used to compare models and choose the best one.
- **Test** is used only once, at the very end, to report the final result.

### 3.4 Measuring success

Because increases are rare, accuracy is misleading. Our main score is **average precision (AP)**, which measures how well a model ranks the real increases above the rest (Saito & Rehmsmeier, 2015). Random guessing gets an AP equal to the share of increases (about 0.18–0.20), and a perfect model gets 1.0. We also report:

- **Precision:** of the tracts the model flagged, how many really had an increase.
- **Recall:** of the tracts that really had an increase, how many the model flagged.
- **F1:** a balance of precision and recall.
- **ROC-AUC:** how well the model ranks tracts overall (0.5 = random).

### 3.5 Models

All models give extra weight to the rare "increase" class.

1. **Baseline:** always predicts "no increase."
2. **Logistic regression:** a simple model that combines features in a straight-line way.
3. **Random forest:** many decision trees that vote together.
4. **XGBoost:** small trees built one after another, each fixing earlier mistakes.
5. **Logistic regression + poverty spline:** logistic regression that can bend for the starting poverty rate, because our exploration showed a curved pattern.
6. **Ensemble:** the average of the XGBoost and spline logistic regression scores.

The model with the best validation AP was chosen. Its decision cutoff (the score needed to flag a tract) was set by the best validation F1. It was then retrained on training + validation data and tested once on the test counties.

## 4. Results

### 4.1 What we found in the data

![Share of tracts with a poverty increase by starting poverty rate](images/increase_by_starting_poverty.png)

**Figure 1.** Share of training tracts whose poverty rose by 3+ points, grouped by starting poverty rate.

Surprisingly, tracts that started with the **lowest** poverty were the **most** likely to see an increase (27%), and tracts with the highest poverty were the least likely (11%). This is called **regression to the mean**: unusually low or high numbers tend to move toward the average in the next measurement, partly because small-area estimates are noisy. The pattern is curved, not a straight line.

We also found that no single feature separates the two groups well. Even unemployment, income and education look almost the same for tracts with and without an increase. Any signal comes from many weak features working together.

### 4.2 Comparing models (validation counties)

![Training versus validation average precision](images/train_vs_validation_ap.png)

**Figure 2.** Training AP compared with validation AP for each model. A big gap means the model memorized the training data instead of learning patterns that carry over.

| Model | Training AP | Validation AP |
|---|---|---|
| Baseline (always "no increase") | 0.188 | 0.181 |
| Logistic regression, economic features only | 0.388 | 0.358 |
| Logistic regression, all features | 0.432 | 0.374 |
| Random forest, all features | 0.946 | 0.379 |
| Random forest, top 50 features | 0.835 | 0.386 |
| Logistic regression + poverty spline | 0.443 | 0.386 |
| XGBoost | 0.571 | 0.406 |
| **Ensemble (selected)** | **0.519** | **0.410** |

What this shows:

- **Every model beats the baseline**, so a real signal exists.
- **More data helped.** Adding the social, housing and demographic profiles improved logistic regression (0.358 to 0.374).
- **The random forest overfit.** It scored 0.946 on training but only 0.379 on validation. Keeping only its top 50 features helped a little (+0.007).
- **Limiting complexity helped.** XGBoost with small trees had a much smaller gap and a higher score (0.406).
- **Using what we learned helped.** Adding the poverty curve raised logistic regression from 0.374 to 0.386.
- **Combining helped most.** XGBoost and the spline model learn differently and make different mistakes, so averaging them gave the best score (0.410).

### 4.3 Final test results

The ensemble was tested once on the 4,645 test tracts, in counties it had never seen. A tract was flagged when its score was 0.50 or higher.

| | AP | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Random guessing | 0.196 | 0.500 | 0.196 | – | – | – |
| **Ensemble** | **0.406** | **0.734** | **0.336** | **0.669** | **0.448** | **0.676** |

| | Model flagged | Model did not flag |
|---|---|---|
| **Poverty rose 3+ points (910)** | 609 caught | 301 missed |
| **Poverty did not rise (3,735)** | 1,203 false alarms | 2,532 correct |

In simple terms:

- The model **caught 2 out of 3** tracts where poverty rose (609 of 910).
- About **1 in 3 of its alerts** were correct, compared with 1 in 5 by random guessing, so its alerts are about **1.7 times more precise than chance**.
- The test score (AP 0.406) matched the validation score (0.410), so the result holds up on new counties.

![Precision-recall curves on the test set](images/test_precision_recall.png)

**Figure 3.** Precision-recall curve on the test set. The x-axis is the share of real increases caught; the y-axis is the share of alerts that were correct. The model stays above random guessing (dashed line) at every level.

### 4.4 What the model learned

![Learned effect of starting poverty](images/learned_poverty_curve.png)

**Figure 4.** How the starting poverty rate changes the risk score in the spline model, with all other features held at typical values.

The risk score drops sharply between about 5% and 20% starting poverty, then levels off. This is the same regression-to-the-mean pattern from Figure 1, and a straight-line model cannot capture it. The score shows **relative risk**, not an exact probability.

### 4.5 Example tracts

- **Correctly flagged:** Tract 01039961800 (Alabama) went from 17.2% to 29.7% poverty (+12.5 points). Score 0.65, above the 0.50 cutoff.
- **Missed:** Tract 01039961600 (Alabama) went from 12.0% to 17.3% poverty (+5.3 points). Score 0.47, just under the cutoff. Many misses look like this: real but moderate increases that resemble the many tracts whose poverty stayed flat.

## 5. Conclusion

Earlier Census characteristics carry a **real but modest** signal about where neighborhood poverty will rise. The final model finds most of the neighborhoods where poverty later rose, but about two out of three of its alerts are false alarms. It works best as a **screening tool** that points people to places worth a closer look, not as a decision-maker on its own.

**Main lessons:**

- Understanding the data (the curved poverty pattern) helped more than making models more complex.
- Simpler, controlled models generalized better than the most flexible one.
- Much of the remaining error likely comes from survey noise that no model can predict.

## 6. Limitations

- **Noisy labels:** ACS tract estimates have large margins of error, so some measured increases are just sampling noise.
- **Coverage:** only tracts with unchanged boundaries are included (31,235 of 74,001), so fast-growing areas where tracts were split may be underrepresented. Connecticut is missing because its county codes changed.
- **COVID-19:** the 2018–2022 period includes the pandemic, which increased margins of error.
- **One split:** results come from one validation split and one test split. Nearby counties can share trends, so scores may be slightly optimistic.
- **Scores are not probabilities:** they rank tracts by risk but are not calibrated.

  
![](images/matrix.png)

**Next steps:** count only statistically significant increases, test on whole held-out states, bring back tracts with changed boundaries, calibrate the scores, and re-test on newer ACS data.

## 7. Repository Structure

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

## 8. How to Reproduce

### 8.1 Requirements

| Package | Minimum version |
|---|---|
| pandas | 2.0 |
| numpy | 1.24 |
| scikit-learn | 1.3 |
| xgboost | 2.0 |
| matplotlib | 3.7 |

Google Colab already includes all of these. To run locally instead:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib jupyter
```

### 8.2 Download the data

The five ACS files (about 1.2 GB) are too large for GitHub. Download them for free from [data.census.gov](https://data.census.gov):

1. Search for the table ID (for example, `DP02`).
2. Choose **ACS 5-Year Estimates Data Profiles** and the year.
3. Under **Geography**, choose **Census Tract > All Census Tracts within United States**.
4. Download as CSV and keep these file names:

| Table | Year | File name |
|---|---|---|
| DP02 | 2016 | `ACSDP5Y2016.DP02-Data.csv` |
| DP03 | 2016 | `ACSDP5Y2016.DP03-Data.csv` |
| DP04 | 2016 | `ACSDP5Y2016.DP04-Data.csv` |
| DP05 | 2016 | `ACSDP5Y2016.DP05-Data.csv` |
| DP03 | 2022 | `ACSDP5Y2022.DP03-Data.csv` |

The sixth file, `2010 rel.txt`, is already in the `data/` folder. It can also be downloaded from https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_natl.txt (the notebook accepts either name).

### 8.3 Run the notebook

1. Open `notebook/DATA3461_Codebook.ipynb` in Google Colab.
2. Upload all six files to the Colab **Files** panel (`/content`).
3. Click **Runtime > Run all**.

The notebook checks that all six files are present and stops with a clear message if one is missing. It then builds the dataset, explores it, trains and compares all models, and prints the final test results and example tracts.

**Reproducibility:** random seeds are fixed (42 for the test split and models, 43 for the validation split). Different package versions may change some scores slightly, at the third decimal place.

## 9. References

Chetty, R., Hendren, N., & Katz, L. F. (2016). The effects of exposure to better neighborhoods on children: New evidence from the Moving to Opportunity experiment. *American Economic Review, 106*(4), 855–902. https://doi.org/10.1257/aer.20150572

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), Article e0118432. https://doi.org/10.1371/journal.pone.0118432

U.S. Census Bureau. (2017). *American Community Survey 5-year estimates, 2012–2016: Data profiles DP02, DP03, DP04, and DP05* [Data set]. https://data.census.gov

U.S. Census Bureau. (2023). *American Community Survey 5-year estimates, 2018–2022: Data profile DP03* [Data set]. https://data.census.gov

Full references are in the report in the `report/` folder.
