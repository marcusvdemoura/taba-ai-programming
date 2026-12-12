# Road Collision Data Analysis 

## Team

| Name   | Student ID  | Section Responsibility |
|--------|-----------  |------------------------|
| Marcus | x26109824   | Section 1 — Data Acquisition and Database Design (`run.py --gathering`) |
| Sonia  | x26137216   | Section 2 — Data Cleaning, Integration and Feature Engineering (`run.py --processing`) |
| Smitha | x26131102   | Section 3 — EDA, Machine Learning and Evaluation (`run.py --analyse`) |

## Research Question

Can collision severity (Fatal, Serious, Slight) be reliably predicted from road, environmental,
vehicle and driver characteristics using 2024 UK road casualty data, and which factors
contribute most to fatal and serious outcomes?

## Overview of the project

The following project is based on the UK road traffic collisions data that is taken from 2024 by utilising Python, Pandas, SQLite and the Open-Metro Historical Weather API. The following objectives was to gather, clean, intergrate
and transform collision towards vehicle, causalty and weather data towards the analytical dataset that is applicable
for machine learning and collision severity collision.

## Instuctions: How to run
### Install the following required Python Package

```bash
cd /home/marcus/nci/programming_for_ai/assignments/taba2/taba-ai-programming

# Run the following commands if you don't have requests or pandas
python -m pip install requests

python -m pip install pandas requests # if you don't have pandas requests.
```

## Running the program

All three sections are run from a single entry point: `run.py`.
Run them in order. Each section depends on the previous one completing successfully.

### Section 1: Data Gathering

```bash
# Make sure the previous run's db isn't in the folder.
del collisions.db

# Then run this command only when there is no database displayed
python run.py --gathering
```

* Downloads the raw datasets.
* Generates the SQLite database and tables.
* Collects historical weather data.
* Stores and validates the raw records.

**Important Note:** Back up and move existing collisions.db before running Section 1.

### Section 2: Data Processing 

```bash
# This will only run for Section 2: Data Processing
python run.py --processing
```

* Cleaned the missing and invalid values.
* Validated the data quality and primary keys.
* Aggregrated the vehicle and casualty records.
* Performed feature engineering.
* Stored the processed records within the analytical_table
* Created the data quality reccords.

### Section 3: EDA, Machine Learning and Evaluation

```bash
python run.py --analyse
```

* Load `analytical_table` from `collisions.db`
* 9 visualisations saved to `outputs/figures/`:
  * Severity distribution
  * Collision frequency heatmap (hour × day of week)
  * Severity by speed limit
  * Severity by light conditions
  * Severity by road surface conditions
  * Severity by weather conditions (Open-Meteo sample)
  * Driver age KDE by severity
  * Top 20 feature importances (Random Forest)
  * ROC curves for all three models
* Train and evaluate three classifiers with `class_weight='balanced'`
  to handle class imbalance:
  * Logistic Regression (baseline)
  * Random Forest (GridSearchCV, 3-fold stratified CV)
  * Gradient Boosting (GridSearchCV, 3-fold stratified CV)
* Produce confusion matrices for all models
* Perform error analysis and subgroup analysis (urban/rural, speed limit)
* Save all metrics to `outputs/results/` as JSON
* Serialise trained models to `outputs/results/` as `.joblib` files
* Store final model comparison in `model_results` table in `collisions.db`

## Output Files

### Database

| File | Created by | Description |
|------|-----------|-------------|
| `collisions.db` | Section 1 | SQLite database with all 7 tables |

### Database Tables

| Table | Rows | Description |
|-------|------|-------------|
| `collisions` | 100,927 | Raw DfT collision records |
| `vehicles` | 183,514 | Raw DfT vehicle records |
| `casualties` | 128,272 | Raw DfT casualty records |
| `raw_weather` | up to 3,000 | Open-Meteo API JSON responses |
| `weather_enrichment` | up to 3,000 | Parsed weather fields |
| `analytical_table` | ~100,900 | Merged, cleaned and engineered ML input |
| `model_results` | 3 | One row per trained model |

These are the following files that were outputted within the Section 2 program.

The following files are stored within the **outputs/results** folder

| File                               | Description                        |
|------------------------------------|------------------------------------|
| collisions.db                      | Raw and processed datasets         |
| cleaned_road_collision_report.json | Data quality and validation report |
| cleaned_missing_values.csv         | Missing value summarisation        |

### Section 3 outputs (`outputs/figures/`)

| File | Description |
|------|-------------|
| `01_severity_distribution.png` | Severity class distribution |
| `02_hourday_heatmap.png` | Collision frequency by hour and day |
| `03_severity_by_speed.png` | Severity vs speed limit |
| `04_severity_by_light.png` | Severity vs light conditions |
| `05_severity_by_surface.png` | Severity vs road surface |
| `06_weather_vs_severity.png` | Weather conditions vs severity |
| `07_driver_age_severity.png` | Driver age KDE by severity |
| `08_feature_importance.png` | Random Forest top 20 features |
| `09_roc_curves.png` | ROC curves for all 3 models |
| `cm_logistic_regression.png` | Confusion matrix -- Logistic Regression |
| `cm_random_forest.png` | Confusion matrix -- Random Forest |
| `cm_gradient_boosting.png` | Confusion matrix -- Gradient Boosting |

### Section 3 outputs (`outputs/results/`)

| File | Description |
|------|-------------|
| `lr_metrics.json` | Logistic Regression evaluation metrics |
| `rf_metrics.json` | Random Forest evaluation metrics |
| `gb_metrics.json` | Gradient Boosting evaluation metrics |
| `model_lr.joblib` | Serialised Logistic Regression pipeline |
| `model_rf.joblib` | Serialised Random Forest pipeline |
| `model_gb.joblib` | Serialised Gradient Boosting pipeline |


## Database Verfication

Open the collisions.db using PyChram.

Run the following query in order to confirm the processed records.

```bash
# This query will confirm the total amount of reccords within the analytical_table
SELECT COUNT(*) FROM analytical_table;

# Confirm model results stored
SELECT model_name, accuracy, f1_weighted FROM model_results;

# Confirm raw tables loaded correctly
SELECT COUNT(*) FROM collisions;
SELECT COUNT(*) FROM vehicles;
SELECT COUNT(*) FROM casualties;
```

## What are the Limitations?

* The weather information can only be collected at limit maximum of 3,000 collision reccords.
* Some of the following missing values will remain even though applying data cleaning.
* **Important Note:** Close any created CSV files within Excel before rerunning the program or else you will get permission errors as presented in the terminal.

## Data Sources

* Department for Transport: https://www.gov.uk/government/statistical-data-sets/road-safety-open-data?utm_source

* Open-Metro Weather: https://open-meteo.com/en/docs/historical-weather-api


