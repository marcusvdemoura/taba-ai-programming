# Road Collision Data Analysis 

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
python run.py
```

* Cleaned the missing and invalid values.
* Validated the data quality and primary keys.
* Aggregrated the vehicle and casualty records.
* Performed feature engineering.
* Stored the processed records within the analytical_table
* Created the data quality reccords.

## Output Files

These are the following files that were outputted within the Section 2 program.

The following files are stored within the **outputs/results** folder

| File                               | Description                        |
|------------------------------------|------------------------------------|
| collisions.db                      | Raw and processed datasets         |
| cleaned_road_collision_report.json | Data quality and validation report |
| cleaned_missing_values.csv         | Missing value summarisation        |


## Database Verfication

Open the collisions.db using PyChram.

Run the following query in order to confirm the processed records.

```bash
# This query will confirm the total amount of reccords within the analytical_table
SELECT COUNT(*) FROM analytical_table;
```

## What are the Limitations?

* The weather information can only be collected at limit maximum of 3,000 collision reccords.
* Some of the following missing values will remain even though applying data cleaning.
* **Important Note:** Close any created CSV files within Excel before rerunning the program or else you will get permission errors as presented in the terminal.

## Data Sources

* Department for Transport: https://www.gov.uk/government/statistical-data-sets/road-safety-open-data?utm_source

* Open-Metro Weather: https://open-meteo.com/en/docs/historical-weather-api


