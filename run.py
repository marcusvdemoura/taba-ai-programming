import argparse
import json
import os
import sqlite3
import time
import urllib.request
from datetime import datetime
import pandas as pand
import requests
import warnings
warnings.filterwarnings("ignore")




# URL for the raw collisions CSV file (starting with collision_raw only for now)
collision_raw = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2024.csv"
vehicles_raw = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-vehicle-2024.csv"
casualties_raw = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-casualty-2024.csv"

# Save the CSV and SQLite database in root folder
folder = os.path.dirname(__file__)
csv_path = os.path.join(folder, "collisions.csv")
vehicles_csv_path = os.path.join(folder, "vehicles.csv")
casualties_csv_path = os.path.join(folder, "casualties.csv")
db_path = os.path.join(folder, "collisions.db")

output_folder = os.path.join(folder, "outputs")
os.makedirs(os.path.join(output_folder, "figures"), exist_ok=True)
os.makedirs(os.path.join(output_folder, "results"), exist_ok=True)


# Defining the data processing function for def data_gathering():

def data_gathering():

    # Download the CSV file
    print("Downloading raw collisions file")
    with urllib.request.urlopen(collision_raw) as response:
        csv_bytes = response.read()

    with open(csv_path, "wb") as file:
        file.write(csv_bytes)

    print("Saved CSV to file:", csv_path)

    # Download the vehicles CSV file
    print("Downloading raw vehicles file")
    with urllib.request.urlopen(vehicles_raw) as response:
        vehicles_bytes = response.read()

    with open(vehicles_csv_path, "wb") as file:
        file.write(vehicles_bytes)

    print("Saved CSV to file:", vehicles_csv_path)

    # Download the casualties CSV file
    print("Downloading raw casualties file")
    with urllib.request.urlopen(casualties_raw) as response:
        casualties_bytes = response.read()

    with open(casualties_csv_path, "wb") as file:
        file.write(casualties_bytes)

    print("Saved CSV to file:", casualties_csv_path)


    # Connecting to SQLite. It will create the db file if don't exist
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()

    # Creates collisions table
    cursor.execute("DROP TABLE IF EXISTS collisions")
    cursor.execute("""
        CREATE TABLE collisions (
            collision_index TEXT PRIMARY KEY,
            collision_ref_no TEXT,
            longitude REAL,
            latitude REAL,
            police_force INTEGER,
            collision_severity INTEGER,
            number_of_vehicles INTEGER,
            number_of_casualties INTEGER,
            date TEXT,
            day_of_week INTEGER,
            time TEXT,
            first_road_class INTEGER,
            road_type INTEGER,
            speed_limit INTEGER,
            light_conditions INTEGER,
            weather_conditions INTEGER,
            road_surface_conditions INTEGER,
            urban_or_rural_area INTEGER
        )
    """)

    # Creates vehicles table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS vehicles (
            collision_index TEXT,
            vehicle_reference INTEGER,
            vehicle_type INTEGER,
            vehicle_manoeuvre INTEGER,
            first_point_of_impact INTEGER,
            journey_purpose_of_driver INTEGER,
            sex_of_driver INTEGER,
            age_of_driver INTEGER,
            propulsion_code INTEGER,
            PRIMARY KEY (collision_index, vehicle_reference),
            FOREIGN KEY (collision_index) REFERENCES collisions(collision_index)
        )
    """)

    # Creates casualties table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS casualties (
            collision_index TEXT,
            vehicle_reference INTEGER,
            casualty_reference INTEGER,
            casualty_class INTEGER,
            casualty_type INTEGER,
            casualty_severity INTEGER,
            sex_of_casualty INTEGER,
            age_of_casualty INTEGER,
            car_passenger INTEGER,
            PRIMARY KEY (collision_index, vehicle_reference, casualty_reference),
            FOREIGN KEY (collision_index, vehicle_reference) REFERENCES vehicles(collision_index, vehicle_reference)
        )
    """)

    # Creates weather, analytical, and model_results tables
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS raw_weather (
            collision_index TEXT PRIMARY KEY,
            json_response TEXT,
            fetched_at TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS weather_enrichment (
            collision_index TEXT PRIMARY KEY,
            temperature_2m REAL,
            precipitation REAL,
            windspeed_10m REAL,
            weathercode INTEGER,
            fetch_date TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analytical_table (
            collision_index TEXT PRIMARY KEY,
            collision_severity INTEGER,
            speed_limit INTEGER,
            number_of_vehicles INTEGER,
            number_of_casualties INTEGER,
            hour INTEGER,
            day_of_week INTEGER,
            light_conditions INTEGER,
            weather_conditions INTEGER,
            road_surface_conditions INTEGER,
            road_type INTEGER,
            urban_or_rural_area INTEGER,
            first_road_class INTEGER,
            max_casualty_severity INTEGER,
            casualty_count INTEGER,
            pedestrian_flag INTEGER,
            mean_driver_age REAL,
            hgv_flag INTEGER,
            dominant_vehicle_type INTEGER,
            temperature_2m REAL,
            precipitation REAL,
            windspeed_10m REAL,
            weathercode INTEGER,
            hour_bucket TEXT,
            is_weekend INTEGER,
            season TEXT,
            road_class_simplified TEXT,
            is_urban INTEGER
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_results (
            model_name TEXT PRIMARY KEY,
            accuracy REAL,
            f1_weighted REAL,
            f1_fatal REAL,
            f1_serious REAL,
            f1_slight REAL,
            precision_weighted REAL,
            recall_weighted REAL,
            best_params TEXT,
            run_at TEXT
        )
    """)

    # Reads the CSV and adds each row using a simple for loop. We're only mapping collision_index, collision_ref_no, police_force,
    # collision_severity, number_of_vehicles number_of_casualties
    print("Loading data to SQLite...")
    row_count = 0

    collisions_dataframe = pand.read_csv(csv_path, dtype={"collision_index": str, "collision_ref_no": str})

    for index, row in collisions_dataframe.iterrows():
        collision_index = row["collision_index"]
        collision_ref_no = row["collision_ref_no"]
        longitude = None if pand.isna(row["longitude"]) else float(row["longitude"])
        latitude = None if pand.isna(row["latitude"]) else float(row["latitude"])
        police_force = int(row["police_force"])
        collision_severity = int(row["collision_severity"])
        number_of_vehicles = int(row["number_of_vehicles"])
        number_of_casualties = int(row["number_of_casualties"])
        date = row["date"]
        day_of_week = int(row["day_of_week"])
        collision_time = row["time"]
        first_road_class = int(row["first_road_class"])
        road_type = int(row["road_type"])
        speed_limit = int(row["speed_limit"])
        light_conditions = int(row["light_conditions"])
        weather_conditions = int(row["weather_conditions"])
        road_surface_conditions = int(row["road_surface_conditions"])
        urban_or_rural_area = int(row["urban_or_rural_area"])

        cursor.execute(
            """
            INSERT INTO collisions (
                collision_index,
                collision_ref_no,
                longitude,
                latitude,
                police_force,
                collision_severity,
                number_of_vehicles,
                number_of_casualties,
                date,
                day_of_week,
                time,
                first_road_class,
                road_type,
                speed_limit,
                light_conditions,
                weather_conditions,
                road_surface_conditions,
                urban_or_rural_area
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                collision_index,
                collision_ref_no,
                longitude,
                latitude,
                police_force,
                collision_severity,
                number_of_vehicles,
                number_of_casualties,
                date,
                day_of_week,
                collision_time,
                first_road_class,
                road_type,
                speed_limit,
                light_conditions,
                weather_conditions,
                road_surface_conditions,
                urban_or_rural_area,
            ),
        )
        row_count = row_count + 1

    print("Loading vehicles data to SQLite...")
    vehicles_row_count = 0

    vehicles_dataframe = pand.read_csv(vehicles_csv_path, dtype={"collision_index": str})

    for index, row in vehicles_dataframe.iterrows():
        collision_index = row["collision_index"]
        vehicle_reference = int(row["vehicle_reference"])
        vehicle_type = int(row["vehicle_type"])
        vehicle_manoeuvre = int(row["vehicle_manoeuvre"])
        first_point_of_impact = int(row["first_point_of_impact"])
        journey_purpose_of_driver = int(row["journey_purpose_of_driver"])
        sex_of_driver = int(row["sex_of_driver"])
        age_of_driver = int(row["age_of_driver"])
        propulsion_code = int(row["propulsion_code"])

        cursor.execute(
            """
            INSERT OR IGNORE INTO vehicles (
                collision_index,
                vehicle_reference,
                vehicle_type,
                vehicle_manoeuvre,
                first_point_of_impact,
                journey_purpose_of_driver,
                sex_of_driver,
                age_of_driver,
                propulsion_code
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                collision_index,
                vehicle_reference,
                vehicle_type,
                vehicle_manoeuvre,
                first_point_of_impact,
                journey_purpose_of_driver,
                sex_of_driver,
                age_of_driver,
                propulsion_code,
            ),
        )
        vehicles_row_count = vehicles_row_count + 1

    print("Loading casualties data to SQLite...")
    casualties_row_count = 0

    casualties_dataframe = pand.read_csv(casualties_csv_path, dtype={"collision_index": str})

    for index, row in casualties_dataframe.iterrows():
        collision_index = row["collision_index"]
        vehicle_reference = int(row["vehicle_reference"])
        casualty_reference = int(row["casualty_reference"])
        casualty_class = int(row["casualty_class"])
        casualty_type = int(row["casualty_type"])
        casualty_severity = int(row["casualty_severity"])
        sex_of_casualty = int(row["sex_of_casualty"])
        age_of_casualty = int(row["age_of_casualty"])
        car_passenger = int(row["car_passenger"])

        cursor.execute(
            """
            INSERT OR IGNORE INTO casualties (
                collision_index,
                vehicle_reference,
                casualty_reference,
                casualty_class,
                casualty_type,
                casualty_severity,
                sex_of_casualty,
                age_of_casualty,
                car_passenger
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                collision_index,
                vehicle_reference,
                casualty_reference,
                casualty_class,
                casualty_type,
                casualty_severity,
                sex_of_casualty,
                age_of_casualty,
                car_passenger,
            ),
        )
        casualties_row_count = casualties_row_count + 1

    # Save CSV inserts and verify row counts
    connection.commit()
    print(f"Rows inserted - collisions: {row_count:,}, vehicles: {vehicles_row_count:,}, casualties: {casualties_row_count:,}")
    assert row_count == 100927, f"Expected 100927 collisions, got {row_count}"
    assert vehicles_row_count == 183514, f"Expected 183514 vehicles, got {vehicles_row_count}"
    assert casualties_row_count == 128272, f"Expected 128272 casualties, got {casualties_row_count}"

    # Fetch historical weather data from Open-Meteo for a stratified sample of collisions
    collision_dataframe = pand.read_sql(
        """
        SELECT collision_index, latitude, longitude, date, collision_severity
        FROM collisions
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
        AND collision_severity IN (1, 2, 3)
        """,
        connection,
    )

    samples = []
    for severity in [1, 2, 3]:
        subset = collision_dataframe[collision_dataframe["collision_severity"] == severity]
        sample_size = min(1000, len(subset))
        samples.append(subset.sample(n=sample_size, random_state=42))

    sample_dataframe = pand.concat(samples).reset_index(drop=True)

    def parse_date(date_string):
        for date_format in ["%d/%m/%Y", "%Y-%m-%d"]:
            try:
                return pand.to_datetime(date_string, format=date_format).strftime("%Y-%m-%d")
            except Exception:
                pass
        return None

    sample_dataframe["api_date"] = sample_dataframe["date"].apply(parse_date)
    sample_dataframe = sample_dataframe.dropna(subset=["api_date"])

    weather_api_url = "https://archive-api.open-meteo.com/v1/archive"
    success_count = 0
    fail_count = 0

    for index, row in sample_dataframe.iterrows():
        collision_index = row["collision_index"]
        latitude = row["latitude"]
        longitude = row["longitude"]
        date_string = row["api_date"]

        existing_weather = cursor.execute(
            "SELECT collision_index FROM raw_weather WHERE collision_index = ?",
            (collision_index,),
        ).fetchone()
        if existing_weather is not None:
            success_count = success_count + 1
            continue

        parameters = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": date_string,
            "end_date": date_string,
            "hourly": "temperature_2m,precipitation,windspeed_10m,weathercode",
            "timezone": "Europe/London",
        }

        for attempt in range(3):
            try:
                response = requests.get(weather_api_url, params=parameters, timeout=10)
                if response.status_code == 200:
                    json_data = response.json()
                    json_string = json.dumps(json_data)
                    fetched_at = datetime.now().isoformat()

                    cursor.execute(
                        "INSERT OR REPLACE INTO raw_weather VALUES (?, ?, ?)",
                        (collision_index, json_string, fetched_at),
                    )

                    hourly = json_data.get("hourly", {})
                    temperature_list = hourly.get("temperature_2m", [None] * 24)
                    precipitation_list = hourly.get("precipitation", [None] * 24)
                    windspeed_list = hourly.get("windspeed_10m", [None] * 24)
                    weathercode_list = hourly.get("weathercode", [None] * 24)

                    temperature = temperature_list[12] if len(temperature_list) > 12 else None
                    precipitation = precipitation_list[12] if len(precipitation_list) > 12 else None
                    windspeed = windspeed_list[12] if len(windspeed_list) > 12 else None
                    weathercode = weathercode_list[12] if len(weathercode_list) > 12 else None

                    cursor.execute(
                        """
                        INSERT OR REPLACE INTO weather_enrichment
                        (collision_index, temperature_2m, precipitation,
                         windspeed_10m, weathercode, fetch_date)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (collision_index, temperature, precipitation, windspeed, weathercode, date_string),
                    )
                    connection.commit()
                    success_count = success_count + 1
                    break
                else:
                    time.sleep(1)
                    if attempt == 2:
                        fail_count = fail_count + 1
            except Exception:
                time.sleep(1)
                if attempt == 2:
                    fail_count = fail_count + 1

        total_processed = success_count + fail_count
        if total_processed % 100 == 0 and total_processed > 0:
            print(f"Progress: {total_processed}/{len(sample_dataframe)} | Success: {success_count} | Failed: {fail_count}")

    print(f"API fetch complete. Success: {success_count} | Failed: {fail_count}")

    enrichment_count = cursor.execute("SELECT COUNT(*) FROM weather_enrichment").fetchone()[0]
    assert enrichment_count >= 2800, f"Expected at least 2800 enriched records, got {enrichment_count}"

    # Save changes and close db
    connection.commit()
    connection.close()

# ===========================================================================================================================

# SECTION 2 : Data Processing (Cleaning), Integration, Feature Engineering and Validation

# ===========================================================================================================================

# Importing the important libraries as follows:

import os
import sqlite3
import json
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# Creating a folder file, database file and output file path and defining it
# This will allow access from the existing database for collisions.db from Section 1

folder_file_path = os.path.dirname(os.path.abspath(__file__))

database_file_path = os.path.join(folder_file_path, "collisions.db")

output_file_path = os.path.join(folder_file_path, "outputs", "results")

# Defining the data processing function for def processing_data():
# Checking to see if the databases exists within the file
# Creates a dictionary for the recorded data based on the quality information
# Will create a connection towards SQLite

def processing_data():
    if not os.path.isfile(database_file_path):
        raise FileNotFoundError(f"Database file not found at {database_file_path}")

    os.makedirs(output_file_path, exist_ok=True)

    get_auditing = {}

    with sqlite3.connect(database_file_path) as connection:

    # ========================================================================================
    # Part 1: Loading the raw tables and getting an overview towards the data as follows:
    # ========================================================================================

        # Loading the four database tables and converting them into Pandas DataFrames

        getting_frames = {accidents_table: pd.read_sql_query(f'SELECT * from {accidents_table}', connection) for
                          accidents_table in
                          ['collisions', 'vehicles', 'casualties', 'raw_weather']}

        collisions, vehicles, casualties, raw_weather = (getting_frames[accidents_table] for accidents_table in
                                                         getting_frames)

        # Defining the primary keys in order to identify the unique records within the database

        main_keys = [['collision_index'], ['collision_index', 'vehicle_reference'],
                     ['collision_index', 'vehicle_reference', 'casualty_reference'], ['collision_index']]

        # Performing the data quality for the auditing
        # This will examine the number of records within the missing values, duplicate keys and values that are coded as -1

        for (getting_names, raw_road_traffic_accidents_df), main_key in zip(getting_frames.items(), main_keys):
            get_auditing[getting_names] = {'raw_rows': len(raw_road_traffic_accidents_df),
                                           'nulls': raw_road_traffic_accidents_df.isna().sum().to_dict(),
                                           'duplicate_keys': int(
                                               raw_road_traffic_accidents_df.duplicated(main_key).sum()),
                                           'minus_one': {
                                               column_name: int(raw_road_traffic_accidents_df[column_name].eq(-1).sum())
                                               for column_name in
                                               raw_road_traffic_accidents_df.select_dtypes('number')}}

            if raw_road_traffic_accidents_df.duplicated(main_key).any() or raw_road_traffic_accidents_df[
                main_key].isna().any().any():
                raise ValueError(f'Invalid keys within {getting_names}')


        # ==============================================================================================================
        # Part 2: Cleaning the following missing negative values and keeping the categorical data within the dataset
        # ==============================================================================================================

        # Replacing the missing negative values
        # This will convert the numerical values displayed as -1 within the missing values such as 'NaN'

        for raw_road_traffic_accidents_df in (collisions, vehicles, casualties):

            numerical_columns = raw_road_traffic_accidents_df.select_dtypes('number').columns
            raw_road_traffic_accidents_df[numerical_columns] = raw_road_traffic_accidents_df[numerical_columns].replace(
                -1, float('nan'))

            # Cleaning the data and time columns
            # This will standardises the date format and removes the hour based on each collision

        collisions['parsed_date'] = pd.to_datetime(collisions['date'], format="%d/%m/%Y", errors="coerce")
        collisions['parsed_date'] = collisions['parsed_date'].fillna(
            pd.to_datetime(collisions['date'], format="%Y-%m-%d", errors="coerce"))

        getting_times = pd.to_datetime(collisions['time'], format="%H:%M", errors="coerce")

        collisions['hour'] = getting_times.dt.hour

        # Validating the collision records for collision
        # This will remove the records within the invalid severity codes and invalid dates

        get_auditing['invalid_dates'] = int(collisions.parsed_date.isna().sum())
        get_auditing['invalid_times'] = int(getting_times.isna().sum())

        find_valid = collisions.collision_severity.isin([1, 2, 3]) & collisions.parsed_date.notna()

        get_auditing['rejected_collisions'] = int((~find_valid).sum())

        collisions = collisions.loc[find_valid].copy()

        # Speed limit validation — only standard UK speed limits are valid
        # Other values indicate data entry errors and are set to NaN

        valid_speed_limits = [20, 30, 40, 50, 60, 70]
        if 'speed_limit' in collisions.columns:
            invalid_speed_count = (~collisions['speed_limit'].isin(valid_speed_limits) &
                                   collisions['speed_limit'].notna()).sum()
            collisions['speed_limit'] = collisions['speed_limit'].where(
                collisions['speed_limit'].isin(valid_speed_limits))
            get_auditing['invalid_speed_limits'] = int(invalid_speed_count)

        # Age clipping — domain-appropriate ranges
        # UK minimum driving age is 16; values outside range indicate data entry errors.
        # Clipped rather than dropped to retain the collision record.

        if 'age_of_driver' in vehicles.columns:
            vehicles['age_of_driver'] = vehicles['age_of_driver'].clip(lower=16, upper=100)

        if 'age_of_casualty' in casualties.columns:
            casualties['age_of_casualty'] = casualties['age_of_casualty'].clip(lower=0, upper=100)

        # Drop columns with more than 50% missing values
        # Imputing heavily missing columns introduces more noise than signal.

        high_missing_threshold = 0.50
        dropped_columns = []
        for cleaning_df, cleaning_name in [(collisions, 'collisions'),
                                           (vehicles, 'vehicles'),
                                           (casualties, 'casualties')]:
            high_missing = cleaning_df.columns[cleaning_df.isnull().mean() > high_missing_threshold].tolist()
            if high_missing:
                cleaning_df.drop(columns=high_missing, inplace=True)
                dropped_columns.extend(high_missing)
                print(f"Dropped from {cleaning_name} (>50% missing): {high_missing}")
        get_auditing['dropped_high_missing_columns'] = dropped_columns


    # =====================================================================================================
    # Part 3: Aggregate and integrate the data independently in order to prevent multiple row multiplication
    # =====================================================================================================

    # Identifying the orphan records
    # Based on the orphan records it does not have a corresponding parent record in another table

    get_auditing['vehicles_orphans'] = int((~vehicles.collision_index.isin(collisions.collision_index)).sum())

    get_auditing['casualty_orphans'] = int((~casualties.collision_index.isin(collisions.collision_index)).sum())

    get_auditing['casualties_without_vechicle'] = int((~pd.MultiIndex.from_frame(
        casualties[['collision_index', 'vehicle_reference']]).isin(
        pd.MultiIndex.from_frame(vehicles[['collision_index', 'vehicle_reference']]))).sum())

    # Filtering the vehicles and the casualty records
    # Retains vehicles and casualties that are related with the valid collision records

    vehicles = vehicles[vehicles.collision_index.isin(collisions.collision_index)].copy()

    casualties = casualties[casualties.collision_index.isin(collisions.collision_index)].copy()

    # Creating the HGV and pedestrian indicators
    # Based on the HGV codes this is just a guide to identify more easily

    vehicles['hgv'] = vehicles.vehicle_type.isin([20, 21, 98]).astype(float).where(vehicles.vehicle_type.notna())

    casualties['pedestrian'] = casualties.casualty_class.eq(3).astype(float).where(casualties.casualty_class.notna())

    # Creating a function for calculating the mode
    # This will return the most frequent that is the vehicle occurring type. If there are no values then returns to None.

    def mode_section(series):

        mode_values = series.mode()
        return mode_values.iloc[0] if len(mode_values) else None

    # Aggregate the vehicle data
    # This will summarise the multiple vehicles that are into one record per collision

    vehicle_summary = vehicles.groupby('collision_index').agg(mean_driver_age=('age_of_driver', 'mean'),
                                                              hgv_flag=('hgv', 'max'),
                                                              dominant_vehicle_type=('vehicle_type', mode_section),
                                                              vehicle_count=('vehicle_reference', 'size')).reset_index()

    # Based on the severity is set to 1 which is fatal, 3 is okay and the minimum mean that it is the most severe.

    # Aggregate the casualty data
    # Since the column is max_causalty_severity the min function is utilised due to the severity of the code 1 that is
    # presented as the most severe outcome

    casualty_summary = casualties.groupby('collision_index').agg(max_casualty_severity=('casualty_severity', 'min'),
                                                                 casualty_count=('casualty_reference', 'size'),

                                                                 pedestrian_flag=('pedestrian', 'max')).reset_index()

    # Merging the datasets as follows:

    intergrated_analtyical_table = collisions.merge(vehicle_summary, on=['collision_index'], how='left',
                                                    validate='one_to_one').merge(casualty_summary,
                                                                                 on=['collision_index'], how='left',
                                                                                 validate='one_to_one')


    # Validating the vehicle and casualty counts
    # This will prevent row multiplications and identifies any inconsistencies that are between the aggregated and original counts

    get_auditing['vehicle_count_mismatches'] = int(
        intergrated_analtyical_table.vehicle_count.ne(intergrated_analtyical_table.number_of_vehicles).sum())

    get_auditing['casualty_count_mismatches'] = int(
        intergrated_analtyical_table.casualty_count.ne(intergrated_analtyical_table.number_of_casualties).sum())


    # ==============================================================================================================================================
    # Part 4: Weather Data - Parsing the following stored JSON and matching the collision local hour and not a fixed noon reading within the data
    # ==============================================================================================================================================

    # Weather Data Integration
    # Preparing the weather lookup
    # Creates the lookup dictionary that holds the date and hour of each collision

    find_lookup = intergrated_analtyical_table.set_index('collision_index')[['parsed_date', 'hour']].to_dict('index')

    weather_columns = ['temperature_2m', 'precipitation', 'windspeed_10m', 'weathercode']

    gather_rows = []

    get_failures = 0

    # Extracting the hourly weather information
    # This will extract the weather information that corresponds towards the actual collision hour instead of utilising the fixed reading

    for gather_row in raw_weather.itertuples(index=False):

        try:
            gather_information = find_lookup[gather_row.collision_index]
            gather_time_stamp = gather_information['parsed_date'].strftime(
                '%Y-%m-%d') + f"T{int(gather_information['hour']):02d}:00"

            gather_hourly = json.loads(gather_row.json_response)['hourly']


            # The ambiguous data is repeated based on the local hours that are not resolved based on the source of the data

            if gather_hourly['time'].count(gather_time_stamp) != 1:
                raise ValueError("There is missing or ambiguous hour within the data")

            get_hour_index = gather_hourly['time'].index(gather_time_stamp)

            gather_rows.append({'collision_index': gather_row.collision_index,
                                **{column_name: gather_hourly[column_name][get_hour_index] for column_name in
                                   weather_columns}})

        except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError):

            get_failures += 1

    # Cleaned and merged the weather data as follows:

    weather_df = pd.DataFrame(gather_rows, columns=['collision_index'] + weather_columns)

    for column_name in weather_columns:
        weather_df[column_name] = pd.to_numeric(weather_df[column_name], errors='coerce')

    for column_name in ['precipitation', 'windspeed_10m']:
        weather_df[column_name] = weather_df[column_name].where(weather_df[column_name].ge(0))

    get_auditing['weather_parse_failures'] = get_failures

    intergrated_analtyical_table = intergrated_analtyical_table.merge(weather_df, on=['collision_index'],
                                                                      how='left', validate='one_to_one')


    # =====================================================================================================================================================
    # Part 5: Feature Engineering - Constructing the deterministic features within the data, no further learned imputation or scaling within the dataset
    # =====================================================================================================================================================

    # Created the additional features as follows:
    # 1. Hour Bucket

    intergrated_analtyical_table['hour_bucket'] = pd.cut(intergrated_analtyical_table.hour, bins=[-1, 5, 11, 17, 23],
                                                         labels=['Night', 'Morning', 'Afternoon', 'Evening']).astype(
        object)

    # 1. Weekend Indicator
    # Saturday and Sunday are assigned to 1. The weekdays are assigned to 0.

    intergrated_analtyical_table['is_weekend'] = intergrated_analtyical_table.parsed_date.dt.dayofweek.ge(5).astype(int)

    # Seasons (Months of the Year)

    intergrated_analtyical_table['season'] = intergrated_analtyical_table.parsed_date.dt.month.map(
        {12: 'Winter', 1: 'Winter', 2: 'Winter', 3: 'Spring', 4: 'Spring', 5: 'Spring', 6: 'Summer', 7: 'Summer',
         8: 'Summer', 9: 'Autumn', 10: 'Autumn', 11: 'Autumn'})

    # Road Classification based in the UK

    intergrated_analtyical_table['road_class_simplified'] = intergrated_analtyical_table.first_road_class.map(
        {1: 'Motorway', 2: 'A(M)', 3: 'A', 4: 'B', 5: 'C', 6: 'Unclassified'})

    # Urban Indicator

    intergrated_analtyical_table['is_urban'] = intergrated_analtyical_table.urban_or_rural_area.map({1: 1, 2: 0})

    # The following features will create a meaningful additional variables as this can be utilised
    # towards data analysis and machine learning that will be applied in Section 3.

    # =====================================================================================================================================
    # Part 6: Data Validation - Matching the existing database schema that Marcus applied and validating the before writing into the data
    # =====================================================================================================================================

    # Matching and validating the database schema
    # This will ensure the processed dataset corresponds the existing SQLite database structure.

    gather_columns = [get_record[1] for get_record in
                      connection.execute('PRAGMA table_info(analytical_table)')]

    if not gather_columns:
        raise ValueError("There are no records in the table. Please run the Section 1 of the database setup first.")

    find_missing_columns = [
        column_name for column_name in gather_columns
        if column_name not in intergrated_analtyical_table.columns
    ]

    print("The following missing columns are:", find_missing_columns)

    get_result_df = intergrated_analtyical_table[gather_columns].copy()

    if len(get_result_df) != len(
            collisions) or get_result_df.collision_index.duplicated().any() or not get_result_df.collision_severity.isin(
        [1, 2, 3]).all():
        raise ValueError("Integrated analytical table validation has failed. Please try again.")

    # Saving the processed data and auditing reports as follows:
    # 1. Recording the final data quality information

    get_auditing['processed_rows'] = len(get_result_df)

    get_auditing['weather_complete_rows'] = int(get_result_df[weather_columns].notna().all(axis=1).sum())

    get_auditing['missing_processed'] = get_result_df.isna().sum().to_dict()

    get_auditing[
        'severity_counts'] = get_result_df.collision_severity.value_counts().sort_index().value_counts().sort_index().to_dict()

    # Keeping the existing database schema and primary key from Section 1. The following transaction rolls back on the error.

    # 2. Inserting the processed data into SQLite
    # This will replace the contents of the analytical_table and preventing deletion from the original raw tables

    find_values = get_result_df.astype(object).where(get_result_df.notna(), None)

    connection.execute('DELETE FROM analytical_table')

    connection.executemany(
        f"INSERT INTO analytical_table ({','.join(gather_columns)}) VALUES({','.join('?' for _ in gather_columns)})",
        find_values.itertuples(index=False))

    if connection.execute('SELECT COUNT(*) FROM analytical_table').fetchone()[0] != len(get_result_df):
        raise ValueError("The following stored rows count mismatch. Please try again.")

    connection.commit()

    print("The following cleaned data has been successfully completed to the database.")

    # 3. Generating the JSON auditing report

    with open(os.path.join(output_file_path, 'cleaned_road_collision_report.json'), 'w', encoding='utf-8') as file:
        json.dump(get_auditing, file, indent=2, default=int)

    os.makedirs(output_file_path, exist_ok=True)

    # 4. Generating the missing values with the CSV report

    missing_values_df = pd.DataFrame({
        'missing_count': get_result_df.isna().sum(),
        'missing_percent': get_result_df.isna().mean() * 100
    })

    missing_values_df.to_csv(
        os.path.join(output_file_path, 'cleaned_missing_values.csv'),
        index=True,
        encoding='utf-8'
    )

    # 5. Displaying the results as follows:

    print(json.dumps({column_name: find_values for column_name, find_values in get_auditing.items() if
                      column_name not in getting_frames and column_name != 'missing_processed'}, indent=2, default=int))

    print("The following intergrated_analtyical_table and quality reports have been saved.")

# ===================================================================
# Part 7: Executing the program for the road collision database
# ===================================================================

# Created the main execution block as follows:
# This will control the sections based on the program that will be executed
# This route requires a fresh database. The following routes will require a successful database validation

if __name__ == '__main__':

    get_parser = argparse.ArgumentParser(description='Road collision data pipeline.')

    get_parser.add_argument('--gathering', action='store_true',
                            help='Run Section 1 of the database setup first before processing; This requires a fresh clean database.')

    get_parser.add_argument('--processing', action='store_true',
                            help='Run Section 2: data cleaning, integration, feature engineering and validation.')

    get_parser.add_argument('--analyse', action='store_true',
                            help='Run Section 3: EDA visualisations, ML models and evaluation. Requires Section 2 to have been run first.')
    
    get_args = get_parser.parse_args()

    print("The current database location is:", database_file_path)

    print("This database already exists:", os.path.exists(database_file_path))

    if get_args.gathering:
        if os.path.exists(database_file_path):
            get_parser.error(
                "The following database already exists. Please back up and move it outside of the road_collision project before using --gathering.")
        data_gathering()
    elif get_args.processing:
        if not os.path.exists(database_file_path):
            get_parser.error(
                "Database not found. Run 'python run.py --gathering' first.")
        processing_data()
        print("Section 2 is completed successfully. The analytical_table is available for Section 3.")

    elif get_args.analyse:
        if not os.path.exists(database_file_path):
            get_parser.error(
                "Database not found. Run 'python run.py --gathering' then 'python run.py --processing' before using --analyse.")
        from analyse import analysis
        analysis()
        print("Section 3 complete. All figures and model results saved.")

    else:
        get_parser.print_help()




