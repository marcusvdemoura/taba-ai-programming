import os
import sqlite3
import urllib.request
import pandas as pand




# URL for the raw collisions CSV file (starting with collision_raw only for now)
collision_raw = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2024.csv"
vehicles_raw = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-vehicle-2024.csv"
# casualties_raw = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-casualty-2024.csv"

# Save the CSV and SQLite database in root folder
folder = os.path.dirname(__file__)
csv_path = os.path.join(folder, "collisions.csv")
vehicles_csv_path = os.path.join(folder, "vehicles.csv")
db_path = os.path.join(folder, "collisions.db")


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


# Connecting to SQLite. It will create the db file if don't exist
connection = sqlite3.connect(db_path)
cursor = connection.cursor()

# Creates collisions table
cursor.execute("DROP TABLE IF EXISTS collisions")
cursor.execute("""
    CREATE TABLE collisions (
        collision_index TEXT PRIMARY KEY,
        collision_ref_no TEXT,
        police_force INTEGER,
        collision_severity INTEGER,
        number_of_vehicles INTEGER,
        number_of_casualties INTEGER,
        date TEXT
    )
""")

# Creates vehicles table
cursor.execute("""
    CREATE TABLE vehicles (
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

# Reads the CSV and adds each row using a simple for loop. We're only mapping collision_index, collision_ref_no, police_force, 
# collision_severity, number_of_vehicles number_of_casualties
print("Loading data to SQLite...")
row_count = 0

collisions_dataframe = pand.read_csv(csv_path, dtype={"collision_index": str, "collision_ref_no": str})

for index, row in collisions_dataframe.iterrows():
    collision_index = row["collision_index"]
    collision_ref_no = row["collision_ref_no"]
    police_force = int(row["police_force"])
    collision_severity = int(row["collision_severity"])
    number_of_vehicles = int(row["number_of_vehicles"])
    number_of_casualties = int(row["number_of_casualties"])
    date = row["date"]

    cursor.execute(
        """
        INSERT INTO collisions (
            collision_index,
            collision_ref_no,
            police_force,
            collision_severity,
            number_of_vehicles,
            number_of_casualties,
            date
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            collision_index,
            collision_ref_no,
            police_force,
            collision_severity,
            number_of_vehicles,
            number_of_casualties,
            date,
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
        INSERT INTO vehicles (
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

# Save changes and close db
connection.commit()
connection.close()
