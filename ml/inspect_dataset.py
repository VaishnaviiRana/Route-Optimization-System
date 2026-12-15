import pandas as pd

file_path = "data/real_world_dataset/GM_trips/world_main_India_precleaned.dta"

print("=" * 60)
print("       WAYFINDER - COMPLETE DATASET ANALYSIS")
print("=" * 60)

reader = pd.read_stata(
    file_path,
    iterator=True,
    convert_categoricals=False
)

total_rows = 0
missing_values = None
total_duplicates = 0
traffic_time_min = float("inf")
traffic_time_max = float("-inf")

print("\nReading dataset in chunks...")

while True:
    try:
        data = reader.read(100000)

        if data.empty:
            break

        total_rows += len(data)

        # Count missing values
        if missing_values is None:
            missing_values = data.isnull().sum()
        else:
            missing_values += data.isnull().sum()

        # Check duplicate records
        total_duplicates += data.duplicated().sum()

        # Check traffic travel time
        valid_times = data["traffic_s"].dropna()

        if not valid_times.empty:
            traffic_time_min = min(
                traffic_time_min, valid_times.min()
            )
            traffic_time_max = max(
                traffic_time_max, valid_times.max()
            )

    except StopIteration:
        break

print("\n1. TOTAL NUMBER OF RECORDS:")
print(total_rows)

print("\n2. TOTAL NUMBER OF COLUMNS:")
print(len(reader.variable_labels()))

print("\n3. MISSING VALUES:")
print(missing_values)

print("\n4. DUPLICATE ROWS:")
print(total_duplicates)

print("\n5. TRAFFIC TRAVEL TIME (SECONDS):")
print("Minimum:", traffic_time_min)
print("Maximum:", traffic_time_max)

print("\n6. TRAFFIC TRAVEL TIME (MINUTES):")
print("Minimum:", traffic_time_min / 60)
print("Maximum:", traffic_time_max / 60)

print("\n" + "=" * 60)
print("       DATASET ANALYSIS COMPLETED")
print("=" * 60)