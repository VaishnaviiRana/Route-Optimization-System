import pandas as pd

file_path = "data/wayfinder_sample.csv"

print("=" * 55)
print("       WAYFINDER - DATA CLEANING")
print("=" * 55)

# Load sample dataset
df = pd.read_csv(file_path)

print("\n1. ORIGINAL DATASET SHAPE:")
print(df.shape)

# Check missing values
print("\n2. MISSING VALUES:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Remove records where target is missing
df = df.dropna(subset=["traffic_s"])

# Remove invalid travel-time values
df = df[
    (df["traffic_s"] > 0) &
    (df["dist_m"] > 0)
].copy()

# Convert seconds into minutes
df["traffic_time_min"] = df["traffic_s"] / 60

df["historical_time_min"] = df["time_s"] / 60

df["distance_km"] = df["dist_m"] / 1000

# Display cleaned information
print("\n3. CLEANED DATASET SHAPE:")
print(df.shape)

print("\n4. TRAVEL TIME STATISTICS:")
print(df["traffic_time_min"].describe())

print("\n5. TRANSPORT MODES:")
print(df["mode"].value_counts(dropna=False))

print("\n6. FINAL MISSING VALUES:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("data/wayfinder_cleaned.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")
print("File: data/wayfinder_cleaned.csv")

print("\n" + "=" * 55)