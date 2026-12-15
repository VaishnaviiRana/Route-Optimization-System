import pandas as pd

file_path = "data/real_world_dataset/GM_trips/world_main_India_precleaned.dta"

output_path = "data/wayfinder_sample.csv"

print("WAYFINDER - CREATING DATASET SAMPLE")

reader = pd.read_stata(
    file_path,
    iterator=True,
    convert_categoricals=False
)

samples = []
chunk_number = 0
total_records = 0

while True:
    try:
        data = reader.read(100000)

        if data.empty:
            break

        total_records += len(data)
        chunk_number += 1

        # Randomly select 2.5% from each chunk
        sample = data.sample(
            frac=0.025,
            random_state=42 + chunk_number
        )

        samples.append(sample)

        print(f"Processed {total_records:,} records...")

    except StopIteration:
        break

# Combine sampled records
final_sample = pd.concat(
    samples,
    ignore_index=True
)

# Save the sample
final_sample.to_csv(
    output_path,
    index=False
)

print("\nSAMPLE CREATED SUCCESSFULLY!")
print("Original records:", f"{total_records:,}")
print("Sample records:", f"{len(final_sample):,}")
print("Saved at:", output_path)