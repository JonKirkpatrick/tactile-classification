import os
import pandas as pd

# Root folder where your pickles_xx folders live
INPUT_ROOT = "./"
# Where you want to save the merged CSVs
OUTPUT_ROOT = "./merged"

# Velocity mapping
velocity_mapping = {
    "pickles_30": 30,
    "pickles_35": 35,
    "pickles_40": 40,
}

def extract_velocity(dirpath):
    for key in velocity_mapping:
        if key in dirpath:
            return velocity_mapping[key]
    return None

def extract_texture(dirpath):
    parts = dirpath.split(os.sep)
    for part in parts:
        if part.startswith("texture_"):
            return int(part.split("_")[1])
    return None

def merge_files(imu_path, baro_path, out_path, velocity, texture_num):
    imu_df = pd.read_csv(imu_path)
    baro_df = pd.read_csv(baro_path)

    # Get timestamp as duration
    imu_times = pd.to_timedelta(imu_df['timestamp'].str.split().str[1])

    # Calculate time deltas relative to start
    imu_start_time = imu_times.iloc[0]
    time_deltas = (imu_times - imu_start_time).dt.total_seconds()

    # Merge dataframes row by row
    merged = imu_df.copy()
    merged['baro'] = baro_df['baro'].values
    merged['time_delta'] = time_deltas.values
    merged['velocity'] = velocity
    merged['texture'] = texture_num

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"✓ {out_path}")

for dirpath, _, filenames in os.walk(INPUT_ROOT):
    for file in filenames:
        if file.startswith("imu") and file.endswith(".csv"):
            imu_path = os.path.join(dirpath, file)

            # Figure out where baro file is
            baro_path = imu_path.replace("full_imu", "full_baro").replace("imu", "baro")

            if not os.path.exists(baro_path):
                print(f"✗ Missing baro file for {imu_path}")
                continue

            # Extract metadata
            velocity = extract_velocity(imu_path)
            texture_num = extract_texture(imu_path)

            if velocity is None or texture_num is None:
                print(f"✗ Could not determine velocity/texture for {imu_path}")
                continue

            # Create output path
            output_folder = os.path.join(OUTPUT_ROOT, f"texture_{texture_num:02d}")
            output_filename = f"combined_{velocity}_{file[3:]}"  # Remove "imu" prefix
            out_path = os.path.join(output_folder, output_filename)

            # Merge and save
            merge_files(imu_path, baro_path, out_path, velocity, texture_num)