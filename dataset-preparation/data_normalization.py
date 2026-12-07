import os
import pandas as pd

# Where your merged CSVs live
MERGED_ROOT = "./merged"

# Where to save the outputs
NORMALIZATION_PYTHON_FILE = "normalization_constants.py"
NORMALIZATION_HEADER_FILE = "normalization_config.h"

# Columns you want to normalize
FEATURE_COLUMNS = [
    'imu_ax', 'imu_ay', 'imu_az',
    'imu_gx', 'imu_gy', 'imu_gz',
    'imu_mx', 'imu_my', 'imu_mz',
    'baro'
]

# Load all combined CSVs into one big dataframe
all_data = []

for dirpath, _, filenames in os.walk(MERGED_ROOT):
    for file in filenames:
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(dirpath, file))
            all_data.append(df[FEATURE_COLUMNS])

full_df = pd.concat(all_data, axis=0, ignore_index=True)

# Calculate means, stds, and inv_stds
means = full_df.mean()
stds = full_df.std()
inv_stds = 1.0 / stds

# Save for Python training
with open(NORMALIZATION_PYTHON_FILE, "w") as f:
    f.write("# Auto-generated normalization constants\n")
    for feature in FEATURE_COLUMNS:
        f.write(f"{feature.upper()}_MEAN = {means[feature]:.10f}\n")
        f.write(f"{feature.upper()}_STD = {stds[feature]:.10f}\n")
        f.write(f"{feature.upper()}_INV_STD = {inv_stds[feature]:.10f}\n")
print(f"✓ Saved normalization constants to {NORMALIZATION_PYTHON_FILE}")

# Save for FPGA (C header)
with open(NORMALIZATION_HEADER_FILE, "w") as f:
    f.write("// Auto-generated normalization constants\n\n")
    for feature in FEATURE_COLUMNS:
        macro_prefix = feature.upper()
        f.write(f"#define {macro_prefix}_MEAN {means[feature]:.10f}f\n")
        f.write(f"#define {macro_prefix}_INV_STD {inv_stds[feature]:.10f}f\n")
print(f"✓ Saved normalization constants to {NORMALIZATION_HEADER_FILE}")
