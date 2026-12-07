import os
import numpy as np
import pandas as pd

# Configuration
INPUT_ROOT = "./normalized_merged"
OUTPUT_DIR = "./sequences_by_texture"
SEQUENCE_LENGTH = 128
SEQUENCE_STRIDE = 128
FEATURE_COLUMNS = [
    'imu_ax', 'imu_ay', 'imu_az',
    'imu_gx', 'imu_gy', 'imu_gz',
    'imu_mx', 'imu_my', 'imu_mz',
    'baro'
]
VELOCITY_COLUMN = 'velocity'
LABEL_COLUMN = 'texture'  # Integer from 1 to 12

# One-hot encoder for velocity
VELOCITY_MAP = {
    30: np.array([1, 0, 0]),
    35: np.array([0, 1, 0]),
    40: np.array([0, 0, 1]),
}

# Buffers per class
texture_buffers = {i: [] for i in range(1, 13)}  # keys = 1..12

print("Scanning input CSV files...")
for dirpath, _, filenames in os.walk(INPUT_ROOT):
    for file in filenames:
        if file.endswith(".csv"):
            filepath = os.path.join(dirpath, file)
            df = pd.read_csv(filepath)

            if len(df) < SEQUENCE_LENGTH:
                continue  # Drop files that can't provide one full window

            label = int(df[LABEL_COLUMN].iloc[0])
            velocity = int(df[VELOCITY_COLUMN].iloc[0])

            if velocity not in VELOCITY_MAP:
                raise ValueError(f"Unexpected velocity value: {velocity}")

            velocity_onehot = np.tile(VELOCITY_MAP[velocity], (len(df), 1))
            features = df[FEATURE_COLUMNS].values
            full_features = np.concatenate([features, velocity_onehot], axis=1)

            total_samples = full_features.shape[0]
            num_sequences = (total_samples - SEQUENCE_LENGTH) // SEQUENCE_STRIDE + 1

            for i in range(num_sequences):
                start = i * SEQUENCE_STRIDE
                end = start + SEQUENCE_LENGTH
                if end <= total_samples:
                    sequence = full_features[start:end, :]
                    texture_buffers[label].append(sequence)

# Save sequences per texture class
os.makedirs(OUTPUT_DIR, exist_ok=True)
for label, sequences in texture_buffers.items():
    X = np.stack(sequences)
    y = np.full(len(sequences), label - 1, dtype=np.int32)  # zero-indexed labels
    out_path = os.path.join(OUTPUT_DIR, f"sequences_texture_{label:02d}.npz")
    np.savez_compressed(out_path, X=X, y=y)
    print(f"✓ Saved {len(sequences)} sequences to {out_path}")
