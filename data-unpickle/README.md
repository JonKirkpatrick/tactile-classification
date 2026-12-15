# data-unpickle

This sub-project converts a legacy pickled dataset, serialized with an older version of `pandas`, into CSV format.

In this README, "repository root" means the top-level project folder that contains `data-unpickle/`.

## Data Location

The dataset is available [here](https://www.researchgate.net/publication/373982822_A_multimodal_tactile_dataset_for_dynamic_texture_classification) as a zipped archive. Extract it to a folder named `raw_data` at the repository root so the layout matches what the conversion script expects. Make sure `raw_data/` is listed in your `.gitignore`.

## Compatibility

The `.pkl` files were written by an older version of pandas that newer releases can't read. Unpickling requires:

- `pandas==1.5.3`
- `numpy==1.26.0`

These exact versions must be installed in the venv before running the script. They are pinned in `data-unpickle/requirements.txt`.

## Setup

This environment requires Python 3.11. From the repository root:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # skip if uv is already installed
```

Open a new terminal so `uv` is on your `PATH`, then run:

```bash
uv python install 3.11
uv venv --python 3.11 data-unpickle/venv
uv pip install -r data-unpickle/requirements.txt
source data-unpickle/venv/bin/activate
```

Confirm the interpreter with `python --version`, which should report 3.11.x. The venv is specific to your machine and is listed in `.gitignore`.

## Conversion to CSV

The dataset's README says each velocity folder contains only `full_imu` and `full_baro` pickles. That is true of the 30 mm/s set only. The 35 mm/s and 40 mm/s sets also contain separate pickles for each of the nine IMU channels, which duplicate data.

The conversion script converts only pickles inside folders whose names begin with `full_`, so the per-channel pickles are skipped.

With the venv active and the repository root as the working directory, run:

```bash
python data-unpickle/batch_convert_pickle_to_csv.py
```

The script writes the CSVs to a `CSV_Converted/` folder at the repository root, mirroring the dataset's folder structure. Make sure `CSV_Converted/` is listed in `.gitignore`.

## Cleanup

Once the CSVs are generated, you can free space by deleting the extracted pickles and, if you wish, the original archive. Together they take about 25 GB.

Deleting these files is permanent. To regenerate the CSVs after that, you'll need to download the archive from ResearchGate again and repeat the Setup and Conversion steps. Keep the archive until you've confirmed the CSVs are complete.

Exit the venv with:

```bash
deactivate
```

The venv can also be deleted. Rebuild it from the Setup steps when you need it again.

## GitIgnore

This is what I've included in my `.gitignore` file. Feel free to use it.

```.gitignore
# Byte-compiled files
*.pyc
*.pyo
*.npz

*.bin

# Python cache
__pycache__/
*.py[cod]
*$py.class
*.so

# Virtual environments
.venv/
env/
ENV/

# IDE and editor files
.vscode/
.idea/
*.swp
*.swo

# OS files
.DS_Store
Thumbs.db

# Local Data and Notes
modeling/scripts/README.md
raw_data/
data-unpickle/venv/
CSV_Converted/
```