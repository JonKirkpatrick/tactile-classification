# data-unpickle

This sub-project handles the extraction and conversion of legacy pickled datasets
(originally serialized using older versions of `pandas`) into modern CSV format.

## Compatibility

The `.pkl` files were created using an older version of pandas that is incompatible with newer releases. To unpickle them, we use:

- `pandas==1.5.3`
- `numpy==1.26.0`

Ensure that these exact versions are installed in a virtual environment before running the script.

## Setup

Use Python 3.11 for this legacy environment. Create and install it from the repository root:

```bash
python3.11 -m venv data-unpickle/venv
data-unpickle/venv/bin/python -m pip install -r data-unpickle/requirements.txt
```
