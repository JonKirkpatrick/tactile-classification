# tactile-classification
An ML model suitable for deployment on a resource constrained FPGA and capable of discerning material based on sensor readings

A link to the dataset used in the development of this project can be found here: https://www.researchgate.net/publication/373982822_A_multimodal_tactile_dataset_for_dynamic_texture_classification

## Python dependencies

The root `requirements.txt` covers the modeling and dataset-preparation scripts;
install it in the main environment with `python -m pip install -r requirements.txt`.
The legacy pickle converter has separate, pinned dependencies in
`data-unpickle/requirements.txt`; keep that in its own Python 3.11 environment.
