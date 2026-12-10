# Scalable TV duplicate detection with LSH: MSMP+U

Code for the paper *Keeping Units in Model Words for Scalable TV Duplicate Detection with LSH*.

## What it does

The code finds duplicate TVs across four Web shops (1,624 products) without comparing all pairs
of products. Locality-Sensitive Hashing (LSH), written from scratch, selects candidate pairs, and
the Multi-component Similarity Method (MSM) with clustering decides which of them are duplicates.

It runs two methods on the same bootstraps:

- **MSMP+** (`msmp+`): our replication of MSMP+, the baseline.
- **MSMP+U** (`msmp+u`): our method, which normalizes more units and keeps the unit in the
  key-value model words (`60w` instead of `60`).

Both methods are evaluated with pair quality, pair completeness, F1* and F1 against the fraction
of comparisons. The modelID is only used to check the results.

## How to use it

1. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the data from https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip and put
   `TVs-all-merged.json` (or the zip) in the `data/` folder.
3. Run the experiment (about 12 minutes):
   ```bash
   python main.py
   ```
   For a fast check with 3 bootstraps, use `python main.py --quick`.
4. Compute the numbers used in the paper:
   ```bash
   python analysis.py
   ```

All output goes to the `results/` folder: the figure (`metrics_vs_fraction.pdf`), the numbers of
the paper's table (`table_results.csv`) and the full results per bootstrap.

Run `python main.py --help` for all options, and `python -m pytest tests` for the unit tests.

## Code structure

- `main.py`: runs both methods and writes the results
- `analysis.py`: computes the numbers for the paper
- `tvdedup/`: the method, in order of the pipeline: `data.py` (loading), `cleaning.py` (unit
  normalization), `features.py` (model words and binary vectors), `lsh.py` (min-hashing and LSH),
  `msm.py` (MSM similarity and clustering), `evaluation.py` (bootstraps and measures), `plots.py`
  (the figure)
- `tests/`: unit tests
