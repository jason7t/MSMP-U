# Scalable TV duplicate detection with LSH: MSMP+U

Code for the paper *Keeping Units in Model Words for Scalable TV Duplicate Detection with LSH*
(course Text Mining and Recommender Systems, Erasmus School of Economics).

The project finds duplicate TV descriptions across four Web shops (Amazon.com, Newegg.com,
Best-Buy.com and TheNerds.net, 1,624 products) without comparing all pairs of products.
Locality-Sensitive Hashing (LSH), written from scratch, selects candidate pairs. The
Multi-component Similarity Method (MSM) with adapted single-linkage clustering then decides which
candidates are duplicates.

Two methods are run on exactly the same bootstrap samples:

| Name in the code | Name in the paper | What it is |
|---|---|---|
| `msmp+` | MSMP+ | Our replication of MSMP+ (Hartveld et al., CAiSE 2018), the baseline |
| `msmp+u` | MSMP+U | Our method: more units are normalized (inch, hz, lb, w, nit; metric values in brackets and periods at the end of words are removed, Table 1 of the paper), and the key-value model words keep their unit (`60w` instead of `60`) |

Both methods use the same LSH and MSM code. Only the data cleaning and the model words differ.
The modelID is only used as the gold standard in the evaluation.

## Pipeline

1. **Data cleaning**: lower-case all text, normalize the units and glue them to their number
   (`46 Inch` becomes `46inch`).
2. **Binary vectors**: one element per model word in the vocabulary; a product has a one for
   each model word it contains.
3. **Min-hashing and LSH**: random hash functions `h(x) = (a + c x) mod p`, as many as half the
   number of model words, with new ones in every bootstrap. The signatures are split into `b`
   bands of `r` rows; products in the same bucket for at least one band become a candidate pair.
   We use 43 settings: `r` from 1 to 10 with 100%, 60%, 35% and 20% of the maximum number of
   bands, plus `r` = 12, 15 and 20.
4. **MSM and clustering**: pairs from the same shop, with different brands, or that are not an LSH
   candidate are not compared. The other pairs get the MSM similarity (key-value part, model word
   part and TMWM title part), and adapted single-linkage clustering predicts the duplicates.

## Evaluation

* 10 bootstraps: the products drawn at least once (about 63%) form the training set, the others
  the test set.
* For every LSH setting, and for MSM on all pairs, the cosine threshold and the two mixing weights
  of TMWM, the title weight and the stopping threshold of the clustering are tuned by a grid
  search on F1 on the training set. The key-match threshold is fixed at 0.756, the average tuned
  value in the MSM paper. Results are reported on the test set.
* Measures: pair quality (PQ), pair completeness (PC), F1\* (harmonic mean of PQ and PC) and F1
  after clustering, against the fraction of comparisons (LSH candidate pairs divided by all
  possible pairs). The methods are compared with the area under the curve (AUC) and a paired
  Wilcoxon signed-rank test over the bootstraps.

## Usage

```bash
pip install -r requirements.txt
# download the data from https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip
# and put TVs-all-merged.json (or the zip) in data/
python main.py               # both methods, 10 bootstraps, about 12 minutes on 2 cores
python analysis.py           # the numbers in the paper's table and text
python main.py --quick       # 3 bootstraps, a fast check
python -m pytest tests       # unit tests
```

Options of `main.py`: `--bootstraps` (default 10), `--methods` (default both), `--seed`,
`--jobs` (methods in parallel), `--out` (default `results`), `--data`.

## Output and where it is used in the paper

| File | Content | In the paper |
|---|---|---|
| `results/metrics_vs_fraction.pdf` / `.png` | PC, PQ, F1\* and F1 against the fraction of comparisons | Fig. 1 |
| `results/table_results.csv` | PC and F1 at 2%, 5%, 10% and 20% of the comparisons and on all pairs, Wilcoxon p-values, AUC | Table 2 |
| `results/data_stats.txt` | size of the data, duplicate pairs, number of model words | Sect. 4 |
| `results/auc.csv` | AUC of PQ, PC, F1\* and F1 | Table 2 |
| `results/results_raw.csv` | every bootstrap and LSH setting, with the tuned parameters | |
| `results/results_summary.csv` | mean and standard deviation over the bootstraps | |

`main.py` writes the first group of files except `table_results.csv` and `data_stats.txt`, which
come from `analysis.py`. The LSH settings do not land exactly on 2%, 5%, ... of the comparisons,
so `analysis.py` reads these values from each bootstrap's curve by linear interpolation.

## Code structure

```
main.py                  runs both methods and writes the results
analysis.py              computes the numbers for the paper from the results
tvdedup/
  data.py                loads the JSON (or zip)
  cleaning.py            unit normalization of MSMP+ and MSMP+U (Table 1 of the paper)
  features.py            model words, binary vectors, brands (Wikipedia list of TV brands)
  lsh.py                 min-hashing and LSH, written from scratch
  msm.py                 MSM similarity (q-grams, model words, TMWM) and adapted single-linkage clustering
  evaluation.py          bootstraps, grid search, PQ / PC / F1* / F1, AUC
  plots.py               the figure
tests/test_pipeline.py   unit tests
scripts/make_synthetic_data.py   small fake data set for quick tests
```

## Notes

* Two products are true duplicates if they have the same modelID. Twelve duplicate pairs are
  within one shop; MSM never compares those, so they can never be found.
* The "all pairs" setting compares every pair (fraction 1) and is the benchmark without LSH.
* `data/` and `results*/` are in `.gitignore`; run the commands above to create the results.
