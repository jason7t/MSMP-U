import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tvdedup.cleaning import clean_text  # noqa: E402
from tvdedup.data import Product  # noqa: E402
from tvdedup.features import preprocess, value_model_words  # noqa: E402
from tvdedup.lsh import band_configs, candidate_pairs, threshold  # noqa: E402
from tvdedup.msm import blocked, cluster_f1, neighbour_sets, qgram_sim  # noqa: E402


def _docs(mode, *specs):
    return preprocess([Product(i, s, t, "x", f) for i, (s, t, f) in enumerate(specs)], mode)


# ---------------------------------------------------------------- cleaning (Table 1)

def test_msmp_cleaning_table1():
    assert clean_text('Sharp 70" 1080p 120 Hz', "msmp+") == "sharp 70inch 1080p 120hz"
    assert clean_text("46 Inches 60-Hertz", "msmp+") == "46inch 60hz"
    assert clean_text("23 Inch", "msmp+") == "23inch"


def test_msmp_cleaning_leaves_other_units():
    assert clean_text("33.7 lbs. (15.3 kg)", "msmp+") == "33.7 lbs. (15.3 kg)"


def test_msmp_u_cleaning():
    assert clean_text("33.7 lbs. (15.3 kg)", "msmp+u") == "33.7lb"
    assert clean_text("60 Watts / 450 cd/m2", "msmp+u") == "60w / 450nit"
    assert clean_text("46inch Diag.", "msmp+u") == "46inch diag"


# ---------------------------------------------------------------- model words / Algorithm 1

def test_value_model_words():
    values = ["20.8 lbs", "60w", "1920 x 1080", "yes"]
    assert value_model_words(values, keep_units=False) == {"20.8", "60", "1920", "1080"}
    assert value_model_words(values, keep_units=True) == {"20.8", "60w", "1920", "1080"}


def test_algorithm1_title_model_words_found_in_values():
    a, b = _docs("msmp+", ("s1", "Samsung UN46ES6580 TV", {}),
                 ("s2", "Samsung TV", {"Model": "UN46ES6580"}))
    assert "un46es6580" in a.mw and "un46es6580" in b.mw


def test_brand_from_wikipedia_list():
    (d,) = _docs("msmp+", ("s", "Newegg.com - Sony 46inch TV", {}))
    assert d.brand == "sony"


# ---------------------------------------------------------------- LSH

def test_band_configs_respect_n_equals_r_times_b():
    for t, b, r, t_act in band_configs(100, [0.0, 0.5, 1.0]):
        assert b * r <= 100 and abs(threshold(b, r) - t_act) < 1e-12


def test_candidate_pairs_identical_columns():
    sig = np.array([[1, 1, 5, 9], [2, 2, 6, 8], [3, 3, 7, 7], [4, 4, 4, 6]], dtype=np.int64)
    a, b = candidate_pairs(sig, bands=2, rows=2)
    assert set(zip(a.tolist(), b.tolist())) == {(0, 1)}


# ---------------------------------------------------------------- MSM

def test_qgram_similarity():
    assert qgram_sim("screen size", "screen size") == 1.0
    assert qgram_sim("screen size", "weight") < 0.3


def test_blocking():
    a, b, c = _docs("msmp+", ("amazon", "Samsung TV", {}), ("amazon", "Samsung TV", {}), ("newegg", "LG TV", {}))
    assert blocked(a, b) and blocked(a, c)


def test_adapted_single_linkage_never_merges_infinite_pairs():
    # 0-1 and 1-2 are close, but 0-2 is infinite: the three products can never form one cluster
    a, b, d = np.array([0, 1]), np.array([1, 2]), np.array([0.1, 0.2])
    finite = neighbour_sets(3, a, b)
    gold = [{1}, {0}, set()]
    f1 = cluster_f1(3, a, b, d, finite, gold, n_gold=1, eps_list=[0.5])[0]
    assert f1 == 1.0     # only the pair (0, 1) is predicted, and it is the true duplicate


def test_grid_configs_fill_the_gaps_between_rows():
    from tvdedup.lsh import grid_configs
    cfg = grid_configs(2000)
    assert all(b * r <= 2000 for _, b, r, _ in cfg)
    assert len({(b, r) for _, b, r, _ in cfg}) == len(cfg)
    assert sum(1 for _, b, r, _ in cfg if r == 4) == 4      # several band counts per r
