"""Multi-component Similarity Method (MSM), as used in MSMP+ (Sect. 3.4 of Hartveld et al. 2018,
following van Bezu et al. 2015).

Dissimilarity of a pair = infinity if the products come from the same Web shop, have different
brands (brand list from Wikipedia), or were not proposed by LSH. Otherwise 1 - hSim with

    m        number of key pairs whose key q-gram similarity exceeds gamma (matching keys)
    avgSim   sum(keySim * valueSim) / sum(keySim) over the matching key pairs   (q = 3)
    mwPerc   share of matching model words in the values of the non-matching key-value pairs (HSM)
    titleSim Title Model Words Method (TMWM), or -1 when the titles indicate different products

    if titleSim == -1:  theta1 = m / minFeatures,             hSim = theta1 avgSim + (1 - theta1) mwPerc
    else:               theta1 = (1 - mu) m / minFeatures,
                        theta2 = 1 - mu - theta1,               hSim = theta1 avgSim + theta2 mwPerc + mu titleSim

Clustering: adapted hierarchical single linkage. The distance between two clusters is the
smallest distance between their products, but infinity as soon as one pair between them has
distance infinity. The two nearest clusters are merged until the distance exceeds epsilon.
Consequence: a cluster never holds two products of the same shop or a pair LSH did not propose.

TMWM's two model-word rules ("approximately equal non-numeric parts but different numbers means
different products" and the model-word similarity) are by default applied to product codes only
(un46es6580, 32sl410u), not to number + unit tokens (46inch, 45.9inch, 120hz, 1080p). After the
MSMP+ unit cleaning these tokens mark half of the true duplicates as different (class vs. diagonal
size, native vs. effective refresh rate) and make every pair of TVs with a common resolution
"similar". tmwm_rules="all" gives the rules exactly as published.

All pair components are computed once (PairTable); the learned weights (alpha, beta, delta, mu,
epsilon) are then tuned cheaply on a grid, per LSH threshold, on the training part of every
bootstrap ("the set of parameters is optimized over a grid", Sect. 4.4). gamma is fixed at 0.756.
"""
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from .features import TITLE_MW

Q = 3
GAMMA = 0.756          # key similarity threshold (MSM paper, Table 3)
APPROX = 0.5           # TMWM: Levenshtein-"approximately the same" threshold of 0.5 (MSM paper, Sect. 2)
# learned weights, tuned on a grid per LSH threshold (see evaluation.py)
ALPHA_GRID = (0.5, 0.6, 0.7)      # TMWM cosine threshold (MSM paper: 0.602)
BETA_GRID = (0.0,)                # TMWM threshold below which titleSim = -1 (MSM paper: 0.000 on all 50 sets)
COSW_GRID = (0.0, 0.5)            # TMWM: weight of the cosine in the initial name similarity (not reported)
DELTA_GRID = (0.4, 0.6)           # TMWM: weight of the model-word similarity (not reported)
MU_GRID = (0.5, 0.65, 0.8)        # weight of titleSim in hSim (MSM paper: 0.650)
EPS_GRID = tuple(round(x, 2) for x in np.arange(0.1, 0.95, 0.05))   # clustering threshold


# ------------------------------------------------------------------ MSM pre-processing
# MSM paper, Sect. 3.2: "pre-process the product descriptions by removing all common characters
# like comma's, slashes, and white space" and lower case. For the q-gram strings (keys and values)
# white space, commas and slashes are removed; for the title (cosine / Levenshtein over words)
# commas, slashes, brackets and stand-alone separators are removed while words stay words.

_KV_STRIP = re.compile(r"[\s,/]+")
_TITLE_STRIP = re.compile(r"[,/|()\[\]]|(?<!\S)[-:\u2013](?!\S)")


def kv_text(s):
    return _KV_STRIP.sub("", s)


def title_text(s):
    return " ".join(_TITLE_STRIP.sub(" ", s).split())


def exmw(value):
    """Model words of a value for HSM's mwPerc, with HSM's broader definition (de Bakker et al.
    2013, as summarised in the MSMP+ paper): mixed alphanumeric model words plus purely numeric
    tokens ('41.7' from '41.7 inches')."""
    out = {m.group(0) for m in TITLE_MW.finditer(value)}
    for tok in value.split():
        m = _NUMBER.match(tok)
        if m:
            out.add(m.group(0))
    return frozenset(out)


_NUMBER = re.compile(r"^\d+(?:\.\d+)?(?=[a-zA-Z]*$)")


# ------------------------------------------------------------------ string similarities

_PAD = "\x00" * (Q - 1)


@lru_cache(maxsize=None)
def _qgrams(s):
    """Overlapping q-grams with dummy characters added at the start and end (MSM paper)."""
    p = _PAD + s + _PAD
    return Counter(p[i:i + Q] for i in range(len(p) - Q + 1))


@lru_cache(maxsize=2_000_000)
def qgram_sim(a, b):
    """calcSim of MSM: (n1 + n2 - qGramDistance) / (n1 + n2), with q-gram multisets of size q = 3."""
    A, B = _qgrams(a), _qgrams(b)
    n1, n2 = sum(A.values()), sum(B.values())
    dist = sum(abs(A[g] - B[g]) for g in A.keys() | B.keys())
    return (n1 + n2 - dist) / (n1 + n2) if n1 + n2 else 0.0


@lru_cache(maxsize=1_000_000)
def lv_sim(a, b):
    """1 - Levenshtein distance / max length."""
    return Levenshtein.normalized_similarity(a, b)


def _nonnumeric(w):
    return "".join(c for c in w if not c.isdigit())


def _numeric(w):
    return "".join(c for c in w if c.isdigit())


# ------------------------------------------------------------------ blocking

def blocked(a, b):
    """The paper's infinity rules that do not depend on LSH: same shop, or different brands."""
    return a.shop == b.shop or bool(a.brand and b.brand and a.brand != b.brand)


# ------------------------------------------------------------------ per-product precomputation

class _Prepared:
    def __init__(self, doc, key_index):
        self.keys = np.array([key_index[k] for k in doc.kv], dtype=np.int64)
        self.values = [kv_text(v) for v in doc.kv.values()]
        self.value_mw = [exmw(v) for v in doc.kv.values()]
        title = title_text(doc.title)
        words = list(dict.fromkeys(title.split()))
        self.words = words
        self.word_set = frozenset(words)
        self.word_len = np.array([len(w) for w in words], dtype=float)
        self.mw_parts = [(w, _nonnumeric(w), _numeric(w))
                         for w in sorted({m.group(0) for m in TITLE_MW.finditer(title)})]


def _kv_components(pa, pb, keysim, gamma=GAMMA):
    """(avgSim, mwPerc, m / minFeatures) of the key-value pairs of two products."""
    if len(pa.keys) == 0 or len(pb.keys) == 0:
        return 0.0, 0.0, 0.0
    K = keysim[np.ix_(pa.keys, pb.keys)]
    ii, jj = np.nonzero(K > gamma)
    num = den = 0.0
    for i, j in zip(ii.tolist(), jj.tolist()):
        w = K[i, j]
        num += w * qgram_sim(pa.values[i], pb.values[j])
        den += w
    avg = num / den if den > 0 else 0.0
    ma, mb = set(ii.tolist()), set(jj.tolist())
    mw_a = set().union(*(pa.value_mw[i] for i in range(len(pa.values)) if i not in ma))
    mw_b = set().union(*(pb.value_mw[j] for j in range(len(pb.values)) if j not in mb))
    union = len(mw_a | mw_b)
    mw_perc = len(mw_a & mw_b) / union if union else 0.0
    frac = min(1.0, len(ii) / min(len(pa.keys), len(pb.keys)))
    return avg, mw_perc, frac


# Number + unit tokens such as 46inch, 45.9inch, 120hz, 1080p, 3d (as opposed to product codes such
# as un46es6580 or 32sl410u).
_UNIT_LIKE = re.compile(r"^[\d.\-/]+[a-z]*$")
TMWM_RULES = ("all", "codes-conflict", "codes")


def _tmwm_components(pa, pb, rules="all"):
    """Parts of TMWM that do not depend on its parameters.

    Returns (cosine, conflict, nameSim, mwSim):
      cosine   cosine similarity of the title word sets (TMWM returns 1 if it exceeds alpha)
      conflict 1 if two model words have approximately equal non-numeric parts but different
               numeric parts (TMWM returns -1)
      nameSim  weighted average Levenshtein similarity of all title word pairs
      mwSim    same, over the model-word pairs with approximately equal non-numeric parts and
               equal numeric parts; NaN if there are none
    """
    if not pa.word_set or not pb.word_set:
        return 0.0, 0.0, 0.0, math.nan
    cos = len(pa.word_set & pb.word_set) / math.sqrt(len(pa.word_set) * len(pb.word_set))
    codes_a = [p for p in pa.mw_parts if not _UNIT_LIKE.match(p[0])]
    codes_b = [p for p in pb.mw_parts if not _UNIT_LIKE.match(p[0])]
    ca, cb = (codes_a, codes_b) if rules in ("codes-conflict", "codes") else (pa.mw_parts, pb.mw_parts)
    sa, sb = (codes_a, codes_b) if rules == "codes" else (pa.mw_parts, pb.mw_parts)
    conflict, similar = 0.0, []
    for x, nx, dx in ca:
        for y, ny, dy in cb:
            if dx != dy and lv_sim(nx, ny) > APPROX:
                conflict = 1.0
    for x, nx, dx in sa:
        for y, ny, dy in sb:
            if dx == dy and lv_sim(nx, ny) > APPROX:
                similar.append((x, y))
    sims = process.cdist(pa.words, pb.words, scorer=Levenshtein.normalized_similarity)
    w = pa.word_len[:, None] + pb.word_len[None, :]
    name = float((sims * w).sum() / w.sum())
    if similar:
        ws = [len(x) + len(y) for x, y in similar]
        mw_sim = sum(lv_sim(x, y) * v for (x, y), v in zip(similar, ws)) / sum(ws)
    else:
        mw_sim = math.nan
    return cos, conflict, name, mw_sim


class PairTable:
    """MSM components of every pair that is not blocked by shop or brand."""

    COLS = ("avg", "mwp", "frac", "cos", "conflict", "name", "mwsim")

    def __init__(self, docs, gamma=GAMMA, tmwm_rules="all", log=print):
        self.gamma = gamma
        keys = sorted({k for d in docs for k in d.kv})
        key_index = {k: i for i, k in enumerate(keys)}
        keysim = np.zeros((len(keys), len(keys)))
        for i, a in enumerate(keys):
            for j in range(i, len(keys)):
                keysim[i, j] = keysim[j, i] = qgram_sim(kv_text(a), kv_text(keys[j]))
        prep = [_Prepared(d, key_index) for d in docs]

        n = len(docs)
        self.idx = np.full((n, n), -1, dtype=np.int32)
        rows = []
        for i in range(n):
            for j in range(i + 1, n):
                if blocked(docs[i], docs[j]):
                    continue
                self.idx[i, j] = self.idx[j, i] = len(rows)
                rows.append(_kv_components(prep[i], prep[j], keysim, gamma)
                            + _tmwm_components(prep[i], prep[j], tmwm_rules))
        arr = np.array(rows, dtype=float).reshape(-1, len(self.COLS))
        for k, c in enumerate(self.COLS):
            setattr(self, c, arr[:, k])
        log(f"  MSM components for {len(rows)} of {n * (n - 1) // 2} pairs (the rest is blocked by shop/brand)")

    def lookup(self, members, a, b):
        """Rows for candidate pairs (local indices into `members`); pairs blocked by shop/brand are dropped."""
        r = self.idx[members[a], members[b]]
        ok = r >= 0
        return a[ok], b[ok], r[ok]

    def distance(self, r, alpha, beta, cos_w, delta, mu):
        """1 - hSim for table rows `r` (Algorithm 1 of the MSM paper, Eq. 2)."""
        cos, conflict, mwsim = self.cos[r], self.conflict[r], self.mwsim[r]
        name = cos_w * cos + (1 - cos_w) * self.name[r]
        title = np.where(np.isnan(mwsim), name, delta * np.nan_to_num(mwsim) + (1 - delta) * name)
        title = np.where((conflict == 1) | (title < beta), -1.0, title)
        title = np.where(cos > alpha, 1.0, title)
        avg, mwp, frac = self.avg[r], self.mwp[r], self.frac[r]
        no_title = frac * avg + (1 - frac) * mwp
        th1 = (1 - mu) * frac
        with_title = th1 * avg + (1 - mu - th1) * mwp + mu * title
        return 1.0 - np.where(title < 0, no_title, with_title)


# ------------------------------------------------------------------ clustering

def neighbour_sets(n, a, b):
    nb = [set() for _ in range(n)]
    for x, y in zip(a.tolist(), b.tolist()):
        nb[x].add(y)
        nb[y].add(x)
    return nb


def cluster_f1(n, a, b, d, finite_nb, gold_nb, n_gold, eps_list):
    """Adapted single-linkage clustering; pairwise F1 for every threshold in `eps_list` (ascending).

    Edges are processed in increasing distance (Kruskal). Two clusters are merged through their
    nearest pair unless some pair between them has distance infinity. Merge heights increase
    monotonically, so the clustering for a smaller epsilon is a prefix of the one for a larger one.
    """
    order = np.argsort(d, kind="stable")
    ds, aa, bb = d[order].tolist(), a[order].tolist(), b[order].tolist()
    parent = list(range(n))
    members = [[x] for x in range(n)]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def f1(pred, tp):
        return 2 * tp / (pred + n_gold) if pred + n_gold else 0.0

    out, k, pred, tp = [], 0, 0, 0
    for dist, i, j in zip(ds, aa, bb):
        while k < len(eps_list) and dist > eps_list[k]:
            out.append(f1(pred, tp))
            k += 1
        if k == len(eps_list):
            break
        ra, rb = find(i), find(j)
        if ra == rb:
            continue
        A, B = members[ra], members[rb]
        if any(y not in finite_nb[x] for x in A for y in B):
            continue          # some pair between the clusters is infinite: never merge
        tp += sum(1 for x in A for y in B if y in gold_nb[x])
        pred += len(A) * len(B)
        if len(A) < len(B):
            ra, rb, A, B = rb, ra, B, A
        parent[rb] = ra
        A.extend(B)
        members[rb] = None
    while k < len(eps_list):
        out.append(f1(pred, tp))
        k += 1
    return out
