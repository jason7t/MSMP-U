"""Min-hashing and Locality-Sensitive Hashing, implemented from scratch (Sect. 3.3).

  * Signatures: k min-hashes with random hash functions h(x) = (a + b x) mod p, p a prime larger
    than the vector size, which simulate row permutations. k = 50% of the binary vector size.
  * LSH: the signature is divided into b bands of r rows with n = r * b. For a threshold t the
    pair (b, r) with (1/b)^(1/r) closest to t is used, with b = floor(k / r), so n = r * b <= k
    rows of the signature are used. Products that land in the same bucket in at least one band
    are candidate pairs.
"""
import numpy as np


def _is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def next_prime(n):
    while not _is_prime(n):
        n += 1
    return n


class MinHasher:
    def __init__(self, n_hashes, vocab_size, seed=0):
        rng = np.random.default_rng(seed)
        self.n = n_hashes
        self.p = next_prime(vocab_size + 1)
        self.a = rng.integers(0, self.p, n_hashes, dtype=np.int64)
        self.b = rng.integers(1, self.p, n_hashes, dtype=np.int64)

    def signatures(self, index_lists):
        """Signature matrix (n_hashes x n_products): per hash, the minimum hash value of the 1-rows."""
        sig = np.empty((self.n, len(index_lists)), dtype=np.int64)
        for j, idx in enumerate(index_lists):
            if len(idx) == 0:
                sig[:, j] = -(j + 1)      # empty vector: unique signature, never a candidate
                continue
            sig[:, j] = ((self.a[:, None] + self.b[:, None] * idx[None, :]) % self.p).min(axis=1)
        return sig


def threshold(bands, rows):
    return (1.0 / bands) ** (1.0 / rows)


def band_configs(k, targets):
    """For each target t the (b, r) with b = k // r whose threshold is closest; duplicates dropped."""
    options = [(r, k // r, threshold(k // r, r)) for r in range(1, k + 1)]
    out, seen = [], set()
    for t in targets:
        r, b, t_act = min(options, key=lambda o: abs(o[2] - t))
        if (b, r) not in seen:
            seen.add((b, r))
            out.append((float(t), b, r, t_act))
    return out


R_GRID = tuple(range(1, 11)) + (12, 15, 20)
B_FRACTIONS = (1.0, 0.6, 0.35, 0.2)


def grid_configs(k, r_values=R_GRID, b_fractions=B_FRACTIONS):
    """Fine LSH grid: every r in `r_values` with b = round(f * k // r) for every f in `b_fractions`.

    r is an integer, so with b = k // r alone the fraction of comparisons jumps between
    consecutive r (e.g. from 18% to 4.5% between r = 4 and r = 5). Using fewer bands
    (n = r * b < k signature rows) fills the gaps. Returns (t, b, r, t) tuples like band_configs.
    """
    out, seen = [], set()
    for r in r_values:
        if r > k:
            continue
        fracs = b_fractions if r <= 10 else (1.0,)
        for f in fracs:
            b = max(1, int(round(f * (k // r))))
            if (b, r) not in seen:
                seen.add((b, r))
                t = threshold(b, r)
                out.append((t, b, r, t))
    return out


def candidate_pairs(sig, bands, rows):
    """Candidate pairs over the columns of `sig` as two index arrays (a, b), a < b.

    Each band of a product is hashed to one bucket (a random 64-bit linear hash of its `rows`
    values); products sharing a bucket in at least one band become a candidate pair.
    """
    n_prod = sig.shape[1]
    used = sig[: bands * rows].astype(np.uint64)
    mult = np.random.default_rng(12345).integers(1, 2 ** 62, size=rows, dtype=np.int64).astype(np.uint64)
    mult = mult * np.uint64(2) + np.uint64(1)
    with np.errstate(over="ignore"):
        buckets = (used.reshape(bands, rows, n_prod) * mult[None, :, None]).sum(axis=1, dtype=np.uint64)
    chunks, size = [], 0
    for k in range(bands):
        order = np.argsort(buckets[k], kind="stable")
        hs = buckets[k][order]
        cut = np.flatnonzero(hs[1:] != hs[:-1]) + 1
        starts = np.concatenate(([0], cut))
        ends = np.concatenate((cut, [n_prod]))
        for g in np.flatnonzero(ends - starts > 1):
            ids = np.sort(order[starts[g]:ends[g]])
            x, y = np.triu_indices(len(ids), 1)
            chunks.append(ids[x] * n_prod + ids[y])
            size += len(x)
        if size > 5_000_000:           # bound memory: drop duplicate pairs found so far
            chunks = [np.unique(np.concatenate(chunks))]
            size = len(chunks[0])
    if not chunks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    codes = np.unique(np.concatenate(chunks))
    return codes // n_prod, codes % n_prod
