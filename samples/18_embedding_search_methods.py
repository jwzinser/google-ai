"""Different ways to SEARCH once you already have embeddings — as opposed
to 17_rag_methods_and_eval.py, which compared different ways to RETRIEVE
(dense vs. lexical vs. hybrid vs. rerank). This file stays entirely inside
"dense/vector search" and asks: once embeddings exist, how do you actually
find the nearest ones, at scale?

Pure numpy, no API calls — this is algorithm mechanics, not retrieval
quality, so a large SYNTHETIC dataset teaches the real speed/recall
tradeoffs better than our tiny 8-chunk real corpus could.

Methods, in increasing order of "how real systems actually do this":
  0. Exact (brute-force / "flat") search — the ground truth every
     approximate method below is measured against. This is literally what
     vector_store.py does; fine at 8 rows, O(n) per query at any scale.
  1. Distance metrics — cosine vs. dot product vs. Euclidean: when do
     they agree, when do they silently diverge.
  2. LSH (Locality-Sensitive Hashing) — approximate cosine similarity via
     random hyperplane hashing ("SimHash"); only compare vectors sharing
     (most of) a hash bucket.
  3. IVF (Inverted File index) — cluster the corpus with k-means; only
     search inside the few clusters closest to the query.
  4. NSW (Navigable Small World graph) — the core mechanism HNSW adds a
     hierarchy on top of: a graph where greedy "walk toward the query"
     search finds near neighbors without comparing against everything.
  5. Product Quantization — not a search strategy, a COMPRESSION one:
     approximate each vector with a handful of small integer codes
     instead of its full float array, trading a little accuracy for a
     large memory reduction (what lets ScaNN/Vertex AI Vector Search
     index billions of vectors in RAM).
"""

import itertools
import time
from collections import defaultdict

import numpy as np

rng = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# synthetic dataset
# ---------------------------------------------------------------------------

N_VECTORS = 3000
DIM = 32
N_QUERIES = 20
K = 10


def make_dataset():
    """Clustered synthetic vectors (not pure noise) — real embeddings
    aren't uniformly scattered either, they clump around semantic
    themes, and the approximate methods below specifically exploit that
    clumpiness. Random, UNCLUSTERED vectors would make LSH/IVF look far
    less effective than they are on real data."""
    n_true_clusters = 20
    noise = 0.1  # tuned so top-10 true neighbors sit around cosine~0.85 — realistic
    # for genuinely related real text embeddings, and tight enough that the
    # approximate methods below have real cluster structure to exploit.
    centers = rng.normal(size=(n_true_clusters, DIM))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    assignments = rng.integers(0, n_true_clusters, size=N_VECTORS)
    vectors = centers[assignments] + rng.normal(scale=noise, size=(N_VECTORS, DIM))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    queries = centers[rng.integers(0, n_true_clusters, size=N_QUERIES)] + rng.normal(
        scale=noise, size=(N_QUERIES, DIM)
    )
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return vectors.astype(np.float32), queries.astype(np.float32)


# ---------------------------------------------------------------------------
# method 0: exact / brute-force search — the ground truth
# ---------------------------------------------------------------------------


def brute_force_search(vectors: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    """Cosine similarity against EVERY row, every query. O(n) per query,
    no setup cost. This is exactly vector_store.py's search()."""
    scores = vectors @ query  # vectors are already unit-norm, so dot product == cosine
    return np.argsort(-scores)[:k]


# ---------------------------------------------------------------------------
# section 1: distance metrics — where they agree, where they silently diverge
# ---------------------------------------------------------------------------


def demo_distance_metrics():
    a = np.array([1.0, 0.0])
    b = np.array([0.1, 0.01])  # same direction as a (nearly), but TINY magnitude
    c = np.array([0.5, 0.5])  # different direction (45 degrees off), larger magnitude than b

    def cosine(x, y):
        return (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))

    def dot(x, y):
        return x @ y

    def euclidean(x, y):
        return np.linalg.norm(x - y)

    print(f"a={a}, b={b} (same direction, shorter), c={c} (different direction, similar length)\n")
    for name, dist_fn, higher_is_closer in [("cosine", cosine, True), ("dot product", dot, True), ("euclidean", euclidean, False)]:
        score_b = dist_fn(a, b)
        score_c = dist_fn(a, c)
        winner = "b" if (score_b > score_c) == higher_is_closer else "c"
        print(f"  {name:<12} a~b={score_b:.3f}  a~c={score_c:.3f}  -> picks {winner} as closer to a")

    print(
        "\nCosine ignores vector LENGTH entirely (only direction matters) -> picks b, since b\n"
        "points almost exactly where a points, even though b is tiny.\n"
        "Dot product IS swayed by length, not just direction -> b's tiny magnitude tanks its\n"
        "score, so dot product flips and picks c instead, despite c pointing a different way.\n"
        "Euclidean cares about raw distance in space, not angle -> agrees with dot product here\n"
        "(c happens to sit closer to a in absolute distance too), but for a different reason.\n"
        "This is why embedding search almost always L2-normalizes vectors first: once every\n"
        "vector has length 1, cosine similarity and dot product become IDENTICAL, so you can use\n"
        "the cheaper dot product everywhere without silently changing which result wins."
    )


# ---------------------------------------------------------------------------
# method 2: LSH (Locality-Sensitive Hashing), from scratch
# ---------------------------------------------------------------------------


class SimHashLSH:
    """Random-hyperplane LSH for cosine similarity. Each of n_bits random
    hyperplanes splits the whole space in two; a vector's hash is which
    side of each hyperplane it falls on. Vectors pointing in similar
    directions land on the same side of MOST hyperplanes, so they usually
    collide into the same bucket -- an approximation, not a guarantee,
    which is exactly why this is an "approximate nearest neighbor" method
    and not an exact one."""

    def __init__(self, dim: int, n_bits: int = 10, probe_bits: int = 2, seed: int = 0):
        g = np.random.default_rng(seed)
        self.planes = g.normal(size=(n_bits, dim))  # random hyperplane normals
        self.n_bits = n_bits
        self.probe_bits = probe_bits

    def hash_bits(self, vectors: np.ndarray) -> np.ndarray:
        return (vectors @ self.planes.T > 0).astype(np.int8)  # (n, n_bits) of 0/1

    def build(self, vectors: np.ndarray) -> None:
        self.vectors = vectors
        bits = self.hash_bits(vectors)
        self.buckets: dict = defaultdict(list)
        for i, row in enumerate(bits):
            self.buckets[tuple(row)].append(i)

    def search(self, query: np.ndarray, k: int) -> np.ndarray:
        query_bits = tuple(self.hash_bits(query[None, :])[0])
        candidates = set(self.buckets.get(query_bits, []))

        # Multi-probe: a true near neighbor often lands on the WRONG side of
        # one or two hyperplanes purely by bad luck near a boundary, even
        # though it shares most bits with the query. Checking every bucket
        # within probe_bits flips (not just the exact match) catches those,
        # at the cost of examining more candidates.
        for n_flip in range(1, self.probe_bits + 1):
            for bits_to_flip in itertools.combinations(range(self.n_bits), n_flip):
                flipped = list(query_bits)
                for b in bits_to_flip:
                    flipped[b] = 1 - flipped[b]
                candidates.update(self.buckets.get(tuple(flipped), []))

        if not candidates:
            return np.array([], dtype=int)

        candidates = np.array(sorted(candidates))
        scores = self.vectors[candidates] @ query
        order = np.argsort(-scores)[:k]
        return candidates[order]


# ---------------------------------------------------------------------------
# method 3: IVF (Inverted File index), from scratch
# ---------------------------------------------------------------------------


def kmeans_cosine(vectors: np.ndarray, n_clusters: int, n_iters: int = 15, seed: int = 0) -> np.ndarray:
    """k-means for UNIT-NORM vectors, clustering by cosine similarity —
    assignment is argmax dot product, and centroids are renormalized back
    onto the unit sphere after every update so the next iteration's
    assignment stays a valid cosine comparison. Used by IVF, where the
    whole corpus already lives on the unit sphere."""
    g = np.random.default_rng(seed)
    centroids = vectors[g.choice(len(vectors), size=n_clusters, replace=False)].copy()
    for _ in range(n_iters):
        assignments = np.argmax(vectors @ centroids.T, axis=1)
        for c in range(n_clusters):
            members = vectors[assignments == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    return centroids


def kmeans_euclidean(vectors: np.ndarray, n_clusters: int, n_iters: int = 20, seed: int = 0) -> np.ndarray:
    """Ordinary k-means for arbitrary (not necessarily unit-norm)
    vectors — assignment and centroid updates are both plain Euclidean,
    with NO renormalization. Used by Product Quantization below, where
    each sub-vector slice has no reason to sit at unit length; forcing it
    there (as kmeans_cosine does) would corrupt the reconstruction."""
    g = np.random.default_rng(seed)
    centroids = vectors[g.choice(len(vectors), size=n_clusters, replace=False)].copy()
    for _ in range(n_iters):
        d2 = ((vectors[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=-1)
        assignments = np.argmin(d2, axis=1)
        for c in range(n_clusters):
            members = vectors[assignments == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)
    return centroids


class IVFIndex:
    """Cluster the corpus once at build time; at query time, only search
    inside the `nprobe` clusters whose centroid is closest to the query --
    skipping every vector in every other cluster entirely. nprobe is the
    direct recall/speed dial: nprobe=n_clusters degrades to brute force
    (perfect recall, no speedup); nprobe=1 is fastest but can miss
    neighbors sitting just across a cluster boundary."""

    def __init__(self, vectors: np.ndarray, n_clusters: int, seed: int = 0):
        self.vectors = vectors
        self.centroids = kmeans_cosine(vectors, n_clusters, seed=seed)
        assignments = np.argmax(vectors @ self.centroids.T, axis=1)
        self.inverted_lists = [np.where(assignments == c)[0] for c in range(n_clusters)]

    def search(self, query: np.ndarray, k: int, nprobe: int = 4) -> np.ndarray:
        nearest_clusters = np.argsort(-(self.centroids @ query))[:nprobe]
        candidates = np.concatenate([self.inverted_lists[c] for c in nearest_clusters])
        if len(candidates) == 0:
            return np.array([], dtype=int)
        scores = self.vectors[candidates] @ query
        order = np.argsort(-scores)[:k]
        return candidates[order]


# ---------------------------------------------------------------------------
# method 4: NSW (Navigable Small World graph) — HNSW's core mechanism
# minus the hierarchy
# ---------------------------------------------------------------------------


class NSWGraph:
    """Build a graph incrementally: each new vector connects to the M
    nearest nodes already in the graph, FOUND BY SEARCHING THE GRAPH
    ITSELF (greedy walk from an entry point, expanding the best
    unexplored neighbor each step) rather than by brute force. That
    self-referential bootstrapping is the actual trick behind HNSW --
    once enough nodes exist, greedy graph search reliably lands near the
    true answer without ever comparing against most of the corpus. HNSW
    adds a hierarchy of such graphs (coarse-to-fine) on top of exactly
    this; this is the single-layer version of that same mechanism."""

    def __init__(self, dim: int):
        self.vectors: list = []
        self.neighbors: list = []  # neighbors[i] = set of node indices connected to i

    def _greedy_search(self, query: np.ndarray, ef: int) -> list:
        if not self.vectors:
            return []
        entry = 0
        visited = {entry}
        candidates = [entry]
        improved = True
        while improved:
            improved = False
            scored = [(self.vectors[i] @ query, i) for i in candidates]
            scored.sort(reverse=True)
            frontier = [i for _, i in scored[:ef]]
            for node in frontier:
                for neighbor in self.neighbors[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        candidates.append(neighbor)
                        improved = True
        scored = sorted(((self.vectors[i] @ query, i) for i in candidates), reverse=True)
        return [i for _, i in scored]

    def insert(self, vector: np.ndarray, m: int = 8, ef: int = 16) -> None:
        idx = len(self.vectors)
        self.vectors.append(vector)
        self.neighbors.append(set())
        if idx == 0:
            return
        nearest = self._greedy_search(vector, ef)[:m]
        for other in nearest:
            self.neighbors[idx].add(other)
            self.neighbors[other].add(idx)  # undirected: lets later nodes discover this one too

    def search(self, query: np.ndarray, k: int, ef: int = 16) -> np.ndarray:
        return np.array(self._greedy_search(query, ef)[:k])


# ---------------------------------------------------------------------------
# method 5: Product Quantization — compression, not a search strategy
# ---------------------------------------------------------------------------


class ProductQuantizer:
    """Split each vector into m sub-vectors; run k-means independently on
    EACH sub-vector slice across the whole dataset; store every vector as
    m small integer codes (which centroid it's closest to, in each slice)
    instead of its full float array. A 32-dim float32 vector is 128
    bytes; encoded as 8 sub-vectors x 64 centroids (6 bits each), it's 6
    bytes -- a 21x compression. This, not a smarter search strategy, is
    what lets a service like Vertex AI Vector Search fit a billion-vector
    index in RAM.

    Using ONLY the reconstructed (lossy) vectors to rank gives mediocre
    top-k accuracy on its own -- fine distinctions between very similar
    vectors get blurred away by quantization. Real systems never stop
    there: they use the cheap compressed scan to produce a SHORTLIST
    (much larger than k, much smaller than the full corpus), then fetch
    the real, uncompressed vectors for just that shortlist and rerank
    exactly. search() below does exactly that two-stage pattern."""

    def __init__(self, dim: int, n_subvectors: int = 8, n_centroids: int = 64, seed: int = 0):
        assert dim % n_subvectors == 0
        self.n_subvectors = n_subvectors
        self.sub_dim = dim // n_subvectors
        self.n_centroids = n_centroids
        self.seed = seed

    def fit(self, vectors: np.ndarray) -> None:
        self.codebooks = []  # one (n_centroids, sub_dim) array per sub-vector slot
        for s in range(self.n_subvectors):
            sub = vectors[:, s * self.sub_dim : (s + 1) * self.sub_dim]
            self.codebooks.append(kmeans_euclidean(sub, self.n_centroids, seed=self.seed + s))

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        codes = np.zeros((len(vectors), self.n_subvectors), dtype=np.uint8)
        for s in range(self.n_subvectors):
            sub = vectors[:, s * self.sub_dim : (s + 1) * self.sub_dim]
            cb = self.codebooks[s]
            d2 = ((sub[:, None, :] - cb[None, :, :]) ** 2).sum(axis=-1)  # nearest centroid, Euclidean
            codes[:, s] = np.argmin(d2, axis=1)
        return codes

    def reconstruct(self, codes: np.ndarray) -> np.ndarray:
        parts = [self.codebooks[s][codes[:, s]] for s in range(self.n_subvectors)]
        return np.concatenate(parts, axis=1)

    def search(self, codes: np.ndarray, full_vectors: np.ndarray, query: np.ndarray, k: int, shortlist_m: int = 100) -> np.ndarray:
        approx_vectors = self.reconstruct(codes)
        approx_scores = approx_vectors @ query  # cheap pass over the WHOLE (compressed) corpus
        shortlist = np.argsort(-approx_scores)[:shortlist_m]

        exact_scores = full_vectors[shortlist] @ query  # exact rerank, but only on the shortlist
        return shortlist[np.argsort(-exact_scores)[:k]]


# ---------------------------------------------------------------------------
# comparison harness
# ---------------------------------------------------------------------------


def recall_at_k(approx_indices: np.ndarray, exact_indices: np.ndarray) -> float:
    if len(approx_indices) == 0:
        return 0.0
    return len(set(approx_indices.tolist()) & set(exact_indices.tolist())) / len(exact_indices)


def main():
    vectors, queries = make_dataset()
    print(f"dataset: {N_VECTORS} vectors, dim={DIM}, {N_QUERIES} queries, k={K}\n")

    print("=== Section 1: distance metrics ===")
    demo_distance_metrics()

    print("\n=== Section 2+: recall@k and speed vs. brute-force ground truth ===")

    exact_results = [brute_force_search(vectors, q, K) for q in queries]

    t0 = time.perf_counter()
    for q in queries:
        brute_force_search(vectors, q, K)
    brute_time = (time.perf_counter() - t0) / N_QUERIES
    print(f"{'exact (brute force)':<22} recall@k=1.000  avg query time={brute_time*1e3:.3f} ms  (ground truth)")

    lsh = SimHashLSH(DIM, n_bits=12)
    lsh.build(vectors)
    t0 = time.perf_counter()
    lsh_recalls = []
    for q, exact in zip(queries, exact_results):
        approx = lsh.search(q, K)
        lsh_recalls.append(recall_at_k(approx, exact))
    lsh_time = (time.perf_counter() - t0) / N_QUERIES
    print(f"{'LSH (12-bit hash)':<22} recall@k={np.mean(lsh_recalls):.3f}  avg query time={lsh_time*1e3:.3f} ms")

    ivf = IVFIndex(vectors, n_clusters=30)
    for nprobe in [1, 4, 10]:
        t0 = time.perf_counter()
        ivf_recalls = []
        for q, exact in zip(queries, exact_results):
            approx = ivf.search(q, K, nprobe=nprobe)
            ivf_recalls.append(recall_at_k(approx, exact))
        ivf_time = (time.perf_counter() - t0) / N_QUERIES
        print(
            f"{'IVF (nprobe=' + str(nprobe) + ')':<22} recall@k={np.mean(ivf_recalls):.3f}  avg query time={ivf_time*1e3:.3f} ms"
        )

    print("  building NSW graph (inserts one node at a time, searching the graph-so-far)...")
    nsw = NSWGraph(DIM)
    t0 = time.perf_counter()
    for v in vectors:
        nsw.insert(v, m=8, ef=16)
    build_time = time.perf_counter() - t0
    print(f"  NSW build time: {build_time:.2f}s for {N_VECTORS} nodes")

    t0 = time.perf_counter()
    nsw_recalls = []
    for q, exact in zip(queries, exact_results):
        approx = nsw.search(q, K, ef=16)
        nsw_recalls.append(recall_at_k(approx, exact))
    nsw_time = (time.perf_counter() - t0) / N_QUERIES
    print(f"{'NSW graph':<22} recall@k={np.mean(nsw_recalls):.3f}  avg query time={nsw_time*1e3:.3f} ms")

    pq = ProductQuantizer(DIM, n_subvectors=8, n_centroids=64)
    pq.fit(vectors)
    codes = pq.encode(vectors)
    original_bytes = vectors.nbytes / N_VECTORS
    compressed_bytes = codes.nbytes / N_VECTORS
    print(
        f"  PQ compression: {original_bytes:.0f}B -> {compressed_bytes:.0f}B per vector "
        f"({original_bytes/compressed_bytes:.0f}x smaller)"
    )
    for shortlist_m in [10, 30, 100]:
        t0 = time.perf_counter()
        pq_recalls = []
        for q, exact in zip(queries, exact_results):
            approx = pq.search(codes, vectors, q, K, shortlist_m=shortlist_m)
            pq_recalls.append(recall_at_k(approx, exact))
        pq_time = (time.perf_counter() - t0) / N_QUERIES
        print(
            f"{'PQ (shortlist=' + str(shortlist_m) + ')':<22} recall@k={np.mean(pq_recalls):.3f}  "
            f"avg query time={pq_time*1e3:.3f} ms  (exact-reranked {shortlist_m}/{N_VECTORS} candidates)"
        )


if __name__ == "__main__":
    main()
