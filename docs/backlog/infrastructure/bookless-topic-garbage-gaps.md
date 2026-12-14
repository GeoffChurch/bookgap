# A topic with no books gets garbage gaps (faiss 1.14.3, empty-index search)

A topic with no books should have gaps of infinite radius: the nearest-book distance has no book to reach, so every k-ball should hold all of the topic's articles.
It does not.
`build_kball_candidates` (`bookgap/llm/gap_algorithms/deflation_strategies.py`) searches the topic's book index with all of its articles in one batch, and the book index is empty.
faiss-cpu 1.14.3, the version `uv.lock` pins, returns the proper sentinels for an empty `IndexFlat` (distance `3.4028235e+38`, id `-1`) for small batches, but once `nq * d` selects its BLAS path (between 256 and 511 queries at d = 374) it returns the caller's buffers untouched: NaN or arbitrary distances and garbage ids.
The radii, and so the k-balls, are garbage.

The paper's one such topic is T13567, AI and Multimedia in Education (1,153 articles, no books).
Its October 2026 runs produced gaps of 895 to 903 articles, nearly constant across radius fractions because no real radius was involved; rerunning the same code today gives k-balls of 0 or 1 articles.
Nothing the paper reports depends on it: the topic is left out of every per-topic statistic (`artifacts_scripts.common.topics_with_books`, 7afaa53), and the paper evaluates on the 76 topics with books.
The proposal gap percentile is unaffected elsewhere, since it queries one proposal at a time against a non-empty book index.

Upstream fixed it in 2832ac3f67, "Fix empty-index BLAS search results" (facebookresearch/faiss#5528, closing #3830), first released in v1.15.1 (2026-09-16).

## Fix

- Guard first, whatever the faiss version: skip topics without books before gap search, by the same rule as `topics_with_books` (a gap is measured against books, so a bookless topic has none to find), or refuse an empty landmark index in `kballs_with` (`bookgap/index.py`) so the failure is loud.
- Then upgrade faiss-cpu to 1.15.1 or later.
  The upgrade may move HNSW results on other topics, so after it, check that the paper's runs still reproduce (`artifacts_scripts/paper/regen_sweep.py`, `make artifacts` in the paper repo) before treating any regenerated number as comparable.

Reproduction, needing nothing from the corpus:

```python
import numpy as np, faiss
idx = faiss.IndexFlatL2(374)
X = np.random.default_rng(0).standard_normal((1153, 374)).astype(np.float32)
for nq in (256, 511, 1153):
    D, I = idx.search(X[:nq], 1)
    print(nq, (I == -1).all() and (D == np.float32(3.4028235e38)).all())   # True, False, False on 1.14.3
```
