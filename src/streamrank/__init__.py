"""StreamRank: production-grade short-form video recommender."""

# faiss and torch each bundle their own libomp; co-loading both in one process triggers a
# macOS OpenMP double-init segfault (OMP Error #15). Set before either imports. This only
# matters because the local monolith co-locates retrieval (faiss) and ranking (torch) in one
# process; the production architecture runs them as separate services (writeup note).
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
