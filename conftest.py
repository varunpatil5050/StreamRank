"""pytest bootstrap. Set the OpenMP workaround before any test module imports torch/faiss
(a test file may `import torch` above `import streamrank`, so the package __init__ isn't a
sufficient guard for the test process). See streamrank/__init__.py for the rationale."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
