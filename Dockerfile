# StreamRank serving image (Phase 6). Multi-stage: build deps in a fat layer, copy only
# what serving needs into a slim runtime. CPU-only torch (serving is TorchScript on CPU).
FROM python:3.11-slim AS build
WORKDIR /app
# resilient pip: this build environment has flaky PyPI throughput (downloads stall to
# ~50 kB/s), so give slow layers room to finish instead of timing out mid-download
ENV PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1
COPY pyproject.toml ./
COPY src ./src
# serving deps (torch already present); faiss NOT needed — serving uses the numpy
# ExactIndex, so the image stays slim and OpenMP-clean. Split into small layers so a
# corrupted download over this flaky network only re-fetches one group, and BuildKit
# caches the groups that already succeeded.
RUN pip install numpy pyarrow pyyaml
RUN pip install polars
RUN pip install scipy lightgbm
RUN pip install fastapi "uvicorn[standard]" redis prometheus-client confluent-kafka
RUN pip install --no-deps -e .

FROM python:3.11-slim AS runtime
WORKDIR /app
ENV KMP_DUPLICATE_LIB_OK=TRUE PYTHONUNBUFFERED=1 MODEL_DIR=/app/models
# libgomp for lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=build /usr/local/bin /usr/local/bin
COPY src ./src
COPY config ./config
# bake trained artifacts the funnel loads at startup (retriever, ranker, bandit)
COPY models/retrieval/serving ./models/retrieval/serving
COPY models/ranking/main_mixneg ./models/ranking/main_mixneg
COPY models/bandit/linucb.npz models/bandit/linucb.json models/bandit/context_norm.npz ./models/bandit/
COPY data/processed/ranking/sequences.npz data/processed/ranking/item_table.parquet \
     data/processed/ranking/cat_affinity.npy data/processed/ranking/meta.json \
     ./data/processed/ranking/
COPY data/processed/retrieval/item_features.parquet ./data/processed/retrieval/
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD curl -fs http://localhost:8000/healthz || exit 1
ENV RANKER_RUN=main_mixneg
CMD ["uvicorn", "streamrank.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
