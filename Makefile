# StreamRank — one command per pipeline stage (MASTER_SPEC rule 9: reproducibility)
.PHONY: up down data eda train-retrieval index train-ranker train-baseline serve replay \
        eval-retrieval eval-ranking ope ab-sim latency drift demo test lint

up:            ## infra: kafka, redis, postgres, mlflow, prometheus, grafana
	docker compose up -d

down:
	docker compose down

data:          ## ingest KuaiRec -> parquet + chronological split (asserts no leakage)
	python -m streamrank.data.ingest --config config/data.yaml
	python -m streamrank.data.split --config config/data.yaml

eda:
	python -m streamrank.data.eda --out artifacts/eda/

download:      ## fetch KuaiRec from Zenodo into data/raw/
	mkdir -p data/raw && cd data/raw && \
	curl -L --retry 3 -o KuaiRec.zip https://zenodo.org/records/18164998/files/KuaiRec.zip && \
	unzip -o -q KuaiRec.zip

migrate:       ## apply db/*.sql to the compose postgres
	for f in db/*.sql; do docker compose exec -T postgres psql -U streamrank -d streamrank -v ON_ERROR_STOP=1 -f - < $$f; done

baseline-table: ## Phase 0 acceptance: metrics harness on random + baselines
	python -m streamrank.metrics.harness --out artifacts/phase0_baseline_table.md

train-retrieval:
	python -m streamrank.retrieval.train --config config/retrieval.yaml

index:         ## export item embeddings -> FAISS IVF-PQ sweep + recall/latency/size curves
	python -m streamrank.retrieval.build_index --config config/retrieval.yaml

ranking-features:
	python -m streamrank.ranking.features

train-baseline: ## LightGBM ranking baseline (mandatory comparator)
	python -m streamrank.ranking.train_lgbm --run-name lgbm

train-ranker:  ## SeqRank main + K1 (mean encoder) + K3 (BCE-only) ablations
	python -m streamrank.ranking.train_seqrank --run-name main
	python -m streamrank.ranking.train_seqrank --run-name k1_mean --encoder mean
	python -m streamrank.ranking.train_seqrank --run-name k3_bce_only --lambda-ce 0

serve:  ## serving ranker = mixed-negatives model (funnel-calibrated; see ranking_benchmark.md)
	RANKER_RUN=main_mixneg uvicorn streamrank.serving.app:app --host 0.0.0.0 --port 8000

replay:        ## replay logged interactions through Kafka (speed x60 default)
	python -m streamrank.streaming.replay --speed 60

consumer:      ## online-features consumer: Kafka -> Redis
	python -m streamrank.streaming.consumer

throughput:    ## Phase 3 acceptance: events/s + feature-read p99 + kill/restart
	python -m streamrank.streaming.bench --events 200000

eval-retrieval:
	python -m streamrank.eval.retrieval --split test --k 100 500

eval-ranking:
	python -m streamrank.eval.ranking --split test --candidates oracle funnel

ope:           ## Phase 4: Pareto + ε-LinUCB sim + IPS/SNIPS/DR w/ oracle agreement
	python -m streamrank.eval.ope --bootstrap 1000

learnability:  ## probe: is the contextual headroom reachable from context features?
	python -m streamrank.bandit.learnability

ab-sim:        ## Phase 5: paired A/B on oracle users w/ BCa CI + MDE
	python -m streamrank.eval.ab_sim --a bandit --b balanced --bootstrap 1000

latency:
	python -m streamrank.eval.latency --requests 2000 --concurrency 16

drift:         ## Phase 5: PSI/KL drift (control + injected shift, two-sided acceptance)
	python -m streamrank.eval.drift --inject-shift 8 --shift-boost 6

demo:
	streamlit run demo/app.py

test:
	pytest tests/ -q

lint:
	ruff check src/ tests/

observability: ## render live dashboard panels from Prometheus -> committed figure
	python -m streamrank.observability.snapshot

degradation:   ## Phase 6: fault-inject each dependency, assert fallback ladder holds
	python -m streamrank.serving.degradation_demo

image:         ## build the serving Docker image (bakes trained models)
	docker build -t streamrank-api:local .

kind-up:       ## create a kind cluster, load the image, apply manifests
	kind create cluster --name streamrank || true
	kind load docker-image streamrank-api:local --name streamrank
	kubectl apply -k k8s/
	kubectl -n streamrank rollout status deploy/streamrank-api --timeout=120s

kind-down:
	kind delete cluster --name streamrank

load-test:     ## k6 open-loop load test (coordinated-omission-aware)
	k6 run -e BASE=http://localhost:8000 k8s/load_test.js

retrain-gate:  ## Phase 7b: drift trigger -> fixed-budget retrain -> gate vs incumbent
	python -m streamrank.ops.retrain_gate
