# Minimal K8s deployment (MASTER_SPEC Phase 6)

Scope: a deployment-story artifact, not a production platform. API + Redis run in-cluster;
Kafka/Postgres/MLflow stay on docker-compose for local work (running Kafka in kind adds
operational depth the project doesn't need — justify the cut in WRITEUP.md).

```bash
kind create cluster --name streamrank
docker build -t streamrank-api:local .
kind load docker-image streamrank-api:local --name streamrank
# point serving.yaml image: at streamrank-api:local for local runs
kubectl apply -k k8s/
kubectl -n streamrank get pods          # both Ready
kubectl -n streamrank port-forward svc/streamrank-api 8000:80
curl localhost:8000/healthz
```

Phase 6 acceptance evidence to capture:
- `kubectl get pods` with passing readiness/liveness
- the graceful-degradation demo: `kubectl delete pod` on the ranker dependency / stop Redis,
  show `/recommend` still serving with `policy.fallbacks` non-empty
- HPA scaling under the k6 load test
