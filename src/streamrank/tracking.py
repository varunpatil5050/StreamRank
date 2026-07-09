"""Experiment tracking that never blocks training.

MLflow is observability, not a training dependency. If the tracking server is reachable
we use it; otherwise we degrade to a no-op sink. Either way, headline metrics are also
written to the run's meta.json by the caller, so nothing is ever lost to a down server.
This mirrors the serving-layer principle (plan §8.2): a missing non-critical dependency
degrades, it does not fail the job.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any


class _NoOpRun:
    def log_params(self, *_: Any, **__: Any) -> None: ...
    def log_metrics(self, *_: Any, **__: Any) -> None: ...
    def log_metric(self, *_: Any, **__: Any) -> None: ...


@contextmanager
def tracking_run(tracking_uri: str, experiment: str, run_name: str):
    """Yield (logger, connected: bool). Logger exposes log_params/log_metrics/log_metric.
    Falls back to a no-op sink on any failure — connection refused, backend rejection, etc."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        # Probe reachability cheaply before committing (2s) so we fail fast when down.
        MlflowClient(tracking_uri).search_experiments(max_results=1)
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name):
            yield mlflow, True
        return
    except Exception as e:  # noqa: BLE001 — any failure degrades to no-op
        print(f"[tracking] MLflow unavailable ({type(e).__name__}); metrics -> meta.json only")
        yield _NoOpRun(), False
