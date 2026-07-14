"""Phase 7 gate-decision tests: strict-AND promotion logic."""

from streamrank.ops.retrain_gate import gate_decision


def test_registers_only_when_beating_both_metrics():
    inc = {"NDCG@10": 0.70, "AUC": 0.84}
    ok, deltas = gate_decision(inc, {"NDCG@10": 0.72, "AUC": 0.85})
    assert ok and deltas["NDCG@10"] > 0 and deltas["AUC"] > 0


def test_rejects_on_single_metric_regression():
    inc = {"NDCG@10": 0.70, "AUC": 0.84}
    ok, _ = gate_decision(inc, {"NDCG@10": 0.75, "AUC": 0.83})  # AUC regressed
    assert not ok
    ok, _ = gate_decision(inc, {"NDCG@10": 0.69, "AUC": 0.90})  # NDCG regressed
    assert not ok


def test_rejects_on_tie():
    inc = {"NDCG@10": 0.70, "AUC": 0.84}
    ok, _ = gate_decision(inc, {"NDCG@10": 0.70, "AUC": 0.85})  # tie is not a win
    assert not ok
