"""Property + fixture tests for the metrics module (MASTER_SPEC rule 8: a bug here
silently corrupts every result in the project)."""

import math

import numpy as np
import pytest

from streamrank.metrics import map_at_k, mrr_at_k, ndcg_at_k, ndcg_binary_at_k, recall_at_k


def test_perfect_ranking_ndcg_is_1():
    ranked = [[1, 2, 3, 4, 5]]
    gains = [{1: 3.0, 2: 2.0, 3: 1.0}]
    assert ndcg_at_k(ranked, gains, 5) == pytest.approx(1.0)


def test_perfect_binary_ranking_all_metrics_are_1():
    ranked = [[7, 8, 9, 1, 2]]
    rel = [{7, 8, 9}]
    assert recall_at_k(ranked, rel, 5) == pytest.approx(1.0)
    assert ndcg_binary_at_k(ranked, rel, 5) == pytest.approx(1.0)
    assert mrr_at_k(ranked, rel, 5) == pytest.approx(1.0)
    assert map_at_k(ranked, rel, 5) == pytest.approx(1.0)


def test_recall_monotone_in_k():
    rng = np.random.default_rng(0)
    ranked = [rng.permutation(200).tolist() for _ in range(30)]
    rel = [set(rng.choice(200, size=10, replace=False).tolist()) for _ in range(30)]
    values = [recall_at_k(ranked, rel, k) for k in (5, 10, 50, 100, 200)]
    assert all(a <= b + 1e-12 for a, b in zip(values, values[1:], strict=False))


def test_recall_denominator_is_relevant_count():
    # 1 hit in top-2 out of 4 relevant -> 0.25
    assert recall_at_k([[1, 50]], [{1, 2, 3, 4}], 2) == pytest.approx(0.25)


def test_irrelevant_tail_permutation_invariance():
    ranked_a = [[1, 9, 8, 7, 6]]
    ranked_b = [[1, 6, 7, 8, 9]]  # same relevant positions, tail permuted
    rel = [{1}]
    for fn in (recall_at_k, ndcg_binary_at_k, mrr_at_k, map_at_k):
        assert fn(ranked_a, rel, 5) == pytest.approx(fn(ranked_b, rel, 5))


def test_ndcg_hand_computed_graded():
    # ranking [b, a]; gains a=3, b=1.
    # DCG = 1/log2(2) + 3/log2(3); IDCG = 3/log2(2) + 1/log2(3)
    dcg = 1 / math.log2(2) + 3 / math.log2(3)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k([["b", "a"]], [{"a": 3.0, "b": 1.0}], 2) == pytest.approx(dcg / idcg)


def test_mrr_hand_computed():
    # first relevant at position 3 -> 1/3
    assert mrr_at_k([[5, 6, 1, 2]], [{1, 2}], 4) == pytest.approx(1 / 3)


def test_map_hand_computed():
    # relevant {1,2}: hits at pos1 (prec 1/1) and pos3 (prec 2/3); AP = (1 + 2/3)/2
    assert map_at_k([[1, 9, 2, 8]], [{1, 2}], 4) == pytest.approx((1 + 2 / 3) / 2)


def test_users_without_relevant_items_are_excluded():
    ranked = [[1, 2], [3, 4]]
    rel = [{1}, set()]  # second user undefined -> excluded, not counted as 0
    assert recall_at_k(ranked, rel, 2) == pytest.approx(1.0)


def test_all_users_empty_raises():
    with pytest.raises(ValueError):
        recall_at_k([[1, 2]], [set()], 2)


def test_k_must_be_positive():
    for fn in (recall_at_k, ndcg_binary_at_k, mrr_at_k, map_at_k):
        with pytest.raises(ValueError):
            fn([[1]], [{1}], 0)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        recall_at_k([[1], [2]], [{1}], 1)
