"""Phase 5 tests: BCa bootstrap CI correctness, PSI/KL drift math."""

import numpy as np
import pytest

from streamrank.eval.ab_sim import bca_ci
from streamrank.eval.drift import kl_divergence, psi


def test_bca_ci_brackets_true_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1.0, 800)
    theta, lo, hi = bca_ci(x, n_boot=800, seed=1)
    assert theta == pytest.approx(x.mean())
    assert lo < x.mean() < hi
    assert lo < 0.5 < hi                      # true mean inside 95% CI


def test_bca_ci_detects_nonzero_effect():
    rng = np.random.default_rng(2)
    x = rng.normal(0.4, 0.5, 1000)            # clearly positive
    _, lo, hi = bca_ci(x, n_boot=800, seed=3)
    assert lo > 0                             # CI excludes 0


def test_psi_zero_for_identical_distributions():
    ref = np.random.default_rng(0).normal(size=5000)
    assert psi(ref, ref.copy()) == pytest.approx(0.0, abs=1e-6)


def test_psi_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    small = psi(ref, rng.normal(0.2, 1, 5000))
    large = psi(ref, rng.normal(1.5, 1, 5000))
    assert 0 < small < large
    assert large > 0.2                        # a 1.5σ shift clears the alert threshold


def test_kl_zero_for_identical_and_positive_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert kl_divergence(ref, ref.copy()) == pytest.approx(0.0, abs=1e-6)
    assert kl_divergence(ref, rng.normal(1.0, 1, 5000)) > 0.05
