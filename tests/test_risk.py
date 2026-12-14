import numpy as np
import pytest

from src.risk import (expected_loss, gini_from_auc, ks_statistic,
                      portfolio_expected_loss, profit_at_threshold)


def test_expected_loss_basic():
    assert expected_loss(0.1, 0.5, 1000) == pytest.approx(50)


@pytest.mark.parametrize("pd_, lgd, ead", [(-0.1, 0.5, 100), (1.1, 0.5, 100), (0.1, 1.5, 100), (0.1, 0.5, -1)])
def test_expected_loss_invalid_input(pd_, lgd, ead):
    with pytest.raises(ValueError):
        expected_loss(pd_, lgd, ead)


def test_expected_loss_zero_pd():
    assert expected_loss(0, 0.5, 1000) == 0


def test_portfolio_expected_loss():
    assert portfolio_expected_loss([0.1, 0.2], [1000, 500], lgd=0.5) == pytest.approx(0.1 * 0.5 * 1000 + 0.2 * 0.5 * 500)


def test_gini_from_auc():
    assert gini_from_auc(0.5) == 0
    assert gini_from_auc(1.0) == 1
    assert gini_from_auc(0.8) == pytest.approx(0.6)


def test_ks_perfect_separation():
    assert ks_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_ks_random_is_low():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    assert ks_statistic(y, rng.random(5000)) < 0.1


def test_profit_threshold_zero_approves_nobody():
    assert profit_at_threshold([0, 1], [0.1, 0.9], [1000, 1000], threshold=0.0, revenue_rate=0.1, lgd=0.5) == 0


def test_profit_counts_income_and_loss():
    # одобрены оба: хороший даёт 0.1*1000=100, плохой теряет 0.5*1000=500
    p = profit_at_threshold([0, 1], [0.1, 0.2], [1000, 1000], threshold=0.5, revenue_rate=0.1, lgd=0.5)
    assert p == pytest.approx(100 - 500)


def test_profit_excludes_risky_borrowers():
    # порог 0.15 отсекает плохого (PD 0.2), остаётся только доход от хорошего
    p = profit_at_threshold([0, 1], [0.1, 0.2], [1000, 1000], threshold=0.15, revenue_rate=0.1, lgd=0.5)
    assert p == pytest.approx(100)
