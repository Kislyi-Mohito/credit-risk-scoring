"""Формулы риска и метрики качества модели."""
import numpy as np
from sklearn.metrics import roc_curve


def expected_loss(pd_: float, lgd: float, ead: float) -> float:
    """Ожидаемые потери: EL = PD * LGD * EAD."""
    if not (0 <= pd_ <= 1 and 0 <= lgd <= 1):
        raise ValueError("PD и LGD должны быть в диапазоне [0, 1]")
    if ead < 0:
        raise ValueError("EAD не может быть отрицательной")
    return pd_ * lgd * ead


def portfolio_expected_loss(pd_scores, ead, lgd: float) -> float:
    """Ожидаемые потери портфеля: сумма PD_i * LGD * EAD_i."""
    return float(np.sum(np.asarray(pd_scores) * lgd * np.asarray(ead)))


def gini_from_auc(auc: float) -> float:
    """Gini = 2 * AUC - 1."""
    return 2 * auc - 1


def ks_statistic(y_true, y_score) -> float:
    """KS: максимальная разница между долей «плохих» и долей «хороших», попавших выше порога."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def profit_at_threshold(y_true, pd_scores, loan_amounts, threshold: float,
                        revenue_rate: float, lgd: float) -> float:
    """Прибыль при пороге одобрения.

    Одобряем заёмщиков с PD < threshold. Вернувший кредит приносит revenue_rate * сумма
    (процентный доход), дефолтный приводит к потере lgd * сумма.
    """
    y = np.asarray(y_true)
    pd_arr = np.asarray(pd_scores)
    amount = np.asarray(loan_amounts, dtype=float)
    approved = pd_arr < threshold
    income = revenue_rate * amount[approved & (y == 0)].sum()
    loss = lgd * amount[approved & (y == 1)].sum()
    return float(income - loss)


def profit_curve(y_true, pd_scores, loan_amounts, thresholds, revenue_rate: float, lgd: float):
    """Прибыль для набора порогов (для графика и выбора лучшего порога)."""
    return [profit_at_threshold(y_true, pd_scores, loan_amounts, t, revenue_rate, lgd)
            for t in thresholds]
