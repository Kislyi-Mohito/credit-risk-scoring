"""Подготовка признаков, обучение модели и оценка качества."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL, NUMERIC, TARGET
from src.risk import gini_from_auc, ks_statistic

RANDOM_STATE = 42


def split(df: pd.DataFrame, test_size: float = 0.25):
    """Разбиение со стратификацией: доля дефолтов в train и test одинаковая."""
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def build_model() -> Pipeline:
    """Пропуски -> медиана / самое частое, числа масштабируем, категории one-hot, затем логистическая регрессия."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


def evaluate(y_true, pd_scores, threshold: float = 0.5) -> dict:
    """Метрики качества. Accuracy приводится вместе с долей «все вернут», чтобы видеть, почему она вводит в заблуждение."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(pd_scores) >= threshold).astype(int)
    auc = roc_auc_score(y_true, pd_scores)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "roc_auc": float(auc),
        "gini": float(gini_from_auc(auc)),
        "ks": ks_statistic(y_true, pd_scores),
        "accuracy": float(accuracy_score(y_true, pred)),
        "baseline_accuracy_all_good": float(1 - y_true.mean()),
        "default_rate": float(y_true.mean()),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
