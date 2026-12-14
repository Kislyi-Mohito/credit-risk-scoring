import numpy as np

from src.data import CATEGORICAL, NUMERIC, TARGET, generate_synthetic
from src.model import build_model, evaluate, split


def test_synthetic_is_reproducible():
    a = generate_synthetic(500, seed=1)
    b = generate_synthetic(500, seed=1)
    assert a.equals(b)


def test_synthetic_columns_and_target():
    df = generate_synthetic(500)
    assert set(NUMERIC + CATEGORICAL + [TARGET]) <= set(df.columns)
    assert set(df[TARGET].unique()) <= {0, 1}


def test_synthetic_has_missing_values():
    assert generate_synthetic(2000).isna().any().any()


def test_default_rate_is_realistic():
    assert 0.05 < generate_synthetic(5000)[TARGET].mean() < 0.25


def test_split_is_stratified():
    df = generate_synthetic(2000)
    _, _, y_train, y_test = split(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_model_beats_random():
    df = generate_synthetic(3000)
    X_train, X_test, y_train, y_test = split(df)
    scores = build_model().fit(X_train, y_train).predict_proba(X_test)[:, 1]
    assert evaluate(y_test, scores)["roc_auc"] > 0.7


def test_model_handles_missing_values():
    df = generate_synthetic(1000)
    X_train, X_test, y_train, _ = split(df)
    scores = build_model().fit(X_train, y_train).predict_proba(X_test)[:, 1]
    assert not np.isnan(scores).any()


def test_evaluate_shows_accuracy_trap():
    y = np.array([0] * 90 + [1] * 10)
    res = evaluate(y, np.zeros(100))          # модель всем говорит "вернёт"
    assert res["accuracy"] == 0.9             # accuracy высокая...
    assert res["confusion"]["tp"] == 0        # ...но ни одного дефолта не найдено
