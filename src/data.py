"""Данные для проекта.

По умолчанию используется СИНТЕТИЧЕСКИЙ набор: проект запускается без скачивания файлов.
Если положить настоящий набор в data/credit.csv (с колонкой `default`), он будет
использован вместо синтетического (см. load_data).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "credit.csv"
TARGET = "default"

NUMERIC = ["age", "income", "loan_amount", "term_months", "employment_years",
           "prev_loans", "delays_12m", "payment_to_income"]
CATEGORICAL = ["purpose", "housing"]


def generate_synthetic(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Генерирует вымышленных заёмщиков. Вероятность дефолта задаётся формулой
    (логистическая функция от признаков + шум), поэтому у модели есть что находить."""
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 70, n)
    income = rng.lognormal(mean=11.0, sigma=0.5, size=n).round(-2)            # доход в месяц, руб.
    loan_amount = rng.lognormal(mean=12.3, sigma=0.7, size=n).round(-3)       # сумма кредита, руб.
    term_months = rng.choice([6, 12, 24, 36, 48, 60], size=n, p=[0.1, 0.2, 0.25, 0.2, 0.15, 0.1])
    employment_years = np.minimum(rng.gamma(2.0, 3.0, size=n), age - 18).round(1)
    prev_loans = rng.poisson(1.5, size=n)
    delays_12m = rng.poisson(0.4, size=n)
    purpose = rng.choice(["consumer", "car", "education", "repair", "business"], size=n,
                         p=[0.4, 0.2, 0.1, 0.15, 0.15])
    housing = rng.choice(["own", "rent", "family"], size=n, p=[0.4, 0.35, 0.25])

    payment_to_income = (loan_amount / term_months) / income

    z = (-3.6
         + 3.2 * np.clip(payment_to_income, 0, 1.5)
         + 0.55 * delays_12m
         - 0.05 * employment_years
         - 0.012 * (age - 40)
         + 0.04 * prev_loans
         + np.where(purpose == "business", 0.45, 0.0)
         + np.where(purpose == "education", 0.2, 0.0)
         + np.where(housing == "rent", 0.3, 0.0)
         + rng.normal(0, 0.5, size=n))
    prob = 1 / (1 + np.exp(-z))
    default = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame({
        "age": age, "income": income, "loan_amount": loan_amount, "term_months": term_months,
        "employment_years": employment_years, "prev_loans": prev_loans, "delays_12m": delays_12m,
        "payment_to_income": payment_to_income.round(4), "purpose": purpose, "housing": housing,
        TARGET: default,
    })
    # Немного пропусков, чтобы показать их обработку
    df.loc[rng.random(n) < 0.03, "income"] = np.nan
    df.loc[rng.random(n) < 0.02, "employment_years"] = np.nan
    return df


def load_data(path: Path = DATA_PATH, n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Настоящий набор из data/credit.csv, если он есть, иначе синтетический."""
    if Path(path).exists():
        return pd.read_csv(path)
    return generate_synthetic(n, seed)
