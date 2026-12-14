"""Полный пайплайн одной командой: python run_pipeline.py

Данные -> модель -> метрики -> ожидаемые потери -> выбор порога -> графики и отчёт в reports/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src.data import TARGET, load_data
from src.model import build_model, evaluate, split
from src.risk import portfolio_expected_loss, profit_curve

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

# Допущения (меняй и смотри, как меняется результат)
LGD = 0.45            # доля потерь при дефолте
REVENUE_RATE = 0.12   # процентный доход с суммы кредита по вернувшим заёмщикам


def main() -> dict:
    REPORTS.mkdir(exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = split(df)

    model = build_model().fit(X_train, y_train)
    pd_test = model.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, pd_test)

    ead = X_test["loan_amount"].to_numpy()
    el_model = portfolio_expected_loss(pd_test, ead, LGD)
    el_actual = float(LGD * ead[y_test.to_numpy() == 1].sum())

    thresholds = np.round(np.arange(0.02, 0.51, 0.01), 2)
    profits = profit_curve(y_test, pd_test, ead, thresholds, REVENUE_RATE, LGD)
    best_i = int(np.argmax(profits))
    approve_all = profit_curve(y_test, pd_test, ead, [1.01], REVENUE_RATE, LGD)[0]
    best_t = float(thresholds[best_i])
    best_share = float((pd_test < best_t).mean())

    # Графики
    fpr, tpr, _ = roc_curve(y_test, pd_test)
    plt.figure(figsize=(5, 4)); plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray"); plt.xlabel("Доля ложных срабатываний")
    plt.ylabel("Доля найденных дефолтов"); plt.title("ROC-кривая"); plt.legend(); plt.tight_layout()
    plt.savefig(REPORTS / "roc.png", dpi=120); plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(pd_test[y_test.to_numpy() == 0], bins=30, alpha=0.6, label="вернули")
    plt.hist(pd_test[y_test.to_numpy() == 1], bins=30, alpha=0.6, label="дефолт")
    plt.xlabel("Предсказанная вероятность дефолта (PD)"); plt.ylabel("Заёмщиков")
    plt.title("Распределение PD"); plt.legend(); plt.tight_layout()
    plt.savefig(REPORTS / "pd_distribution.png", dpi=120); plt.close()

    plt.figure(figsize=(6, 4)); plt.plot(thresholds, np.array(profits) / 1e6)
    plt.axvline(best_t, color="red", linestyle="--", label=f"лучший порог {best_t:.2f}")
    plt.xlabel("Порог одобрения (одобряем, если PD меньше порога)")
    plt.ylabel("Прибыль, млн руб."); plt.title("Прибыль и порог"); plt.legend(); plt.tight_layout()
    plt.savefig(REPORTS / "profit_vs_threshold.png", dpi=120); plt.close()

    result = {
        "rows": int(len(df)), "default_rate": float(df[TARGET].mean()),
        "metrics": metrics, "assumptions": {"lgd": LGD, "revenue_rate": REVENUE_RATE},
        "expected_loss_model": el_model, "expected_loss_actual": el_actual,
        "best_threshold": best_t, "best_profit": float(profits[best_i]),
        "approve_share_at_best": best_share, "profit_approve_all": float(approve_all),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Строк: {result['rows']}, доля дефолтов: {result['default_rate']:.1%}")
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}, Gini: {metrics['gini']:.3f}, KS: {metrics['ks']:.3f}")
    print(f"Accuracy при пороге 0.5: {metrics['accuracy']:.3f} "
          f"(если всем говорить 'вернёт': {metrics['baseline_accuracy_all_good']:.3f})")
    print(f"Ожидаемые потери по модели: {el_model:,.0f} руб., фактические: {el_actual:,.0f} руб.")
    print(f"Лучший порог: {best_t:.2f}, одобряем {best_share:.0%} заявок, прибыль {profits[best_i]:,.0f} руб.")
    print(f"Прибыль, если одобрять всех: {approve_all:,.0f} руб.")
    print(f"Графики и metrics.json сохранены в {REPORTS}")
    return result


if __name__ == "__main__":
    main()
