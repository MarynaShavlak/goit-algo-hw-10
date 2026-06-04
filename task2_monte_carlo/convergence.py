"""Збіжність методу Монте-Карло: як похибка спадає зі зростанням кількості точок.

Для кожного n проганяємо обидва методи кілька разів і усереднюємо абсолютну
похибку відносно точного значення 8/3. Друкуємо таблицю; якщо є matplotlib —
зберігаємо графік convergence.png (лог-лог шкала).
"""

import numpy as np

from main import A, B, f, exact_integral, monte_carlo_area, monte_carlo_mean

N_VALUES = [100, 1_000, 10_000, 100_000, 1_000_000]
TRIALS = 20
SEED = 123


def main() -> None:
    rng = np.random.default_rng(SEED)
    exact = exact_integral(A, B)

    # Прямокутник для «влучив-промахнувся» рахуємо один раз і передаємо далі.
    y_max = float(f(np.linspace(A, B, 1000)).max()) * 1.01

    area_err, mean_err = [], []
    print(f"{'n':>9} | {'площа, |похибка|':>18} | {'середнє, |похибка|':>20}")
    print("-" * 54)
    for n in N_VALUES:
        ae = np.mean([abs(monte_carlo_area(f, A, B, n, rng, y_max).estimate - exact)
                      for _ in range(TRIALS)])
        me = np.mean([abs(monte_carlo_mean(f, A, B, n, rng)[0] - exact)
                      for _ in range(TRIALS)])
        area_err.append(ae)
        mean_err.append(me)
        print(f"{n:>9} | {ae:>18.6f} | {me:>20.6f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ns = np.array(N_VALUES, dtype=float)
        plt.figure(figsize=(8, 5))
        plt.plot(ns, area_err, "o-", color="tab:blue", label="влучив-промахнувся")
        plt.plot(ns, mean_err, "s-", color="tab:green", label="середнє значення")
        # Орієнтир ∝ 1/√n, прив'язаний до першої точки методу площі.
        ref = area_err[0] * np.sqrt(ns[0] / ns)
        plt.plot(ns, ref, "--", color="gray", alpha=0.7, label="орієнтир ∝ 1/√n")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Кількість точок n (лог. шкала)")
        plt.ylabel("Середня |похибка| (лог. шкала)")
        plt.title("Збіжність методу Монте-Карло")
        plt.grid(True, which="both", ls="--", alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.savefig("convergence.png")
        print("\nЗбережено графік convergence.png")
    except ImportError:
        print("\nmatplotlib не встановлено — графік пропущено.")


if __name__ == "__main__":
    main()
