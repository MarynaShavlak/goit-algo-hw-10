"""Порівняння швидкодії: жадібний алгоритм проти динамічного програмування.

Друкує таблицю середнього часу для зростаючих сум; якщо стоїть matplotlib,
додатково зберігає графік benchmark.png (лог-лог шкала).
"""

import timeit
from main import find_coins_greedy, find_min_coins

AMOUNTS = [100, 1_000, 10_000, 100_000, 1_000_000]
REPEATS = 3


def main() -> None:
    rows = []
    print(f"{'amount':>10} | {'greedy, s':>14} | {'dp, s':>12} | {'dp / greedy':>12}")
    print("-" * 58)
    for amount in AMOUNTS:
        t_greedy = timeit.timeit(lambda: find_coins_greedy(amount), number=REPEATS) / REPEATS
        t_dp = timeit.timeit(lambda: find_min_coins(amount), number=REPEATS) / REPEATS
        ratio = t_dp / t_greedy if t_greedy else float("inf")
        rows.append((amount, t_greedy, t_dp, ratio))
        print(f"{amount:>10} | {t_greedy:>14.8f} | {t_dp:>12.6f} | {ratio:>11.0f}x")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        amounts = [r[0] for r in rows]
        greedy_times = [r[1] for r in rows]
        dp_times = [r[2] for r in rows]

        plt.figure(figsize=(8, 5))
        plt.plot(amounts, greedy_times, "o-", label="greedy  O(m)", color="#2563eb")
        plt.plot(amounts, dp_times, "s-", label="dynamic programming  O(amount·m)", color="#dc2626")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Сума (amount)")
        plt.ylabel("Час виконання, с (лог. шкала)")
        plt.title("Жадібний алгоритм vs Динамічне програмування")
        plt.grid(True, which="both", ls="--", alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.savefig("benchmark.png", dpi=130)
        print("\nГрафік збережено у benchmark.png")
    except ImportError:
        print("\nmatplotlib не встановлено — графік пропущено "
              "(pip install matplotlib).")


if __name__ == "__main__":
    main()
