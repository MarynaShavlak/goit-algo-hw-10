"""Візуалізації оптимальності: жадібний алгоритм проти динамічного програмування.

Малює дві картинки:
    coins_greedy_vs_dp.png — кількість монет на діапазоні сум; видно, на яких
                             сумах жадібний дає не оптимум;
    coin_composition.png   — з яких саме монет складається розмін (greedy vs ДП).
"""

import matplotlib
matplotlib.use("Agg")            # без вікна, лише зберігаємо файли
import matplotlib.pyplot as plt

from main import find_coins_greedy, find_min_coins, COINS

BAD = [1, 3, 4]                  # система, де жадібний помиляється


def coin_count(result):
    return sum(result.values())


def plot_counts(path="coins_greedy_vs_dp.png"):
    """Кількість монет greedy vs ДП для сум 1..30 на двох системах номіналів."""
    amounts = list(range(1, 31))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    panels = [
        (axes[0], BAD, f"Система {BAD}: жадібний програє"),
        (axes[1], COINS, f"Канонічна {COINS}: збіг"),
    ]
    for ax, coins, title in panels:
        greedy = [coin_count(find_coins_greedy(n, coins)) for n in amounts]
        dp = [coin_count(find_min_coins(n, coins)) for n in amounts]

        ax.plot(amounts, dp, "-", color="tab:green", lw=2.2, label="ДП (мінімум)", zorder=2)
        # Спершу пробував fill_between між лініями, але піки тут — поодинокі суми
        # (6, 10, 14, 18): заливка між двома сусідніми рівними точками виходить
        # нульової ширини й не видно. Тому малюю вертикальні відрізки vlines.
        gap = [(n, d, g) for n, d, g in zip(amounts, dp, greedy) if g > d]
        if gap:
            ax.vlines([n for n, _, _ in gap], [d for _, d, _ in gap], [g for _, _, g in gap],
                      color="tab:red", lw=3, zorder=2.5, label="зайві монети")
        ax.plot(amounts, greedy, "o", color="tab:blue", ms=5, label="жадібний", zorder=3)

        ax.set_xlabel("Сума")
        ax.set_title(title)
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(loc="upper left")

    axes[0].set_ylabel("Кількість монет")
    axes[0].annotate("4+1+1 замість 3+3", xy=(6, 3), xytext=(9, 4.3),
                     arrowprops=dict(arrowstyle="->", color="gray"))

    fig.suptitle("Кількість монет: жадібний vs динамічне програмування")
    fig.tight_layout()
    fig.savefig(path)
    print(f"Картинка: {path}")


def _stack_coins(ax, x, result, palette, width=0.6):
    """Малює один стовпчик: кожна монета — окремий блок, підписаний номіналом."""
    bottom = 0
    for coin in sorted(result, reverse=True):
        for _ in range(result[coin]):
            ax.bar(x, 1, bottom=bottom, width=width, color=palette[coin], edgecolor="white")
            ax.text(x, bottom + 0.5, str(coin), ha="center", va="center",
                    color="white", fontweight="bold")
            bottom += 1
    return bottom


def plot_composition(path="coin_composition.png"):
    """Склад розміну для конкретної суми: висота стовпчика — кількість монет."""
    cases = [
        (COINS, 113, "Канонічна, сума 113"),
        (BAD, 6, f"Система {BAD}, сума 6"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, (coins, amount, title) in zip(axes, cases):
        cmap = plt.get_cmap("tab10")
        palette = {c: cmap(i % 10) for i, c in enumerate(sorted(coins, reverse=True))}

        g = find_coins_greedy(amount, coins)
        d = find_min_coins(amount, coins)
        gh = _stack_coins(ax, 0, g, palette)
        dh = _stack_coins(ax, 1, d, palette)

        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"жадібний\n{gh} монет", f"ДП\n{dh} монет"])
        ax.set_ylabel("Кількість монет")
        ax.set_ylim(0, max(gh, dh) + 0.8)
        ax.set_title(title)
        ax.grid(True, axis="y", ls="--", alpha=0.4)

    fig.suptitle("Склад розміну: жадібний vs ДП")
    fig.tight_layout()
    fig.savefig(path)
    print(f"Картинка: {path}")


def main() -> None:
    plot_counts()
    plot_composition()


if __name__ == "__main__":
    main()
