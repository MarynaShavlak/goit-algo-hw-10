"""
goit-algo-hw-10, Завдання 2 — обчислення визначеного інтеграла методом Монте-Карло.

Беремо f(x) = x^2 на відрізку [0, 2] і рахуємо площу під кривою (інтеграл)
двома варіантами Монте-Карло:
    * monte_carlo_area  — «влучив-промахнувся» (точки в прямокутнику);
    * monte_carlo_mean  — метод середнього значення.

Результат звіряємо з аналітичним значенням (8/3) і з scipy.integrate.quad.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np
import scipy.integrate as spi

# Параметри задачі
A = 0.0          # нижня межа
B = 2.0          # верхня межа
N = 100_000      # кількість випадкових точок
SEED = 42        # фіксуємо генератор, щоб результат відтворювався


def f(x):
    """Підінтегральна функція. Працює і зі скаляром, і з масивом numpy."""
    return x ** 2


def exact_integral(a: float, b: float) -> float:
    """Точне значення інтеграла x^2: первісна x^3/3."""
    return (b ** 3 - a ** 3) / 3


class AreaResult(NamedTuple):
    """Оцінка інтеграла плюс самі точки — щоб потім намалювати їх без повторної генерації."""
    estimate: float
    x: np.ndarray
    y: np.ndarray
    inside: np.ndarray   # маска: True, якщо точка впала під криву
    y_max: float


def monte_carlo_area(
    func: Callable, a: float, b: float, n: int,
    rng: np.random.Generator, y_max: float | None = None,
) -> AreaResult:
    """Метод «влучив-промахнувся».

    Кидаємо n точок у прямокутник [a, b] x [0, y_max] і дивимось, яка частка
    впала під криву. Площа під кривою ≈ площа прямокутника * частка влучань.

    y_max за замовчуванням — максимум func на щільній сітці з невеликим запасом,
    щоб прямокутник напевно накрив усю фігуру. Прямокутник можна брати й більший
    за потрібне: оцінка лишиться незміщеною, просто знадобиться більше точок.
    Передбачаємо func(x) >= 0 на [a, b].
    """
    if y_max is None:
        grid = np.linspace(a, b, 1000)
        y_max = float(func(grid).max()) * 1.01

    x = rng.uniform(a, b, n)
    y = rng.uniform(0.0, y_max, n)
    inside = y <= func(x)

    rect_area = (b - a) * y_max
    estimate = rect_area * inside.mean()
    return AreaResult(estimate, x, y, inside, y_max)


def monte_carlo_mean(
    func: Callable, a: float, b: float, n: int, rng: np.random.Generator,
) -> tuple[float, float]:
    """Метод середнього значення: інтеграл ≈ (b - a) * середнє(func(x_i)),
    де x_i рівномірні на [a, b]. Повертає оцінку і стандартну похибку.

    На відміну від «влучив-промахнувся» не потребує прямокутника й при тій самій
    кількості точок зазвичай дає меншу дисперсію.
    """
    x = rng.uniform(a, b, n)
    fx = func(x)
    estimate = (b - a) * fx.mean()
    std_err = (b - a) * fx.std(ddof=1) / np.sqrt(n)
    return estimate, std_err


def plot_area(result: AreaResult, a: float, b: float, path: str = "monte_carlo.png") -> None:
    """Малює криву, заштриховану площу й вибірку випадкових точок (всередині/зовні)."""
    import matplotlib
    matplotlib.use("Agg")          # малюємо у файл, вікно не потрібне
    import matplotlib.pyplot as plt

    xs = np.linspace(a - 0.5, b + 0.5, 400)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, f(xs), "r", linewidth=2, label="f(x) = x²")

    fill = np.linspace(a, b, 200)
    ax.fill_between(fill, f(fill), color="gray", alpha=0.3, label="площа під кривою")

    # Щоб картинка не перетворилась на суцільну пляму, показуємо лише частину точок.
    k = min(2000, len(result.x))
    inside = result.inside[:k]
    ax.scatter(result.x[:k][inside], result.y[:k][inside], s=4, color="tab:blue", label="під кривою")
    ax.scatter(result.x[:k][~inside], result.y[:k][~inside], s=4, color="tab:red", label="над кривою")

    ax.axvline(a, color="gray", linestyle="--")
    ax.axvline(b, color="gray", linestyle="--")
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(0, result.y_max * 1.05)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title(f"Метод Монте-Карло для ∫ x² dx на [{a:.0f}, {b:.0f}]")
    ax.legend(loc="upper left")
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path)
    print(f"Збережено: {path}")


def main() -> None:
    rng = np.random.default_rng(SEED)

    exact = exact_integral(A, B)
    quad_val, quad_err = spi.quad(f, A, B)

    area = monte_carlo_area(f, A, B, N, rng)
    mean_val, mean_se = monte_carlo_mean(f, A, B, N, rng)

    def rel(x: float) -> float:
        return abs(x - exact) / exact * 100

    print("Функція:            f(x) = x^2")
    print(f"Інтервал:           [{A:.0f}, {B:.0f}]")
    print(f"Кількість точок:    {N}")
    print(f"Seed:               {SEED}")
    print("-" * 60)
    print(f"Аналітично (8/3):          {exact:.6f}")
    print(f"scipy quad:                {quad_val:.6f}   (оцінка похибки {quad_err:.1e})")
    print(f"Монте-Карло, площа:        {area.estimate:.6f}   (відн. похибка {rel(area.estimate):.3f}%)")
    print(f"Монте-Карло, середнє:      {mean_val:.6f}   (відн. похибка {rel(mean_val):.3f}%, ±{mean_se:.4f})")

    plot_area(area, A, B)


if __name__ == "__main__":
    main()