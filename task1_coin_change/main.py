"""
goit-algo-hw-10 — Видача решти покупцеві.

Дві стратегії формування суми набором монет [50, 25, 10, 5, 2, 1]:
    * find_coins_greedy  — жадібний алгоритм;
    * find_min_coins     — динамічне програмування (мінімум монет).

Обидві функції повертають словник {номінал: кількість}.
"""

from typing import Dict, List

COINS: List[int] = [50, 25, 10, 5, 2, 1]


def find_coins_greedy(amount: int, coins: List[int] = COINS) -> Dict[int, int]:
    """Жадібний розмін решти: на кожному кроці беремо максимум монет
    найбільшого номіналу, що ще влазить у залишок (divmod).

    Для канонічної системи (як [50, 25, 10, 5, 2, 1]) дає оптимум.
    Для від'ємного amount кидає ValueError.
    """
    if amount < 0:
        raise ValueError("amount має бути невід'ємним цілим числом")

    result: Dict[int, int] = {}
    for coin in sorted(coins, reverse=True):
        count, amount = divmod(amount, coin)
        if count:
            result[coin] = count
    return result


def find_min_coins(amount: int, coins: List[int] = COINS) -> Dict[int, int]:
    """Динамічне програмування: завжди дає мінімальний набір монет.

    Працює для будь-якої системи номіналів — навіть там, де жадібний
    помиляється (приклад [1, 3, 4] у __main__).

    Таблиця знизу вгору. Для кожної суми зберігаємо лише останню використану
    монету в масиві `last_coin` і відновлюємо відповідь у кінці — це тримає
    пам'ять лінійною від суми.

    Для від'ємного amount кидає ValueError.
    """
    if amount < 0:
        raise ValueError("amount має бути невід'ємним цілим числом")
    if amount == 0:
        return {}

    INF = float("inf")
    min_coins = [0] + [INF] * amount   # min_coins[s] — мін. к-сть монет на суму s
    last_coin = [0] * (amount + 1)     # last_coin[s] — монета, якою досягли s

    for s in range(1, amount + 1):
        for coin in coins:
            if coin <= s and min_coins[s - coin] + 1 < min_coins[s]:
                min_coins[s] = min_coins[s - coin] + 1
                last_coin[s] = coin

    if min_coins[amount] == INF:       # суму неможливо зібрати цими монетами
        return {}

    # Відновлення набору монет за масивом last_coin.
    result: Dict[int, int] = {}
    s = amount
    while s > 0:
        coin = last_coin[s]
        result[coin] = result.get(coin, 0) + 1
        s -= coin

    return dict(sorted(result.items()))  # упорядкуємо за номіналом, як у прикладі


if __name__ == "__main__":
    for amount in (113, 287, 5, 0):
        print(f"amount = {amount}")
        print(f"  greedy   : {find_coins_greedy(amount)}")
        print(f"  dp (min) : {find_min_coins(amount)}")
        print()

    # Класичний приклад, де жадібний НЕ дає оптимуму: номінали [1, 3, 4], сума 6.
    custom_coins = [1, 3, 4]
    greedy = find_coins_greedy(6, custom_coins)
    dp = find_min_coins(6, custom_coins)
    print("Система [1, 3, 4], сума 6 — випадок, де жадібний програє:")
    print(f"  greedy   : {greedy}  ->  {sum(greedy.values())} монети")
    print(f"  dp (min) : {dp}  ->  {sum(dp.values())} монети")
