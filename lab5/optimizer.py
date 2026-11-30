"""
Гибридный метод оптимизации: Differential Evolution (DE/rand/1/bin) + Nelder–Mead.
Вариант №17. Тестовая функция: Букина N.6.
Автор: Никита Лютый, поток 1.1.

Обязательный интерфейс:
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


DEFAULTS = dict(
    pop_size=32,          # размер популяции DE
    F=0.50,               # коэффициент дифференциальной мутации
    CR=0.50,              # вероятность биномиального кроссовера
    local_share=0.90,     # 90 % бюджета — локальное уточнение NM
    nm_starts=6,          # число локальных запусков из разных кандидатов DE
    xatol=1e-10,
    fatol=1e-12,
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Все вызовы f проходят через eval."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, int(max_nfe)
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = float(penalty)
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.de_candidates = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(np.asarray(x, dtype=float), self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(x)
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.asarray(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {
            "x": x,
            "f": self.best_f,
            "nfe": self.nfe,
            "history": self.history,
            "switches": self.switches,
            "snapshots": self.snapshots,
        }


def _reflect(x, lo, hi):
    """Отражение точки от границ прямоугольной области."""
    x = np.asarray(x, dtype=float)
    span = hi - lo
    y = np.mod(x - lo, 2.0 * span)
    return np.where(y <= span, lo + y, hi - (y - span))


def _three_distinct(rng, n, forbidden):
    """Три различных индекса, не равных forbidden."""
    while True:
        a, b, c = rng.integers(0, n, size=3)
        if (a != forbidden and b != forbidden and c != forbidden
                and a != b and a != c and b != c):
            return int(a), int(b), int(c)


def global_stage(B: Budget, rng, budget, pop_size, F, CR, **_):
    """Глобальный этап: собственная реализация DE/rand/1/bin."""
    B.stage("DE/rand/1/bin")
    budget = min(int(budget), B.left)
    if budget <= 0:
        return

    n = max(4, min(int(pop_size), budget))
    pop = rng.uniform(B.lo, B.hi, size=(n, 2))
    fit = np.full(n, np.inf)

    for i in range(n):
        if i >= budget:
            break
        fit[i] = B.eval(pop[i])

    B.snap("DE: старт", pop)

    stop = min(B.max_nfe, B.nfe + max(0, budget - n))
    mid_target = B.nfe + max(0, (stop - B.nfe) // 2)
    mid_saved = False
    candidate_sets = []

    while B.nfe < stop:
        for i in range(n):
            if B.nfe >= stop:
                break

            r1, r2, r3 = _three_distinct(rng, n, i)

            # DE/rand/1: v = x_r1 + F (x_r2 - x_r3)
            mutant = pop[r1] + F * (pop[r2] - pop[r3])
            mutant = _reflect(mutant, B.lo, B.hi)

            # binomial crossover: хотя бы одна координата берётся от мутанта
            mask = rng.random(2) < CR
            j_rand = int(rng.integers(0, 2))
            mask[j_rand] = True
            trial = np.where(mask, mutant, pop[i])
            trial = _reflect(trial, B.lo, B.hi)

            f_trial = B.eval(trial)

            # Жадный отбор DE: пробная точка заменяет целевую, если не хуже.
            if f_trial <= fit[i]:
                pop[i] = trial
                fit[i] = f_trial

            if not mid_saved and B.nfe >= mid_target:
                B.snap("DE: середина", pop)
                candidate_sets.append((pop.copy(), fit.copy()))
                mid_saved = True

    B.snap("DE: конец", pop)
    candidate_sets.append((pop.copy(), fit.copy()))

    # Сохраняем несколько хороших, но пространственно не полностью одинаковых точек.
    # Они станут начальными точками отдельных запусков Nelder–Mead.
    all_pop = np.vstack([p for p, _ in candidate_sets])
    all_fit = np.concatenate([v for _, v in candidate_sets])
    order = np.argsort(all_fit)
    chosen = []
    scale = B.hi - B.lo

    for idx in order[: min(len(order), 40)]:
        x = all_pop[idx]
        if not chosen or all(np.linalg.norm((x - all_pop[j]) / scale) > 0.03 for j in chosen):
            chosen.append(int(idx))
        if len(chosen) >= 12:
            break

    for idx in order:
        if len(chosen) >= 12:
            break
        if int(idx) not in chosen:
            chosen.append(int(idx))

    B.de_candidates = [all_pop[j].copy() for j in chosen]


def local_stage(B: Budget, rng, budget, nm_starts, xatol, fatol, **_):
    """Локальный этап: несколько запусков Nelder–Mead из кандидатов DE."""
    B.stage("Nelder–Mead")
    budget = min(int(budget), B.left)
    if budget <= 0:
        return

    seeds = list(B.de_candidates[: max(1, int(nm_starts))])
    if not seeds:
        seeds = [rng.uniform(B.lo, B.hi)]

    remaining = budget
    span = B.hi - B.lo

    for j, x0 in enumerate(seeds):
        if remaining <= 0 or B.left <= 0:
            break

        starts_left = len(seeds) - j
        quota = max(20, remaining // starts_left)
        quota = min(quota, remaining, B.left)

        x0 = B.clip(x0)
        # Небольшой симплекс: NM должен уточнять найденную DE область, а не заново
        # исследовать весь прямоугольник.
        simplex = np.vstack([
            x0,
            _reflect(x0 + np.array([0.03 * span[0], 0.0]), B.lo, B.hi),
            _reflect(x0 + np.array([0.0, 0.03 * span[1]]), B.lo, B.hi),
        ])

        before = B.nfe

        def objective(x):
            return B.eval(x)

        minimize(
            objective,
            x0,
            method="Nelder-Mead",
            bounds=list(zip(B.lo, B.hi)),
            options={
                "maxfev": quota,
                "xatol": xatol,
                "fatol": fatol,
                "initial_simplex": simplex,
                "adaptive": True,
                "disp": False,
            },
        )

        used = B.nfe - before
        remaining -= used

    if B.best_x is not None:
        B.snap("NM: конец", np.asarray([B.best_x]))


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)

    local_share = float(np.clip(p["local_share"], 0.0, 1.0))
    n_local = int(max_nfe * local_share)
    n_global = max_nfe - n_local

    global_stage(B, rng, n_global, **p)
    local_stage(B, rng, B.left, **p)
    return B.result()
