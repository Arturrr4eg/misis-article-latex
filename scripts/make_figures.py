"""Построение иллюстративных рисунков к статье.

Рисунки строятся по аналитическим формулам (не являются результатами
эксперимента) и поясняют выдвигаемые в разделе «Методы» гипотезы.

Запуск:  python scripts/make_figures.py   (из корня репозитория)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = ["#1f6fb2", "#e08a1e", "#c23b3b"]


# ---------------------------------------------------------------------------
# Рисунок 1. Градиентный спуск на квадратичной функции при разных шагах
# R(w) = 1/2 (w - w*)^T A (w - w*),  собственные числа A: mu = 1, L = 10
# ---------------------------------------------------------------------------
def fig_gd_step_sizes() -> None:
    A = np.diag([1.0, 10.0])          # mu = 1, L = 10
    w_star = np.array([1.0, -0.5])
    w0 = np.array([-2.5, 1.5])
    L = 10.0
    cases = [
        (0.5 / L, r"$\eta = 0{,}5/L$"),
        (1.9 / L, r"$\eta = 1{,}9/L$"),
        (2.05 / L, r"$\eta = 2{,}05/L$"),
    ]

    def risk(w):
        d = w - w_star
        return 0.5 * d @ A @ d

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

    # линии уровня
    g1, g2 = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-2.2, 2.2, 300))
    Z = 0.5 * (A[0, 0] * (g1 - w_star[0]) ** 2 + A[1, 1] * (g2 - w_star[1]) ** 2)
    ax1.contour(g1, g2, Z, levels=np.geomspace(0.05, 40, 12),
                colors="0.75", linewidths=0.6)

    for (eta, label), c in zip(cases, COLORS):
        w = w0.copy()
        traj, losses = [w.copy()], [risk(w)]
        for _ in range(40):
            w = w - eta * A @ (w - w_star)
            traj.append(w.copy())
            losses.append(risk(w))
        traj = np.array(traj)
        k = 25 if eta < 1 / L else 7
        ax1.plot(traj[:k, 0], traj[:k, 1], "-o", ms=2.5, lw=1, color=c, label=label)
        ax2.semilogy(losses, lw=1.4, color=c, label=label)

    ax1.plot(*w_star, "k*", ms=8)
    ax1.set_xlim(-3, 3)
    ax1.set_ylim(-2.2, 2.2)
    ax1.set_xlabel(r"$\theta_1$")
    ax1.set_ylabel(r"$\theta_2$")
    ax1.set_title("Траектории в пространстве параметров")
    ax1.grid(False)

    ax2.set_xlabel("номер итерации $t$")
    ax2.set_ylabel(r"$R_S(\theta_t) - R_S^*$")
    ax2.set_title("Убывание функции потерь")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "gd_step_sizes.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рисунок 2. Ожидаемая ошибка МНК на новых данных в зависимости от n и sigma
# E[MSE_test] = sigma^2 * (1 + d / (n - d - 1)),  x ~ N(0, I_d)
# ---------------------------------------------------------------------------
def fig_sample_size_noise() -> None:
    d = 10
    n = np.arange(d + 3, 301)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for sigma, c in zip([0.5, 1.0, 1.5], COLORS):
        risk = sigma ** 2 * (1 + d / (n - d - 1))
        ax.plot(n, risk, color=c, lw=1.4, label=rf"$\sigma = {str(sigma).replace('.', '{,}')}$")
        ax.axhline(sigma ** 2, color=c, lw=0.7, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("объём обучающей выборки $n$")
    ax.set_ylabel("ожидаемая MSE на новых данных")
    ax.set_title(f"Линейная регрессия, $d = {d}$")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "sample_size_noise.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_gd_step_sizes()
    fig_sample_size_noise()
    print("Рисунки сохранены в", OUT)
