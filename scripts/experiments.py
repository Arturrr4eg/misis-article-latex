"""Вычислительный эксперимент к статье: проверка гипотез H1-H5.

Все данные синтетические, генерируются здесь же. Скрипт детерминирован:
каждое значение s (seed) задаёт генератор numpy.random.default_rng(s),
от которого зависят выборка, разбиение, начальное приближение и порядок
мини-пакетов.

Запуск (из корня репозитория):
    python scripts/experiments.py            # results/results.json + рисунки
    python scripts/experiments.py --check    # повторный прогон и сверка хэша

Зависимости: numpy, scipy, matplotlib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"

R = 20                      # число повторов на конфигурацию (s = 0..R-1)
SEEDS = list(range(R))


# ---------------------------------------------------------------------------
# Общие функции
# ---------------------------------------------------------------------------
def mean_ci(values, level=0.95):
    """Среднее и полуширина доверительного интервала Стьюдента."""
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    if len(v) < 2:
        return m, 0.0
    h = float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, h


def holm(pvals):
    """Поправка Холма на множественные сравнения."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def regression_data(n, d, kappa, sigma, rng):
    """x ~ N(0, Sigma), спектр Sigma геометрический от 1 до 1/kappa;
    y = x^T theta* + eps, eps ~ N(0, sigma^2)."""
    spec = np.geomspace(1.0, 1.0 / kappa, d)
    X = rng.standard_normal((n, d)) * np.sqrt(spec)
    theta_star = rng.standard_normal(d)
    y = X @ theta_star + sigma * rng.standard_normal(n)
    return X, y


def quadratic(X, y):
    """R_S(theta) = 1/(2n)||X theta - y||^2: гессиан H, его спектр и минимум."""
    n = X.shape[0]
    H = X.T @ X / n
    b = X.T @ y / n
    theta_hat = np.linalg.solve(H, b)
    ev = np.linalg.eigvalsh(H)
    return H, b, theta_hat, float(ev[0]), float(ev[-1])


def gap(theta, theta_hat, H):
    """R_S(theta) - R_S^* = 1/2 (theta - theta^)^T H (theta - theta^).
    Точная формула: не теряет точность при вычитании близких чисел."""
    e = theta - theta_hat
    return 0.5 * float(e @ H @ e)


def gd_run(H, b, theta_hat, eta, t_max, stop_ratio=1e-14):
    """Полный градиентный спуск (4) из theta_0 = 0. Возвращает ряд
    относительного зазора r_t = (R_S(theta_t) - R*)/(R_S(theta_0) - R*)."""
    theta = np.zeros_like(b)
    g0 = gap(theta, theta_hat, H)
    ratios = [1.0]
    for _ in range(t_max):
        theta = theta - eta * (H @ theta - b)
        r = gap(theta, theta_hat, H) / g0
        ratios.append(r)
        if not np.isfinite(r) or r > 1e6 or r < stop_ratio:
            break
    return np.array(ratios)


def fit_rate(ratios, hi=1e-10, lo=1e-25):
    """q^ по (3): МНК-прямая ln r_t = a + t ln q^ на участке lo <= r_t <= hi.
    Участок начинается, когда быстрые компоненты уже затухли (r_t <= hi);
    точная формула зазора позволяет опуститься до 1e-25 без потери точности."""
    t = np.arange(len(ratios))
    mask = (ratios <= hi) & (ratios >= lo)
    if mask.sum() < 3:
        return float("nan")
    slope = np.polyfit(t[mask], np.log(ratios[mask]), 1)[0]
    return float(np.exp(slope))


def t_eps(ratios, eps):
    """T_eps по (2)."""
    idx = np.nonzero(ratios <= eps)[0]
    return int(idx[0]) if len(idx) else None


# ---------------------------------------------------------------------------
# H1. q^ против q(eta)^2 и порог расходимости
# ---------------------------------------------------------------------------
H1_ETAS = [0.1, 0.5, 1.0, 1.5, 1.9, 2.1]          # в единицах 1/L


def exp_h1():
    n, d, kappa, sigma = 1000, 10, 10.0, 1.0
    rows = []
    for c in H1_ETAS:
        qh, qt, dev, diverged, kap = [], [], [], 0, []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            X, y = regression_data(n, d, kappa, sigma, rng)
            H, b, th, mu, L = quadratic(X, y)
            kap.append(L / mu)
            eta = c / L
            ratios = gd_run(H, b, th, eta, t_max=20000, stop_ratio=1e-27)
            if not np.isfinite(ratios[-1]) or ratios[-1] > 1.0:
                diverged += 1
                continue
            q = max(abs(1 - eta * mu), abs(1 - eta * L))
            est = fit_rate(ratios)
            qh.append(est)
            qt.append(q ** 2)
            # отклонение показателей скорости: ln q^ / ln q^2 - 1
            dev.append(np.log(est) / np.log(q ** 2) - 1)
        row = {"eta_L": c, "diverged": diverged, "runs": R,
               "kappa_mean": float(np.mean(kap))}
        if qh:
            row.update({
                "q_hat": mean_ci(qh), "q2_theory": mean_ci(qt),
                "rel_dev_exponent": mean_ci(dev),
                "max_abs_rel_dev_exponent": float(np.max(np.abs(dev))),
            })
        rows.append(row)
    return {"n": n, "d": d, "kappa_target": kappa, "sigma": sigma,
            "fit_window": [1e-25, 1e-10], "rows": rows}


# ---------------------------------------------------------------------------
# H2. T_eps при оптимальном шаге против kappa
# ---------------------------------------------------------------------------
H2_KAPPAS = [10, 30, 100, 300, 1000]
H2_EPS = 1e-6


def exp_h2():
    n, d, sigma = 2000, 10, 1.0
    rows = []
    for kappa in H2_KAPPAS:
        te, tb, ta, kap = [], [], [], []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            X, y = regression_data(n, d, kappa, sigma, rng)
            H, b, th, mu, L = quadratic(X, y)
            k = L / mu
            eta = 2.0 / (L + mu)
            q = (k - 1) / (k + 1)
            ratios = gd_run(H, b, th, eta, t_max=50000, stop_ratio=H2_EPS / 10)
            te.append(t_eps(ratios, H2_EPS))
            tb.append(int(np.ceil(np.log(H2_EPS) / (2 * np.log(q)))))   # из r_t <= q^{2t}
            ta.append(k / 4 * np.log(1 / H2_EPS))                        # асимптотика
            kap.append(k)
        rows.append({"kappa_target": kappa, "kappa": mean_ci(kap),
                     "T_eps": mean_ci(te), "T_bound": mean_ci(tb),
                     "T_asymptotic": mean_ci(ta),
                     "ratio_to_bound": mean_ci(np.array(te) / np.array(tb))})
    # наклон ln T_eps от ln kappa по средним
    k = np.array([r["kappa"][0] for r in rows])
    t = np.array([r["T_eps"][0] for r in rows])
    slope, intercept = np.polyfit(np.log(k), np.log(t), 1)
    return {"n": n, "d": d, "eps": H2_EPS, "rows": rows,
            "loglog_slope": float(slope)}


# ---------------------------------------------------------------------------
# H3. Уровень стабилизации SGD с постоянным шагом
# ---------------------------------------------------------------------------
H3_ETAS = [0.05, 0.1, 0.2]              # в единицах 1/L
H3_SIGMAS = [0.0, 0.5, 1.0, 2.0]


def exp_h3():
    """Два способа выбора мини-пакетов: независимо с возвращением (модель
    анализа [bottou2018]) и перемешивание выборки в начале каждой эпохи.
    Уровень стабилизации - средний зазор R_S - R* по второй половине прогона,
    измеренный каждые n/b шагов (раз в эпоху)."""
    n, d, kappa, batch, epochs = 1000, 10, 10.0, 10, 60
    steps_per_epoch = n // batch
    rows = []
    for sampler in ["с возвращением", "перемешивание"]:
        for c in H3_ETAS:
            for sigma in H3_SIGMAS:
                levels = []
                for s in SEEDS:
                    rng = np.random.default_rng(s)
                    X, y = regression_data(n, d, kappa, sigma, rng)
                    H, b, th, mu, L = quadratic(X, y)
                    eta = c / L
                    theta = np.zeros(d)
                    g = []
                    for ep in range(epochs):
                        perm = rng.permutation(n) if sampler == "перемешивание" else None
                        for i in range(steps_per_epoch):
                            idx = (perm[i * batch:(i + 1) * batch] if perm is not None
                                   else rng.integers(0, n, batch))
                            Xi = X[idx]
                            theta = theta - eta * Xi.T @ (Xi @ theta - y[idx]) / batch
                        if ep >= epochs // 2:
                            g.append(gap(theta, th, H))
                    levels.append(np.mean(g))
                rows.append({"sampler": sampler, "eta_L": c, "sigma": sigma,
                             "level": mean_ci(levels),
                             "level_over_eta_sigma2": (mean_ci(np.array(levels) / (c * sigma ** 2))
                                                       if sigma > 0 else None)})
    return {"n": n, "d": d, "kappa": kappa, "batch": batch, "epochs": epochs, "rows": rows}


# ---------------------------------------------------------------------------
# H4. Ошибка МНК на новых данных против (6)
# ---------------------------------------------------------------------------
H4_NS = [20, 50, 100, 200, 500, 1000, 5000]
H4_SIGMAS = [0.5, 1.0, 2.0]


def exp_h4():
    d, n_test = 10, 100_000
    rows = []
    for j, sigma in enumerate(H4_SIGMAS):
        for n in H4_NS:
            errs = []
            for s in SEEDS:
                rng = np.random.default_rng((s, j))   # серии по sigma независимы
                theta_star = rng.standard_normal(d)
                X = rng.standard_normal((n, d))
                y = X @ theta_star + sigma * rng.standard_normal(n)
                theta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
                Xt = rng.standard_normal((n_test, d))
                yt = Xt @ theta_star + sigma * rng.standard_normal(n_test)
                errs.append(float(np.mean((yt - Xt @ theta_hat) ** 2)))
            m, h = mean_ci(errs)
            theory = sigma ** 2 * (1 + d / (n - d - 1))
            rows.append({"sigma": sigma, "n": n, "mse": [m, h], "theory": theory,
                         "rel_dev": (m - theory) / theory,
                         "covered": bool(abs(m - theory) <= h)})
    # Дополнительная проверка малого n: ошибка МНК при n - d малом имеет тяжёлый
    # правый хвост, и R = 20 повторов для неё мало. Повторяем n = 20, sigma = 1
    # с R = 1000 (seed 1000..1999, не пересекаются с основной серией).
    errs = []
    for s in range(1000, 2000):
        rng = np.random.default_rng(s)
        theta_star = rng.standard_normal(d)
        X = rng.standard_normal((20, d))
        y = X @ theta_star + rng.standard_normal(20)
        theta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
        # точная условная ошибка для x ~ N(0, I): 1 + ||theta^ - theta*||^2
        errs.append(1.0 + float(np.sum((theta_hat - theta_star) ** 2)))
    errs = np.array(errs)
    supp = {"n": 20, "sigma": 1.0, "R": len(errs), "mse": mean_ci(errs),
            "theory": 1 + d / (20 - d - 1), "median": float(np.median(errs)),
            "share_below_mean": float(np.mean(errs < errs.mean()))}
    return {"d": d, "n_test": n_test, "rows": rows,
            "covered": sum(r["covered"] for r in rows), "total": len(rows),
            "supplement_n20": supp}


# ---------------------------------------------------------------------------
# H5. Разрыв обобщения от шума в метках, объёма выборки и гибкости модели
# ---------------------------------------------------------------------------
H5_RHOS = [0.0, 0.1, 0.2, 0.3]
H5_NS = [100, 400, 1600]
H5_MODELS = ["kNN, k=1", "kNN, k=15", "логистическая регрессия"]
# Подписи на рисунке: названия методов по-русски, в одном стиле.
H5_LABELS = {"kNN, k=1": "1 ближайший сосед", "kNN, k=15": "15 ближайших соседей",
             "логистическая регрессия": "логистическая регрессия"}


def mixture(n, d, delta, rng):
    """Две гауссовские смеси N(+-delta/2 e1, I) с равными априорными вероятностями."""
    y = rng.integers(0, 2, n)
    X = rng.standard_normal((n, d))
    X[:, 0] += (2 * y - 1) * delta / 2
    return X, y


def knn_predict(Xtr, ytr, Xq, k):
    d2 = (Xq ** 2).sum(1)[:, None] - 2 * Xq @ Xtr.T + (Xtr ** 2).sum(1)[None, :]
    nn = np.argpartition(d2, k - 1, axis=1)[:, :k] if k > 1 else d2.argmin(1)[:, None]
    return (ytr[nn].mean(1) > 0.5).astype(int)


def logreg_fit(X, y, lam=1e-2, iters=500):
    """Логистическая регрессия с l2-регуляризацией (минимум существует при lam > 0),
    полный градиентный спуск с шагом 1/L, L = ||[X 1]||^2/(4n) + lam."""
    Z = np.hstack([X, np.ones((len(X), 1))])
    n = len(Z)
    L = np.linalg.eigvalsh(Z.T @ Z / n)[-1] / 4 + lam
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w)))
        w -= (Z.T @ (p - y) / n + lam * w) / L
    return w


def logreg_predict(w, X):
    return ((np.hstack([X, np.ones((len(X), 1))]) @ w) > 0).astype(int)


def exp_h5():
    d, delta, n_val = 5, 2.0, 4000
    gaps = {}                                   # (model, n, rho) -> [G по seed]
    val_err = {}
    for n in H5_NS:
        for rho in H5_RHOS:
            for m in H5_MODELS:
                gaps[(m, n, rho)] = []
                val_err[(m, n, rho)] = []
            for s in SEEDS:
                rng = np.random.default_rng(s)
                Xtr, ytr = mixture(n, d, delta, rng)
                flip = rng.random(n) < rho      # шум в обучающих метках; валидационные ниже зашумляются так же
                ytr_noisy = np.where(flip, 1 - ytr, ytr)
                Xv, yv = mixture(n_val, d, delta, rng)
                yv_noisy = np.where(rng.random(n_val) < rho, 1 - yv, yv)
                for m in H5_MODELS:
                    if m.startswith("kNN"):
                        k = int(m.split("=")[1])
                        tr_pred = knn_predict(Xtr, ytr_noisy, Xtr, k)
                        v_pred = knn_predict(Xtr, ytr_noisy, Xv, k)
                    else:
                        w = logreg_fit(Xtr, ytr_noisy)
                        tr_pred = logreg_predict(w, Xtr)
                        v_pred = logreg_predict(w, Xv)
                    # G: ошибка на валидации и на обучении при одном и том же
                    # распределении меток (шум rho в обеих выборках).
                    e_tr = float(np.mean(tr_pred != ytr_noisy))
                    e_v = float(np.mean(v_pred != yv_noisy))
                    gaps[(m, n, rho)].append(e_v - e_tr)
                    # качество: ошибка относительно истинных меток
                    val_err[(m, n, rho)].append(float(np.mean(v_pred != yv)))
    rows = [{"model": m, "n": n, "rho": rho, "G": mean_ci(gaps[(m, n, rho)]),
             "val_error": mean_ci(val_err[(m, n, rho)])}
            for (m, n, rho) in gaps]
    # Парные сравнения гибкости при n = 400: k=1 против k=15 и k=15 против логрегрессии,
    # для каждого rho > 0. Wilcoxon по R = 20 парам (одинаковые s), поправка Холма.
    tests, pv = [], []
    for rho in H5_RHOS[1:]:
        for a, b in [("kNN, k=1", "kNN, k=15"), ("kNN, k=15", "логистическая регрессия")]:
            ga, gb = np.array(gaps[(a, 400, rho)]), np.array(gaps[(b, 400, rho)])
            p = float(stats.wilcoxon(ga, gb, alternative="greater").pvalue)
            tests.append({"rho": rho, "a": a, "b": b, "median_diff": float(np.median(ga - gb)), "p": p})
            pv.append(p)
    # Убывание с ростом n: G при n = 100 против n = 1600 (rho = 0,2), критерий
    # Манна - Уитни (выборки разного объёма, не парные).
    for m in H5_MODELS:
        g100, g1600 = np.array(gaps[(m, 100, 0.2)]), np.array(gaps[(m, 1600, 0.2)])
        p = float(stats.mannwhitneyu(g100, g1600, alternative="greater").pvalue)
        tests.append({"rho": 0.2, "a": f"{m}, n=100", "b": f"{m}, n=1600",
                      "median_diff": float(np.median(g100) - np.median(g1600)), "p": p})
        pv.append(p)
    for t, p_adj in zip(tests, holm(pv)):
        t["p_holm"] = p_adj
    return {"d": d, "delta": delta, "n_val": n_val, "bayes_error": float(stats.norm.cdf(-delta / 2)),
            "rows": rows, "tests": tests}


# ---------------------------------------------------------------------------
# Рисунки по результатам
# ---------------------------------------------------------------------------
def make_figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
    C = ["#1f6fb2", "#e08a1e", "#c23b3b", "#3a8a4f"]
    from matplotlib.ticker import FuncFormatter
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))   # десятичная запятая

    # Рис. H1-H2
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    kap = res["h1"]["rows"][0]["kappa_mean"]
    grid = np.linspace(0.02, 2.0, 400)
    a1.plot(grid, [max(abs(1 - g / kap), abs(1 - g)) ** 2 for g in grid], color="0.4", lw=1.2,
            label=r"теория $q(\eta)^2$, $\kappa=%s$" % f"{kap:.1f}".replace(".", "{,}"))
    ok = [r for r in res["h1"]["rows"] if "q_hat" in r]
    a1.plot([r["eta_L"] for r in ok], [r["q_hat"][0] for r in ok], "o", color=C[0], ms=5,
            label=r"эксперимент $\hat q$")
    a1.axvline(2.0, color=C[2], ls="--", lw=1)
    a1.text(1.97, 1.0, r"$\eta=2/L$", color=C[2], ha="right", va="top", fontsize=8)
    a1.set_ylim(0.55, 1.03)
    a1.xaxis.set_major_formatter(comma)
    a1.yaxis.set_major_formatter(comma)
    a1.set_xlabel(r"темп обучения $\eta L$")
    a1.set_ylabel("скорость сходимости")
    a1.set_title("H1: скорость градиентного спуска")
    a1.legend(fontsize=7, loc="lower left")

    rows = res["h2"]["rows"]
    k = np.array([r["kappa"][0] for r in rows])
    a2.loglog(k, [r["T_bound"][0] for r in rows], "-", color="0.4", lw=1.2,
              label=r"оценка $\lceil \ln\varepsilon / 2\ln q^* \rceil$")
    a2.errorbar(k, [r["T_eps"][0] for r in rows], yerr=[r["T_eps"][1] for r in rows],
                fmt="o", color=C[1], ms=5, capsize=2, label=r"эксперимент $T_\varepsilon$")
    a2.set_xlim(6, 1600)
    a2.set_xlabel(r"число обусловленности $\kappa$")
    a2.set_ylabel(r"$T_\varepsilon$, $\varepsilon=10^{-6}$")
    a2.set_title(r"H2: $T_\varepsilon$ при шаге $\eta^*$")
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "res_h1_h2.png", dpi=300)
    plt.close(fig)

    # Рис. H4: теория (6) и эксперимент
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    d = res["h4"]["d"]
    ns = np.linspace(d + 3, 5000, 4000)
    for sigma, c in zip(H4_SIGMAS, C):
        pts = [r for r in res["h4"]["rows"] if r["sigma"] == sigma]
        ax.plot(ns, sigma ** 2 * (1 + d / (ns - d - 1)), color=c, lw=1, label=rf"$\sigma={sigma:g}$".replace(".", "{,}"))
        ax.errorbar([r["n"] for r in pts], [r["mse"][0] for r in pts], yerr=[r["mse"][1] for r in pts],
                    fmt="o", ms=3.5, color=c, capsize=2)
        ax.axhline(sigma ** 2, color=c, ls="--", lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"объём обучающей выборки $n$")
    ax.set_ylabel("ошибка на новых данных")
    ax.set_title(rf"H4: линейная регрессия, $d={d}$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "res_h4.png", dpi=300)
    plt.close(fig)

    # Рис. H5: G от rho (n = 400) и от n (rho = 0,2)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    rows = res["h5"]["rows"]
    for m, c in zip(H5_MODELS, C):
        p = [r for r in rows if r["model"] == m and r["n"] == 400]
        a1.errorbar([r["rho"] for r in p], [r["G"][0] for r in p], yerr=[r["G"][1] for r in p],
                    fmt="-o", ms=4, color=c, capsize=2, label=H5_LABELS[m])
        p = [r for r in rows if r["model"] == m and r["rho"] == 0.2]
        a2.errorbar([r["n"] for r in p], [r["G"][0] for r in p], yerr=[r["G"][1] for r in p],
                    fmt="-o", ms=4, color=c, capsize=2, label=m)
    a1.xaxis.set_major_formatter(comma)
    a1.yaxis.set_major_formatter(comma)
    a2.yaxis.set_major_formatter(comma)
    a1.set_xlabel(r"доля зашумлённых меток $\rho$")
    a1.set_ylabel(r"разрыв обобщения $G$")
    a1.set_title(r"H5: $n=400$")
    a2.set_xscale("log")
    a2.set_xlabel(r"объём обучающей выборки $n$")
    a2.set_title(r"H5: $\rho=0{,}2$")
    a1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "res_h5.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
def run_all():
    return {
        "meta": {"R": R, "seeds": SEEDS, "numpy": np.__version__, "scipy": scipy.__version__,
                 "python": platform.python_version()},
        "h1": exp_h1(), "h2": exp_h2(), "h3": exp_h3(), "h4": exp_h4(), "h5": exp_h5(),
    }


def digest(res):
    body = {k: v for k, v in res.items() if k != "meta"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="повторить прогон и сверить хэш")
    ap.add_argument("--figures-only", action="store_true", help="перерисовать рисунки по results/results.json")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    if args.figures_only:
        make_figures(json.loads((RES / "results.json").read_text(encoding="utf-8")))
        return
    res = run_all()
    h = digest(res)
    if args.check:
        saved = json.loads((RES / "results.json").read_text(encoding="utf-8"))
        print("сохранённый:", saved["sha256"])
        print("повторный:  ", h)
        print("совпадают" if saved["sha256"] == h else "РАСХОЖДЕНИЕ")
        return
    res["sha256"] = h
    (RES / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    make_figures(res)
    print("sha256:", h)


if __name__ == "__main__":
    main()
