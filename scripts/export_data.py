"""Выгрузка синтетических наборов данных статьи в data/ (CSV).

Наборы получены теми же функциями и с теми же начальными значениями
генератора, что и в scripts/experiments.py, поэтому совпадают с выборками,
на которых проверялись гипотезы (для s = 0). Остальные повторы
(s = 1..19) воспроизводятся тем же скриптом с другим --seed.

Запуск (из корня репозитория):
    python scripts/export_data.py            # s = 0
    python scripts/export_data.py --seed 5   # другой повтор
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import H5_RHOS, mixture, regression_data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"

KAPPAS = [10, 30, 100, 300, 1000]           # серия H2 (n = 2000, d = 10, sigma = 1)
H5_N, H5_NVAL, H5_D, H5_DELTA = 1600, 4000, 5, 2.0


def write_csv(path, header, cols):
    data = np.column_stack(cols)
    fmt = ["%d" if np.issubdtype(np.asarray(c).dtype, np.integer) else "%.10g" for c in cols]
    np.savetxt(path, data, delimiter=",", header=",".join(header), comments="", fmt=fmt)


def export(seed):
    OUT.mkdir(exist_ok=True)
    files = []

    # Регрессия: x ~ N(0, Sigma), спектр Sigma от 1 до 1/kappa, y = x^T theta* + eps
    for kappa in KAPPAS:
        rng = np.random.default_rng(seed)
        X, y = regression_data(2000, 10, kappa, 1.0, rng)
        p = OUT / f"regression_kappa{kappa}_s{seed}.csv"
        write_csv(p, [f"x{j + 1}" for j in range(X.shape[1])] + ["y"],
                  [X[:, j] for j in range(X.shape[1])] + [y])
        files.append(p)

    # Классификация: та же последовательность вызовов генератора, что в exp_h5;
    # признаки и истинные метки не зависят от rho, от rho зависят только
    # зашумлённые метки, поэтому они хранятся отдельными столбцами.
    rng = np.random.default_rng(seed)
    Xtr, ytr = mixture(H5_N, H5_D, H5_DELTA, rng)
    u_tr = rng.random(H5_N)
    Xv, yv = mixture(H5_NVAL, H5_D, H5_DELTA, rng)
    u_v = rng.random(H5_NVAL)
    for name, X, y, u in [("train", Xtr, ytr, u_tr), ("val", Xv, yv, u_v)]:
        noisy = [np.where(u < rho, 1 - y, y) for rho in H5_RHOS if rho > 0]
        p = OUT / f"classification_n{H5_N}_{name}_s{seed}.csv"
        write_csv(p,
                  [f"x{j + 1}" for j in range(X.shape[1])] + ["y_true"]
                  + [f"y_rho{rho:g}" for rho in H5_RHOS if rho > 0],
                  [X[:, j] for j in range(X.shape[1])] + [y] + noisy)
        files.append(p)

    for p in files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size // 1024} КБ  sha256:{h}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    export(ap.parse_args().seed)
