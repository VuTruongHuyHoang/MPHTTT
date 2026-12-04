"""TV6: Monte-Carlo BER cho mạng DF underlay và tối ưu vị trí relay.

Chạy python tv6_mc_figs.py để xuất Hình 5 và 7–10 vào figures/.
"""
import numpy as np
from scipy.special import erfc, roots_legendre
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

def db(x):
    return 10.0 ** (np.asarray(x) / 10)

def geometry(coords, L=(0.6, 0.4), tau=3):
    c = np.asarray(coords)
    return (np.linalg.norm(np.diff(c, axis=0), axis=1) ** tau, np.linalg.norm(c[:-1] - L, axis=1) ** tau)

def combine(p):
    return 0.5 * (1 - np.prod(1 - 2 * np.asarray(p), axis=-1))

def ber_montecarlo(beta, rho_an, rho_aL, Pm_N0, Im_N0, N_mc=10 ** 6, seed=42):
    """Ước lượng BER với công suất ở thang tuyến tính và N_mc mẫu trên mỗi chặng."""
    rng = np.random.default_rng(seed)
    a, l = np.broadcast_arrays(rho_an, rho_aL)
    p = np.broadcast_to(Pm_N0, a.shape)
    out = []
    for ai, li, pi in zip(a.flat, l.flat, p.flat):
        x = rng.exponential(1 / ai, N_mc)
        y = rng.exponential(1 / li, N_mc)
        out.append(np.mean(0.5 * erfc(np.sqrt(beta * x * np.minimum(pi, Im_N0 / y) / 2))))
    return float(combine(out))
z, w = roots_legendre(160)
t = (z + 1) * 5
w = w * 5 * np.exp(-t * t / 2) / np.sqrt(2 * np.pi)

def analytic(beta, a, l, p, I):
    a, l, p = np.broadcast_arrays(a, l, p)
    r = a / p
    x = t * t / beta
    if np.isinf(I):
        F = -np.expm1(-r[..., None] * x)
    else:
        G = l / a * I
        F = -np.expm1(-r[..., None] * x) + np.exp(-r[..., None] * (x + G[..., None])) * x / (x + G[..., None])
    return combine(np.sum(F * w, axis=-1))

def plot_fig5_to_fig10(save_dir='figures'):
    folder = Path(save_dir)
    folder.mkdir(parents=True, exist_ok=True)
    checks = []

    def start():
        return plt.subplots(figsize=(6.5, 4.4))

    def finish(fig, ax, num, xlabel, log=True):
        ax.set(xlabel=xlabel, ylabel='BER' if log else 'Optimal relay position')
        if log:
            ax.set_yscale('log')
        ax.grid(True, alpha=0.25, which='both')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / f'fig{num}.png', dpi=220)
        plt.close(fig)

    def curve(ax, x, fn, label, mc=None):
        y = np.array([fn(v) for v in x])
        ax.plot(x, y, label=label)
        if mc:
            idx = range(0, len(x), max(1, len(x) // 8))
            xx = []
            yy = []
            for i in idx:
                val = mc(x[i])
                xx.append(x[i])
                yy.append(val)
                checks.append((label, float(x[i]), float(y[i]), float(val)))
            ax.plot(xx, yy, 'o', ms=3, fillstyle='none', label=label + ' MC')
    a, l = geometry([(0, 0), (0.5, 0.3), (0.7, 0.2), (1, 0)])
    fig, ax = start()
    x = np.arange(0, 41, 2)
    for p in ([10, 15, 20], [20, 15, 10]):
        curve(ax, x, lambda v: analytic(2, a, l, db(p), db(v)), str(p), lambda v: ber_montecarlo(2, a, l, db(p), db(v)))
    finish(fig, ax, 5, 'Im/N0 (dB)')
    fig, ax = start()
    for b in (2, 1):

        def fn(n):
            return analytic(b, *geometry(np.column_stack((np.linspace(0, 1, n + 1), np.zeros(n + 1)))), db(40), db(15))
        curve(ax, np.arange(2, 31), fn, f'{int(4 / b)}-QAM')
    finish(fig, ax, 7, 'Number of hops')
    d = np.arange(1, 100) / 100

    def relay(b, ds, p, I, L):
        ds = np.asarray(ds)
        a = np.stack([ds ** 3, (1 - ds) ** 3], axis=-1)
        l = np.stack([np.full_like(ds, np.hypot(*L) ** 3), np.hypot(ds - L[0], L[1]) ** 3], axis=-1)
        return analytic(b, a, l, p, I)
    fig, ax = start()
    for b in (2, 1):
        for I, label in [(db(10), 'Underlay'), (np.inf, 'Traditional')]:
            y = relay(b, d, db(20), I, (0.6, 0.4))
            ax.plot(d, y, label=f'{int(4 / b)}-QAM {label}')
            print('Fig8', b, label, d[np.argmin(y)], min(y))
    finish(fig, ax, 8, 'Relay position d')
    for num, x in [(9, np.arange(0, 11)), (10, np.arange(0, 31, 2))]:
        fig, ax = start()
        for L in ((0.8, 0.6), (0.4, 0.5)):
            y = [d[np.argmin(relay(2, d, db(25 if num == 9 else v), db(v if num == 9 else 10), L))] for v in x]
            ax.plot(x, y, 'o-', label=str(L), ms=3)
            print('Fig', num, L, y)
        ax.axhline(0.5, label='Traditional')
        finish(fig, ax, num, 'Im/N0 (dB)' if num == 9 else 'Pm/N0 (dB)', False)
    error = max((abs(row[2] - row[3]) for row in checks))
    print(f'Hình 5: {len(checks)} điểm Monte-Carlo, sai lệch BER lớn nhất {error:.3g}')
if __name__ == '__main__':
    import sys
    plot_fig5_to_fig10(sys.argv[1] if len(sys.argv) > 1 else 'figures')
