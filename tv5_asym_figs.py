"""
File: src/tv5_asym_figs.py
Phụ trách: TV5 - Huỳnh Hoàng Giang
Nhiệm vụ:
  1. Kiểm tra tham số điều chế M-QAM - Công thức (9)-(12).
  2. Viết hàm tính giới hạn tiệm cận Định lý 1 (23) và Định lý 2 (24).
  3. Xuất 3 đồ thị giải tích + tiệm cận + Monte-Carlo: Hình 2, Hình 3, Hình 4.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erfcx

try:
    from src.tv1_params import get_scenario_params, ber_multihop
    from src.tv4_exact import zeta_exact
    from src.tv6_mc_figs import ber_montecarlo
except ImportError:
    from tv1_params import get_scenario_params, ber_multihop
    from tv4_exact import zeta_exact
    from tv6_mc_figs import ber_montecarlo


def modulation_params(M):
    """Công thức (9)-(12): Tính tham số chòm sao điều chế M-QAM (M = 2^h)."""
    h = int(np.log2(M))
    p = 3.0 / (M - 1)
    W = 2.0 ** ((h - 1) / 2.0)
    R = 2.0 ** ((h + 1) / 2.0)
    t = 6.0 / (W**2 + R**2 - 2.0)
    return h, p, W, R, t


def ber_asym_Pm(beta, G_an):
    """
    Công thức (23) - Định lý 1: Giới hạn của zeta(beta, G_an, varrho_an) khi P_{am} -> inf.
    Dùng erfcx(z) = exp(z^2)*erfc(z) để tránh tràn số (NaN) khi G_an lớn:
        exp(beta * G_an / 2) * Q(sqrt(beta * G_an)) = 0.5 * erfcx(sqrt(beta * G_an / 2))
    """
    is_scalar = np.isscalar(beta) and np.isscalar(G_an)
    b_arr = np.asarray(beta, dtype=float)
    G_arr = np.asarray(G_an, dtype=float)
    term = 0.5 * np.sqrt(2.0 * np.pi * b_arr * G_arr) * erfcx(np.sqrt(0.5 * b_arr * G_arr))
    res = 0.5 * (1.0 - term)
    return float(res) if is_scalar else res


def ber_asym_Im(beta, varrho_an):
    """
    Công thức (24) - Định lý 2: Giới hạn của zeta(beta, G_an, varrho_an) khi I_m -> inf.
    """
    is_scalar = np.isscalar(beta) and np.isscalar(varrho_an)
    b_arr = np.asarray(beta, dtype=float)
    r_arr = np.asarray(varrho_an, dtype=float)
    res = 0.5 * (1.0 - np.sqrt(b_arr / (b_arr + 2.0 * r_arr)))
    return float(res) if is_scalar else res


def _e2e_exact(beta, rho_an, rho_aL, Pm_N0, Im_N0):
    """Tính BER đầu cuối chính xác qua công thức (22) và (6)."""
    eps_an = rho_aL / rho_an
    G_an = eps_an * Im_N0
    varrho_an = rho_an / Pm_N0
    Be_hops = zeta_exact(beta, G_an, varrho_an)
    return ber_multihop(Be_hops)


def _e2e_asym_Pm(beta, rho_an, rho_aL, Im_N0):
    """Tính sàn lỗi BER đầu cuối khi P_{am} -> inf qua công thức (23) và (6)."""
    eps_an = rho_aL / rho_an
    G_an = eps_an * Im_N0
    Be_hops = ber_asym_Pm(beta, G_an)
    return ber_multihop(Be_hops)


def _e2e_asym_Im(beta, rho_an, Pm_N0):
    """Tính mức bão hòa BER đầu cuối khi I_m -> inf qua công thức (24) và (6)."""
    varrho_an = rho_an / Pm_N0
    Be_hops = ber_asym_Im(beta, varrho_an)
    return ber_multihop(Be_hops)


def plot_fig2_fig3_fig4(save_dir="figures", n_mc=1_000_000):
    """Xuất Hình 2, Hình 3 và Hình 4 theo đúng tham số Mục 5 bài báo."""
    folder = Path(save_dir)
    folder.mkdir(parents=True, exist_ok=True)
    prm = get_scenario_params(scenario=1, tau=3.0)
    rho_an, rho_aL = prm["rho_an"], prm["rho_aL"]

    # ------------------------------------------------------------------
    # HÌNH 2: BER theo Pm/N0 (0..20 dB), Im/N0 = 15 dB, tau = 3
    # ------------------------------------------------------------------
    Pm_dB_grid = np.linspace(0.0, 20.0, 41)
    Pm_dB_mc = np.arange(0.0, 21.0, 2.0)
    Im_lin = 10.0 ** (15.0 / 10.0)

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for name, beta, col, ls, mk in [
        ("2-QAM", 2, "#175478", "-", "o"),
        ("4-QAM", 1, "#A84917", "--", "s"),
    ]:
        ber_ex = [_e2e_exact(beta, rho_an, rho_aL, 10.0 ** (p / 10.0), Im_lin) for p in Pm_dB_grid]
        ber_as = _e2e_asym_Pm(beta, rho_an, rho_aL, Im_lin)
        ber_mc = [
            ber_montecarlo(beta, rho_an, rho_aL, 10.0 ** (p / 10.0), Im_lin, N_mc=n_mc, seed=42)
            for p in Pm_dB_mc
        ]
        ax.semilogy(Pm_dB_grid, ber_ex, color=col, linestyle=ls, lw=1.8, label=f"{name} (Chính xác)")
        ax.axhline(ber_as, color=col, linestyle=":", lw=1.4, label=f"{name} (Tiệm cận $P_m \\to \\infty$: {ber_as:.4f})")
        ax.semilogy(Pm_dB_mc, ber_mc, marker=mk, linestyle="none", color=col, mfc="white", ms=5, label=f"{name} (Monte-Carlo)")

    ax.set_xlabel(r"$\mathcal{P}_m/\mathcal{N}_0$ (dB)")
    ax.set_ylabel("End-to-End BER")
    ax.set_title(r"Hình 2: BER theo $\mathcal{P}_m/\mathcal{N}_0$ ($\mathcal{I}_m/\mathcal{N}_0 = 15$ dB, $\tau = 3$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "fig2.png", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # HÌNH 3: BER theo Im/N0 (0..44 dB), Pm/N0 = 15 dB, tau = 3
    # ------------------------------------------------------------------
    Im_dB_grid = np.linspace(0.0, 44.0, 45)
    Im_dB_mc = np.arange(0.0, 45.0, 4.0)
    Pm_lin = 10.0 ** (15.0 / 10.0)

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for name, beta, col, ls, mk in [
        ("2-QAM", 2, "#175478", "-", "o"),
        ("4-QAM", 1, "#A84917", "--", "s"),
    ]:
        ber_ex = [_e2e_exact(beta, rho_an, rho_aL, Pm_lin, 10.0 ** (i / 10.0)) for i in Im_dB_grid]
        ber_as = _e2e_asym_Im(beta, rho_an, Pm_lin)
        ber_mc = [
            ber_montecarlo(beta, rho_an, rho_aL, Pm_lin, 10.0 ** (i / 10.0), N_mc=n_mc, seed=42)
            for i in Im_dB_mc
        ]
        ax.semilogy(Im_dB_grid, ber_ex, color=col, linestyle=ls, lw=1.8, label=f"{name} (Chính xác)")
        ax.axhline(ber_as, color=col, linestyle=":", lw=1.4, label=f"{name} (Tiệm cận $\\mathcal{{I}}_m \\to \\infty$: {ber_as:.5f})")
        ax.semilogy(Im_dB_mc, ber_mc, marker=mk, linestyle="none", color=col, mfc="white", ms=5, label=f"{name} (Monte-Carlo)")

    ax.set_xlabel(r"$\mathcal{I}_m/\mathcal{N}_0$ (dB)")
    ax.set_ylabel("End-to-End BER")
    ax.set_title(r"Hình 3: BER theo $\mathcal{I}_m/\mathcal{N}_0$ ($\mathcal{P}_m/\mathcal{N}_0 = 15$ dB, $\tau = 3$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "fig3.png", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # HÌNH 4: BER theo hệ số suy hao tau in {2, 3, 4, 5}, Pm/N0 = 40 dB, Im/N0 = 15 dB
    # ------------------------------------------------------------------
    tau_vals = [2.0, 3.0, 4.0, 5.0]
    Pm40 = 10.0 ** (40.0 / 10.0)
    Im15 = 10.0 ** (15.0 / 10.0)

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for name, beta, col, ls, mk in [
        ("2-QAM", 2, "#175478", "-", "o"),
        ("4-QAM", 1, "#A84917", "--", "s"),
    ]:
        ber_ex = []
        ber_mc = []
        for tau in tau_vals:
            p_tau = get_scenario_params(scenario=1, tau=tau)
            ber_ex.append(_e2e_exact(beta, p_tau["rho_an"], p_tau["rho_aL"], Pm40, Im15))
            ber_mc.append(ber_montecarlo(beta, p_tau["rho_an"], p_tau["rho_aL"], Pm40, Im15, N_mc=n_mc, seed=42))

        ax.semilogy(tau_vals, ber_ex, color=col, linestyle=ls, lw=1.8, label=f"{name} (Chính xác)")
        ax.semilogy(tau_vals, ber_mc, marker=mk, linestyle="none", color=col, mfc="white", ms=5.5, label=f"{name} (Monte-Carlo)")

    ax.set_xticks(tau_vals)
    ax.set_xlabel(r"Hệ số suy hao đường truyền $\tau$")
    ax.set_ylabel("End-to-End BER")
    ax.set_title(r"Hình 4: BER theo $\tau$ ($\mathcal{P}_m/\mathcal{N}_0 = 40$ dB, $\mathcal{I}_m/\mathcal{N}_0 = 15$ dB)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "fig4.png", dpi=220)
    plt.close(fig)
    print(f"Đã xuất thành công fig2.png, fig3.png, fig4.png vào thư mục '{save_dir}/'.")


if __name__ == "__main__":
    for M in (2, 4):
        print(f"{M}-QAM (h, p, W, R, t):", modulation_params(M))
    plot_fig2_fig3_fig4(save_dir="figures", n_mc=1_000_000)
