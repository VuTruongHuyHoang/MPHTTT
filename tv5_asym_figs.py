"""
File: src/tv5_asym_figs.py
Phụ trách: TV5 - Huỳnh Hoàng Giang
Nội dung:
  1. Kiểm tra tham số điều chế M-QAM - Công thức (9)-(12)
  2. Hàm tính giới hạn tiệm cận Định lý 1 (23) và Định lý 2 (24)
  3. Mô phỏng Monte-Carlo xu hướng BER mạng 3 chặng DF
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc, erfcx

# Tọa độ mặc định Kịch bản 1 (Mạng 3 chặng, Mục 5 bài báo)
USERS_DEFAULT = np.array([
    [0.0, 0.0],   # U0
    [0.5, 0.3],   # U1
    [0.7, 0.2],   # U2
    [1.0, 0.0]    # U3
])
LR_DEFAULT = np.array([0.6, 0.4])


def modulation_params(M):
    """Công thức (9)-(12): Tính tham số chòm sao điều chế M-QAM (M = 2^h)."""
    h = int(np.log2(M))
    p = 3.0 / (M - 1)
    W = 2.0 ** ((h - 1) / 2.0)
    R = 2.0 ** ((h + 1) / 2.0)
    t = 6.0 / (W**2 + R**2 - 2.0)
    return h, p, W, R, t


def Q(x):
    """Hàm Q Gaussian: Q(x) = 0.5 * erfc(x / sqrt(2))."""
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


def ber_inst(snr, beta):
    """BER tức thời Q(sqrt(beta * SNR)) với beta=2 (2-QAM), beta=1 (4-QAM)."""
    return Q(np.sqrt(beta * snr))


def ber_asym_Pm(beta, G_an):
    """
    Công thức (23) - Định lý 1: Giới hạn của zeta(beta, G_an, varrho_an) khi P_{am} -> inf.
    Dùng erfcx(z) = exp(z^2)*erfc(z) để tránh tràn số (NaN) khi G_an lớn:
        exp(beta * G_an / 2) * Q(sqrt(beta * G_an)) = 0.5 * erfcx(sqrt(beta * G_an / 2))
    """
    G_an = np.asarray(G_an, dtype=float)
    term = 0.5 * np.sqrt(2.0 * np.pi * beta * G_an) * erfcx(np.sqrt(0.5 * beta * G_an))
    return 0.5 * (1.0 - term)


def ber_asym_Im(beta, varrho_an):
    """
    Công thức (24) - Định lý 2: Giới hạn của zeta(beta, G_an, varrho_an) khi I_m -> inf.
    """
    varrho_an = np.asarray(varrho_an, dtype=float)
    return 0.5 * (1.0 - np.sqrt(beta / (beta + 2.0 * varrho_an)))


def simulate_ber(Pm_dB, Im_dB, beta, n_samples=100_000, seed=2026,
                 users=USERS_DEFAULT, licensed_receiver=LR_DEFAULT, tau=3.0, N0=1.0):
    """Mô phỏng Monte-Carlo BER đầu cuối mạng 3-hop DF theo công thức (6)."""
    rng = np.random.default_rng(seed)
    Pm = 10.0 ** (Pm_dB / 10.0)
    Im = 10.0 ** (Im_dB / 10.0)
    hop_ber = []

    for hop in range(len(users) - 1):
        tx = users[hop]
        rx = users[hop + 1]
        d_an = np.linalg.norm(tx - rx)
        d_aL = np.linalg.norm(tx - licensed_receiver)

        # Kênh Rayleigh fading: độ lợi công suất phân bố mũ với trung bình d^(-tau)
        mean_an = max(d_an, 1e-12) ** (-tau)
        mean_aL = max(d_aL, 1e-12) ** (-tau)
        h_an = rng.exponential(mean_an, n_samples)
        h_aL = rng.exponential(mean_aL, n_samples)

        # Luật điều khiển công suất Underlay & công suất phát cực đại
        Pa = np.minimum(Im / np.maximum(h_aL, 1e-15), Pm)
        snr = Pa * h_an / N0
        hop_ber.append(float(np.mean(ber_inst(snr, beta))))

    # BER đầu cuối theo công thức (6) của bài báo
    ber_e2e = 0.0
    N = len(hop_ber)
    for n in range(N):
        term = hop_ber[n]
        for j in range(n + 1, N):
            term *= (1.0 - 2.0 * hop_ber[j])
        ber_e2e += term
    return float(ber_e2e), hop_ber


def plot_tv5_trends(save_dir=None):
    """Vẽ 2 đồ thị khảo sát xu hướng BER theo Pm/N0 và Im/N0 của TV5."""
    samples = 100_000

    # 1. BER theo Pm/N0 (Im/N0 = 15 dB)
    Pm_values = np.arange(0, 31, 2)
    plt.figure(figsize=(8, 5))
    for name, beta in [("2-QAM", 2), ("4-QAM", 1)]:
        vals = [max(simulate_ber(p_db, 15, beta, samples, seed=2026)[0], 1e-12)
                for p_db in Pm_values]
        plt.semilogy(Pm_values, vals, marker="o", label=name)
    plt.xlabel("Pm/N0 (dB)")
    plt.ylabel("End-to-end BER")
    plt.title("BER vs maximum transmit power (Im/N0 = 15 dB)")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/tv5_ber_vs_Pm.png", dpi=200)
    else:
        plt.show()

    # 2. BER theo Im/N0 (Pm/N0 = 15 dB)
    Im_values = np.arange(0, 46, 3)
    plt.figure(figsize=(8, 5))
    for name, beta in [("2-QAM", 2), ("4-QAM", 1)]:
        vals = [max(simulate_ber(15, i_db, beta, samples, seed=2026)[0], 1e-12)
                for i_db in Im_values]
        plt.semilogy(Im_values, vals, marker="o", label=name)
    plt.xlabel("Im/N0 (dB)")
    plt.ylabel("End-to-end BER")
    plt.title("BER vs maximum interference power (Pm/N0 = 15 dB)")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/tv5_ber_vs_Im.png", dpi=200)
    else:
        plt.show()


if __name__ == "__main__":
    for M in (2, 4):
        print(f"{M}-QAM (h, p, W, R, t):", modulation_params(M))
    ber_e2e, ber_hops = simulate_ber(15, 15, beta=2, n_samples=100_000)
    print("BER từng hop (2-QAM, Pm=15dB, Im=15dB):", np.round(ber_hops, 6))
    print("BER end-to-end:", round(ber_e2e, 6))
