"""
File: src/tv3_numint.py
Phụ trách: TV3 - Nguyễn Tâm
Nhiệm vụ:
  - Viết hàm zeta_numint(beta, G_an, varrho_an) tính trực tiếp tích phân (17)-(18)
    bằng scipy.integrate.quad để xuất bộ số liệu chuẩn cho TV4 đối chiếu.
"""

import csv
import numpy as np
from scipy.integrate import quad
from scipy.special import erfc


def q_func(z):
    """Hàm Q Gaussian: Q(z) = 0.5 * erfc(z / sqrt(2))."""
    return 0.5 * erfc(np.asarray(z) / np.sqrt(2.0))


def zeta_numint(beta, G_an, varrho_an):
    """Công thức (17) & (18): Tính tích phân hạt nhân bằng phương pháp số.

    Sử dụng dạng biến đổi (18):
        zeta(beta, G_an, varrho_an)
        = (1 / sqrt(2*pi)) * int_0^inf F_{mu_an}(t^2 / beta) * exp(-t^2 / 2) dt

    Tham số:
        beta (float): Hệ số điều chế (beta = 2 cho 2-QAM, beta = 1 cho 4-QAM).
        G_an (float): Tham số ngưỡng nhiễu chuẩn hóa (> 0, hỗ trợ cả np.inf).
        varrho_an (float): Tham số công suất chuẩn hóa (> 0).

    Trả về:
        float: Giá trị tích phân hạt nhân zeta.
    """
    beta = float(beta)
    G_an = float(G_an)
    varrho_an = float(varrho_an)

    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta phải là số hữu hạn và lớn hơn 0; nhận được {beta!r}")
    if np.isnan(G_an) or G_an <= 0.0:
        raise ValueError(f"G_an phải lớn hơn 0; nhận được {G_an!r}")
    if not np.isfinite(varrho_an) or varrho_an <= 0.0:
        raise ValueError(f"varrho_an phải là số hữu hạn và lớn hơn 0; nhận được {varrho_an!r}")

    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
    is_inf_G = np.isinf(G_an)
    exp_G_rho = 0.0 if is_inf_G else np.exp(-G_an * varrho_an)

    def integrand(t):
        t2 = t * t
        exp_term = np.exp(-varrho_an * t2 / beta)
        if is_inf_G:
            cdf_val = 1.0 - exp_term
        else:
            cdf_val = 1.0 - exp_term + exp_G_rho * (t2 / (t2 + beta * G_an)) * exp_term
        return inv_sqrt_2pi * cdf_val * np.exp(-0.5 * t2)

    value, _ = quad(
        integrand,
        0.0,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-12,
        limit=300,
    )
    return float(value)


def generate_benchmark_table(csv_path="tv3_benchmark.csv"):
    """Xuất bộ số liệu chuẩn tại nhiều mức (G_an, varrho_an) để TV4 đối chiếu."""
    grid_cases = [
        (f"grid_{G:g}_{rho:g}", G, rho)
        for G, rho in [
            (0.5, 0.02), (0.5, 0.20), (0.5, 1.00),
            (2.0, 0.02), (2.0, 0.20), (2.0, 1.00),
            (10.0, 0.02), (10.0, 0.20), (10.0, 1.00),
        ]
    ]

    # Mô hình mạng 3 chặng trong Mục 5 của bài báo (P_am/N0 = I_m/N0 = 15 dB, tau = 3)
    users = [(0.0, 0.0), (0.5, 0.3), (0.7, 0.2), (1.0, 0.0)]
    lr = (0.6, 0.4)
    tau = 3.0
    snr_lin = 10.0 ** (15.0 / 10.0)
    hop_cases = []
    for i in range(3):
d_an = np.hypot(users[i + 1][0] - users[i][0], users[i + 1][1] - users[i][1])
        d_aL = np.hypot(lr[0] - users[i][0], lr[1] - users[i][1])
        rho_an = d_an ** tau
        rho_aL = d_aL ** tau
        varrho_an = rho_an / snr_lin
        G_an = (rho_aL / rho_an) * snr_lin
        hop_cases.append((f"paper_3hop_hop_{i + 1}", G_an, varrho_an))

    extreme_cases = [
        ("extreme_Pm40_Im40", 10000.0, 1e-5),
        ("extreme_Pm40_Im0", 1.0, 1e-5),
        ("extreme_Pm0_Im40", 10000.0, 0.2),
        ("extreme_Pm40_Im-10", 0.05, 1e-5),
    ]

    all_cases = grid_cases + hop_cases + extreme_cases
    rows = []
    for label, G_an, varrho_an in all_cases:
        z2 = zeta_numint(2.0, G_an, varrho_an)  # 2-QAM (beta = 2)
        z1 = zeta_numint(1.0, G_an, varrho_an)  # 4-QAM (beta = 1)
        rows.append((label, G_an, varrho_an, z2, z1))

    if csv_path:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["case", "G_an", "varrho_an", "zeta_2QAM_beta2", "zeta_4QAM_beta1"])
            for label, G_an, varrho_an, z2, z1 in rows:
                writer.writerow([label, f"{G_an:.12g}", f"{varrho_an:.12g}", f"{z2:.15e}", f"{z1:.15e}"])

    return rows


if __name__ == "__main__":
    results = generate_benchmark_table("tv3_benchmark.csv")
    print(f"{'Case':22s} {'G_an':>12s} {'varrho_an':>12s} {'beta=2 (2-QAM)':>22s} {'beta=1 (4-QAM)':>22s}")
    for label, G_an, varrho_an, z2, z1 in results:
        print(f"{label:22s} {G_an:12.6g} {varrho_an:12.6g} {z2:22.15e} {z1:22.15e}")
