"""
File: src/tv2_snr.py
Phụ trách: TV2 - Yến Nhi
Nhiệm vụ:
  - Viết hàm cdf_snr(x, G_an, varrho_an) tính công thức (4) dạng chuẩn hóa
  - Viết hàm pdf_snr(x, G_an, varrho_an) tính công thức (5) dạng chuẩn hóa
  - Sinh 10^6 mẫu biến mũ kiểm tra tích phân PDF = 1, đối chiếu CDF và vẽ khớp Histogram
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid


def cdf_snr(x, G_an, varrho_an):
    """
    Công thức (4) dạng chuẩn hóa:
        F_{\mu_{an}}(x) = 1 - e^{-\varrho_{an} x} + \frac{x}{x + G_{an}} e^{-\varrho_{an}(x + G_{an})}, x >= 0
    với G_{an} = \epsilon_{an} I_m / N_n và \varrho_{an} = \rho_{an} N_n / P_{am}.
    """
    is_scalar = np.isscalar(x)
    x_arr = np.asarray(x, dtype=float)

    cdf = np.zeros_like(x_arr, dtype=float)
    mask = x_arr >= 0.0
    xm = x_arr[mask]

    term_trad = -np.expm1(-varrho_an * xm)
    term_cogn = (xm / (xm + G_an)) * np.exp(-varrho_an * (xm + G_an))
    cdf[mask] = term_trad + term_cogn
    return float(cdf) if is_scalar else cdf


def pdf_snr(x, G_an, varrho_an):
    """
    Công thức (5) dạng chuẩn hóa (đạo hàm của F_{\mu_{an}}(x)):
        f_{\mu_{an}}(x) = \varrho_{an} e^{-\varrho_{an} x} \left(1 - \frac{x e^{-G_{an}\varrho_{an}}}{x + G_{an}}\right)
                          + \frac{G_{an} e^{-G_{an}\varrho_{an}} e^{-\varrho_{an} x}}{(x + G_{an})^2}, x >= 0
    """
    is_scalar = np.isscalar(x)
    x_arr = np.asarray(x, dtype=float)

    pdf = np.zeros_like(x_arr, dtype=float)
    mask = x_arr >= 0.0
    xm = x_arr[mask]

    exp_rx = np.exp(-varrho_an * xm)
    exp_Gr = np.exp(-G_an * varrho_an)
    denom = xm + G_an

    term1 = varrho_an * exp_rx * (1.0 - (xm * exp_Gr) / denom)
    term2 = (G_an * exp_Gr * exp_rx) / (denom ** 2)
    pdf[mask] = term1 + term2
    return float(pdf) if is_scalar else pdf


def verify_snr_distribution(G_an=15.0, varrho_an=0.2, n_samples=1_000_000, save_plot=True):
    """Kiểm chứng công thức (4) và (5) bằng 10^6 mẫu Monte-Carlo."""
    print("=================================================================")
    print(" KIỂM CHỨNG PHÂN PHỐI SNR TỨC THỜI MU_{an} (TV2)")
    print(f" Tham số đầu vào: G_an = {G_an}, varrho_an = {varrho_an}, N = {n_samples:,}")
    print("=================================================================")

    x_grid = np.linspace(0.0, 150.0, 300_001)
    area_pdf = trapezoid(pdf_snr(x_grid, G_an, varrho_an), x_grid)
    print(f"[1] Tích phân số PDF trên [0, 150] : {area_pdf:.8f} (Chuẩn lý thuyết = 1.0)")

    # Sinh g_{an} = rho_{an}|c_{an}|^2 ~ Exp(1) và g_{aL} = rho_{aL}|c_{aL}|^2 ~ Exp(1)
    # Khi đó: mu_{an} = min(I_m / |c_{aL}|^2, P_{am}) * |c_{an}|^2 / N_n
    #                 = min(G_{an} / g_{aL}, 1 / varrho_{an}) * g_{an}
    rng = np.random.default_rng(2026)
    g_an = rng.exponential(scale=1.0, size=n_samples)
    g_aL = rng.exponential(scale=1.0, size=n_samples)
    mu_samples = np.minimum(G_an / g_aL, 1.0 / varrho_an) * g_an

    x_checkpoints = np.array([0.5, 2.0, 5.0, 10.0, 15.0])
    cdf_theory = cdf_snr(x_checkpoints, G_an, varrho_an)
    cdf_empirical = np.array([np.mean(mu_samples <= val) for val in x_checkpoints])

    print("\n[2] Đối chiếu CDF lý thuyết (4) vs Monte-Carlo (10^6 mẫu):")
    for xv, ct, ce in zip(x_checkpoints, cdf_theory, cdf_empirical):
        print(f"    x = {xv:4.1f} | Lý thuyết: {ct:.6f} | Thực nghiệm: {ce:.6f} | Sai số: {abs(ct - ce):.2e}")

    if save_plot:
        os.makedirs("figures", exist_ok=True)
        x_max_plot = 20.0
        bins = np.linspace(0.0, x_max_plot, 51)
        x_smooth = np.linspace(0.0, x_max_plot, 500)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
        ax1.hist(mu_samples[mu_samples <= x_max_plot], bins=bins, density=True, alpha=0.55,
                 color="steelblue", edgecolor="white", label="Histogram ($10^6$ mẫu)")
        ax1.plot(x_smooth, pdf_snr(x_smooth, G_an, varrho_an), "r-", lw=2.2, label="PDF lý thuyết (5)")
        ax1.set_title("So sánh PDF (5) và Histogram")
        ax1.set_xlabel("SNR tức thời $x$")
        ax1.set_ylabel("Mật độ xác suất")
        ax1.grid(True, ls=":", alpha=0.6)
        ax1.legend()

        mu_sorted = np.sort(mu_samples)
        ecdf_y = np.arange(1, n_samples + 1) / n_samples
        ax2.plot(mu_sorted[::2000], ecdf_y[::2000], "bo", markersize=4, fillstyle="none", label="CDF thực nghiệm")
        ax2.plot(x_smooth, cdf_snr(x_smooth, G_an, varrho_an), "r-", lw=2.0, label="CDF lý thuyết (4)")
        ax2.set_xlim([0.0, x_max_plot])
        ax2.set_ylim([0.0, 1.02])
        ax2.set_title("So sánh CDF (4) và thực nghiệm")
        ax2.set_xlabel("SNR tức thời $x$")
        ax2.set_ylabel("Xác suất tích lũy")
        ax2.grid(True, ls=":", alpha=0.6)
        ax2.legend(loc="lower right")

        plt.tight_layout()
        plt.savefig(os.path.join("figures", "tv2_snr_verify.png"), dpi=300)
        plt.close()
        print("[3] Đã lưu biểu đồ tại: figures/tv2_snr_verify.png")


if __name__ == "__main__":
    verify_snr_distribution()
