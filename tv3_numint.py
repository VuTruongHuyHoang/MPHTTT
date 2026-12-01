"""
File: src/tv3_numint.py
Phụ trách: TV3 - Nguyễn Tâm
Nhiệm vụ:
- Viết hàm zeta_numint(beta, G_an, varrho_an) tính trực tiếp tích phân (17)
  thông qua dạng biến đổi (18) bằng scipy.integrate.quad.
- Xuất bộ số liệu chuẩn tại nhiều mức (G_an, varrho_an) để đối chiếu với
  công thức dạng đóng zeta_exact của TV4 (yêu cầu sai số < 10^{-12}).
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import erfc


def q_func(z):
    """Hàm Q Gaussian một chiều: Q(z) = 0.5 * erfc(z / sqrt(2))."""
    return 0.5 * erfc(np.asarray(z, dtype=float) / np.sqrt(2.0))


def cdf_snr(x, G_an, varrho_an):
    """
    Công thức (4) dạng chuẩn hóa: Hàm phân phối tích lũy F_{\mu_{an}}(x).
    Dùng -expm1(-varrho_an * x) thay cho (1 - exp(-varrho_an * x)) để giữ
    độ chính xác 16 chữ số thập phân khi varrho_an rất nhỏ (ví dụ 10^{-5}).
    """
    if x <= 0.0:
        return 0.0
    term_trad = -np.expm1(-varrho_an * x)
    term_cogn = (x / (x + G_an)) * np.exp(-varrho_an * (x + G_an))
    return term_trad + term_cogn


def _zeta_numint_scalar(beta, G_an, varrho_an):
    """Tính tích phân (18) cho bộ tham số vô hướng (beta, G_an, varrho_an)."""
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)

    # Biểu thức dưới dấu tích phân của công thức (18):
    # \zeta(\beta, G_{an}, \varrho_{an}) = (1/\sqrt{2\pi}) \int_0^\infty F_{\mu_{an}}(t^2/\beta) e^{-t^2/2} dt
    def integrand(t):
        x = (t * t) / beta
        return inv_sqrt_2pi * cdf_snr(x, G_an, varrho_an) * np.exp(-0.5 * t * t)

    val, _ = quad(integrand, 0.0, np.inf, epsabs=1e-14, epsrel=1e-14, limit=200)
    return float(val)


def zeta_numint(beta, G_an, varrho_an):
    """
    Công thức (17) & (18): Tính tích phân hạt nhân bằng phương pháp số.
    Hỗ trợ cả tham số vô hướng (trả về float) và mảng NumPy (trả về ndarray).
    Điều kiện: beta > 0, G_an > 0, varrho_an >= 0.
    """
    b_arr, G_arr, r_arr = (
        np.asarray(value, dtype=float)
        for value in (beta, G_an, varrho_an)
    )

    if (
        np.any(~np.isfinite(b_arr) | (b_arr <= 0.0))
        or np.any(~np.isfinite(G_arr) | (G_arr <= 0.0))
        or np.any(~np.isfinite(r_arr) | (r_arr < 0.0))
    ):
        raise ValueError("Cần thỏa mãn beta > 0, G_an > 0, varrho_an >= 0.")

    # Nếu đầu vào là các số vô hướng, trả về trực tiếp kiểu float
    if b_arr.ndim == 0 and G_arr.ndim == 0 and r_arr.ndim == 0:
        return _zeta_numint_scalar(float(b_arr), float(G_arr), float(r_arr))

    # Nếu đầu vào là mảng, broadcast và tính từng phần tử
    vec_func = np.vectorize(_zeta_numint_scalar, otypes=[float])
    return vec_func(b_arr, G_arr, r_arr)


if __name__ == "__main__":
    # Bộ test chuẩn đồng bộ với TV4 (Đặng Tấn Khoa) để đối chiếu chéo
    test_cases = [
        (1, 1.0, 0.1),
        (2, 1.0, 0.1),
        (2, 1e5, 1e-5),
        (1, 10.0, 0.5),
        (2, 100.0, 0.01),
    ]

    # Thử nạp hàm zeta_exact của TV4 nếu có sẵn cùng thư mục để kiểm tra sai số
    try:
        from tv4_exact import zeta_exact
        has_tv4 = True
    except ImportError:
        has_tv4 = False

    print("KET QUA KIEM TRA TV3 (TICH PHAN SO CONG THUC 18)")
    print("-" * 62)

    for beta, G, r in test_cases:
        res_tv3 = zeta_numint(beta, G, r)
        print(f"β = {beta}, Gₐₙ = {G}, ϱₐₙ = {r}")
        print(f"ζ TV3 (numint) = {res_tv3:.15f}")

        if has_tv4:
            res_tv4 = float(zeta_exact(beta, G, r))
            abs_err = abs(res_tv3 - res_tv4)
            status = "DAT (< 1e-12)" if abs_err < 1e-12 else "CAN KIEM TRA"
            print(f"ζ TV4 (exact)  = {res_tv4:.15f}")
            print(f"Sai số |TV3 - TV4| = {abs_err:.3e}  [{status}]")

        print("-" * 62)
