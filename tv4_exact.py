"""
File: src/tv4_exact.py
Phụ trách: TV4 - Đặng Tấn Khoa
Nhiệm vụ:
  - Viết hàm zeta_exact(beta, G_an, varrho_an) tính công thức dạng đóng (22).
  - Dùng scipy.special.erfcx để tránh lỗi tràn số (NaN) khi I_m/N_0 lớn.
  - Kiểm tra sai số với zeta_numint của TV3 phải < 10^{-12}.
"""

import numpy as np
from scipy.special import erfcx


def zeta_exact(beta, G_an, varrho_an):
    """
    Tính tích phân hạt nhân zeta(beta, G_an, varrho_an) theo công thức dạng đóng (22).
    Điều kiện: beta > 0, G_an > 0, varrho_an >= 0.
    """
    is_scalar = np.isscalar(beta) and np.isscalar(G_an) and np.isscalar(varrho_an)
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

    K = b_arr + 2.0 * r_arr
    s = np.sqrt(b_arr / K)
    z = np.sqrt(0.5 * K * G_arr)

    # Khử triệt tiêu số học khi r_arr nhỏ: 1 - sqrt(beta / (beta + 2r))
    one_minus_s = (2.0 * r_arr / K) / (1.0 + s)

    # Tính ổn định 1 - sqrt(pi) * z * erfcx(z)
    residual = 1.0 - np.sqrt(np.pi) * (z * erfcx(z))

    # Khai triển tiệm cận khi z >= 50 để tránh mất chữ số có nghĩa
    z_tail = np.maximum(z, 50.0)
    v = (0.5 / z_tail) / z_tail
    residual = np.where(
        z < 50.0,
        residual,
        v * (1.0 - v * (3.0 - v * (15.0 - 105.0 * v)))
    )

    res = 0.5 * (one_minus_s + s * np.exp(-G_arr * r_arr) * residual)
    return float(res) if is_scalar else res


if __name__ == "__main__":
    test_cases = [
        (1, 1.0, 0.1),
        (2, 1.0, 0.1),
        (2, 1e5, 1e-5),
        (1, 10.0, 0.5),
        (2, 100.0, 0.01),
    ]

    print("KẾT QUẢ KIỂM TRA TV4 (CÔNG THỨC DẠNG ĐÓNG 22)")
    print("-" * 50)
    for beta, G, r in test_cases:
        result = zeta_exact(beta, G, r)
        print(f"beta = {beta}, G_an = {G}, varrho_an = {r}")
        print(f"zeta TV4 = {result:.15f}")
        print("-" * 50)
