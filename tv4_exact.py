"""
File: src/tv4_exact.py
Phụ trách: TV4 - Đặng Tấn Khoa
Nhiệm vụ:
  - Viết hàm zeta_exact(beta, G_an, varrho_an) tính công thức dạng đóng (22).
  - Lưu ý dùng scipy.special.erfcx để tránh lỗi tràn số (NaN) khi I_m/N_0 lớn.
  - Kiểm tra sai số với zeta_numint của TV3 phải < 10^{-12}.
"""

import numpy as np
from scipy.special import erfcx


def zeta_exact(beta, G_an, varrho_an):
    """
    Tinh zeta theo cong thuc (22).
    beta > 0, G_an > 0, varrho_an >= 0.
    """

    beta, G, r = (
        np.asarray(value, dtype=float)
        for value in (beta, G_an, varrho_an)
    )

    if (
        np.any(~np.isfinite(beta) | (beta <= 0))
        or np.any(~np.isfinite(G) | (G <= 0))
        or np.any(~np.isfinite(r) | (r < 0))
    ):
        raise ValueError(
            "Can beta > 0, G_an > 0, varrho_an >= 0."
        )

    K = beta + 2 * r
    s = np.sqrt(beta / K)
    z = np.sqrt(0.5 * K * G)

    # Han che sai so lam tron
    one_minus_s = (2 * r / K) / (1 + s)

    # Tinh bang ham erfcx
    residual = 1 - np.sqrt(np.pi) * (z * erfcx(z))

    # Xu ly khi z lon
    z_tail = np.maximum(z, 50.0)
    v = (0.5 / z_tail) / z_tail

    residual = np.where(
        z < 50,
        residual,
        v * (1 - v * (3 - v * (15 - 105 * v)))
    )

    return 0.5 * (
        one_minus_s + s * np.exp(-G * r) * residual
    )


# KIEM TRA KET QUA TV4
test_cases = [
    (1, 1.0, 0.1),
    (2, 1.0, 0.1),
    (2, 1e5, 1e-5)
]

print("KET QUA KIEM TRA TV4")
print("-" * 45)

for beta, G, r in test_cases:
    result = zeta_exact(beta, G, r)

    print(f"β = {beta}, Gₐₙ = {G}, ϱₐₙ = {r}")
    print(f"ζ TV4 = {result:.15f}")
    print("-" * 45)
