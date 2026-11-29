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
    Công thức (22): Biểu thức dạng đóng chính xác của zeta(beta, G_an, varrho_an).
    Gợi ý chống tràn số:
        exp(beta * G_an / 2) * Q(sqrt((beta + 2*varrho_an) * G_an))
        = 0.5 * exp(-varrho_an * G_an) * erfcx(sqrt((beta + 2*varrho_an) * G_an / 2))
    """
    # TODO (Đặng Tấn Khoa): Điền công thức (22) sử dụng erfcx tại đây
    raise NotImplementedError("TV4 chưa hoàn thiện hàm zeta_exact.")
