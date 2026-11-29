"""
File: src/tv3_numint.py
Phụ trách: TV3 - Nguyễn Tâm
Nhiệm vụ:
  - Viết hàm zeta_numint(beta, G_an, varrho_an) tính trực tiếp tích phân (17)
    bằng scipy.integrate.quad để xuất bộ số liệu chuẩn cho TV4 đối chiếu.
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import erfc


def q_func(z):
    """Hàm Q Gaussian: Q(z) = 0.5 * erfc(z / sqrt(2))."""
    return 0.5 * erfc(np.asarray(z) / np.sqrt(2.0))


def zeta_numint(beta, G_an, varrho_an):
    """Công thức (17) & (18): Tính tích phân hạt nhân bằng phương pháp số."""
    # TODO (Nguyễn Tâm): Dùng scipy.integrate.quad tính tích phân (18)
    raise NotImplementedError("TV3 chưa hoàn thiện hàm zeta_numint.")
