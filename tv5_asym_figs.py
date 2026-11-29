"""
File: src/tv5_asym_figs.py
Phụ trách: TV5 - Huỳnh Hoàng Giang
Nhiệm vụ:
  - Viết hàm ber_asym_Pm(beta, G_an) tính tiệm cận Định lý 1 - công thức (23)
  - Viết hàm ber_asym_Im(beta, varrho_an) tính tiệm cận Định lý 2 - công thức (24)
  - Vẽ và lưu 3 đồ thị: figures/fig2.png, figures/fig3.png, figures/fig4.png
"""

import numpy as np
from scipy.special import erfcx
from src.tv1_params import get_scenario_params, ber_multihop
from src.tv4_exact import zeta_exact


def ber_asym_Pm(beta, G_an):
    """Công thức (23): Giới hạn khi P_{am} -> inf (sàn lỗi error floor)."""
    # TODO (Huỳnh Hoàng Giang): Điền công thức (23) dùng erfcx tại đây
    raise NotImplementedError("TV5 chưa hoàn thiện hàm ber_asym_Pm.")


def ber_asym_Im(beta, varrho_an):
    """Công thức (24): Giới hạn khi I_m -> inf (suy biến về mạng truyền thống)."""
    # TODO (Huỳnh Hoàng Giang): Điền công thức (24) tại đây
    raise NotImplementedError("TV5 chưa hoàn thiện hàm ber_asym_Im.")


def plot_fig2_fig3_fig4(save_dir="figures"):
    """Xuất Hình 2, Hình 3, Hình 4 vào thư mục figures/."""
    # TODO (Huỳnh Hoàng Giang): Vẽ và lưu fig2.png, fig3.png, fig4.png
    pass
