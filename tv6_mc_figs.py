"""
File: src/tv6_mc_figs.py
Phụ trách: TV6 - Nguyễn Thanh Tuấn
Nhiệm vụ:
  - Viết hàm ber_montecarlo(...) mô phỏng Monte-Carlo BER đầu cuối
  - Tìm vị trí trạm chuyển tiếp tối ưu d_{opt}
  - Vẽ và lưu 5 đồ thị: figures/fig5.png, fig7.png, fig8.png, fig9.png, fig10.png
"""

import numpy as np
from scipy.special import erfc
from src.tv1_params import get_scenario_params, ber_multihop
from src.tv4_exact import zeta_exact


def ber_montecarlo(beta, rho_an, rho_aL, Pm_N0, Im_N0, N_mc=10**6, seed=42):
    """
    Mô phỏng Monte-Carlo BER đầu cuối mạng DF N chặng:
      - Sinh N_mc mẫu biến mũ |c_{an}|^2 ~ Exp(mean=1/rho_an) và |c_{aL}|^2 ~ Exp(mean=1/rho_aL)
      - Tính SNR tức thời mu_{an} theo công thức (2)
      - Tính trung bình mẫu Q(sqrt(beta * mu_{an})) trên từng chặng rồi ghép qua ber_multihop
    """
    # TODO (Nguyễn Thanh Tuấn): Điền code mô phỏng Monte-Carlo tại đây
    raise NotImplementedError("TV6 chưa hoàn thiện hàm ber_montecarlo.")


def plot_fig5_to_fig10(save_dir="figures"):
    """Xuất Hình 5, Hình 7, Hình 8, Hình 9, Hình 10 vào thư mục figures/."""
    # TODO (Nguyễn Thanh Tuấn): Vẽ và lưu fig5.png, fig7.png, fig8.png, fig9.png, fig10.png
    pass
