"""
File: main_run_all.py
Phụ trách: TV1 - Huy Hoàng (Nhóm trưởng)
Nhiệm vụ: Chạy kiểm chứng toàn bộ các module (TV1 -> TV6) và xuất đủ 8 đồ thị.
"""

import sys
from pathlib import Path
import numpy as np

# Đảm bảo import hoạt động bất kể chạy từ thư mục gốc hay từ trong src/
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tv1_params import get_scenario_params, ber_multihop
from src.tv2_snr import verify_snr_distribution
from src.tv3_numint import zeta_numint
from src.tv4_exact import zeta_exact
from src.tv5_asym_figs import plot_fig2_fig3_fig4
from src.tv6_mc_figs import plot_fig5_to_fig10


def main():
    print("=================================================================")
    print(" KIỂM TRA HỆ THỐNG MÔ PHỎNG MẠNG VÔ TUYẾN NHẬN THỨC UNDERLAY")
    print("=================================================================")

    # 1. Kiểm tra tham số & công thức (6) của TV1
    prm = get_scenario_params(scenario=1, tau=3.0)
    print("[TV1] 1/rho_an (Mạng 3 chặng):", np.round(1.0 / prm["rho_an"], 4))
    Be_sample = [0.05, 0.02, 0.03]
    print("[TV1] BER đầu cuối thử nghiệm (6):", round(ber_multihop(Be_sample), 6))

    # 2. Kiểm chứng CDF & PDF của TV2
    verify_snr_distribution(G_an=15.0, varrho_an=0.2, n_samples=1_000_000, save_plot=True)

    # 3. Kiểm chứng chéo tích phân số (TV3) vs dạng đóng (TV4) < 10^{-12}
    print("\n[TV3 vs TV4] Kiểm tra sai số tích phân hạt nhân zeta:")
    test_cases = [(1, 1.0, 0.1), (2, 1.0, 0.1), (2, 1e5, 1e-5), (1, 10.0, 0.5)]
    max_err = 0.0
    for beta, G, r in test_cases:
        v_num = zeta_numint(beta, G, r)
        v_ext = zeta_exact(beta, G, r)
        err = abs(v_num - v_ext)
        max_err = max(max_err, err)
        print(f"  (beta={beta}, G={G}, r={r}) -> |TV3 - TV4| = {err:.3e}")
    assert max_err < 1e-12, f"Sai số vượt ngưỡng 1e-12: {max_err}"
    print(f"  => ĐẠT CHUẨN! Sai số lớn nhất = {max_err:.3e} (< 1e-12)")

    # 4. Xuất toàn bộ 8 đồ thị của bài báo vào thư mục figures/
    print("\n[TV5] Đang xuất Hình 2, Hình 3, Hình 4...")
    plot_fig2_fig3_fig4(save_dir="figures", n_mc=1_000_000)

    print("\n[TV6] Đang xuất Hình 5, Hình 7, Hình 8, Hình 9, Hình 10...")
    plot_fig5_to_fig10(save_dir="figures")

    print("\n=================================================================")
    print(" HOÀN TẤT! Toàn bộ 8 đồ thị đã được lưu trong thư mục 'figures/'.")
    print("=================================================================")


if __name__ == "__main__":
    main()
