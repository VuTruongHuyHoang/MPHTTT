"""
File: main_run_all.py
Phụ trách: TV1 - Huy Hoàng (Nhóm trưởng)
Mô tả: Tệp chạy kiểm tra tổng hợp phần việc của TV1 và gọi hàm xuất toàn bộ 8 hình
       khi các thành viên TV2-TV6 đã hoàn thiện code.
"""

import numpy as np
from src.tv1_params import get_scenario_params, ber_multihop


def main():
    print("=================================================================")
    print(" KIỂM TRA HỆ THỐNG MÔ PHỎNG MẠNG VÔ TUYẾN NHẬN THỨC UNDERLAY")
    print("=================================================================")
    prm = get_scenario_params(scenario=1, tau=3.0)
    print("1. Tham số 1/rho_an (Mạng 3 chặng):", np.round(1.0 / prm["rho_an"], 4))

    Be_sample = [0.05, 0.02, 0.03]
    print("2. BER đầu cuối thử nghiệm (6)   :", round(ber_multihop(Be_sample), 6))
    print("\nGợi ý: Khi TV5 và TV6 hoàn thành code, bỏ ghi chú (uncomment) dưới đây")
    print("để tự động xuất toàn bộ 8 đồ thị vào thư mục figures/:")
    print("  # from src.tv5_asym_figs import plot_fig2_fig3_fig4")
    print("  # from src.tv6_mc_figs import plot_fig5_to_fig10")
    print("  # plot_fig2_fig3_fig4()")
    print("  # plot_fig5_to_fig10()")


if __name__ == "__main__":
    main()
