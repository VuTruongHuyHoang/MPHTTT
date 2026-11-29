"""
File: src/tv1_params.py
Phụ trách: TV1 - Huy Hoàng (Nhóm trưởng)
Trạng thái: ĐÃ HOÀN THÀNH
Nội dung:
  1. Khai báo bộ tham số chuẩn cho cả 3 kịch bản (Mục 5 bài báo)
  2. Hàm ber_multihop(Be_hops) tính BER đầu cuối mạng DF N chặng - Công thức (6)
  3. Kiểm chứng tham số [1/rho_01, 1/rho_12, 1/rho_23] và công thức (6)
"""

import numpy as np


def calc_distances_and_rho(coords_U, coord_LR, tau):
    """
    Tính khoảng cách d_{an}, d_{aL} và tham số suy hao rho_{an} = d_{an}^tau,
    rho_{aL} = d_{aL}^tau cho mạng N chặng.
    """
    coords_U = np.asarray(coords_U, dtype=float)
    coord_LR = np.asarray(coord_LR, dtype=float)
    N = len(coords_U) - 1

    d_an = np.zeros(N)
    d_aL = np.zeros(N)
    for a in range(N):
        n = a + 1
        d_an[a] = np.linalg.norm(coords_U[a] - coords_U[n])
        d_aL[a] = np.linalg.norm(coords_U[a] - coord_LR)

    rho_an = d_an ** tau
    rho_aL = d_aL ** tau
    return d_an, d_aL, rho_an, rho_aL


def get_scenario_params(scenario=1, tau=3.0, N=3, d_relay=0.5, coord_LR=(0.6, 0.4)):
    """
    Trả về từ điển tham số chuẩn theo 3 kịch bản mô phỏng trong Mục 5 bài báo:
      - scenario = 1: Mạng 3 chặng (Hình 2, 3, 4, 5)
      - scenario = 2: Mạng tuyến tính N chặng đặt relay cách đều (Hình 6, 7)
      - scenario = 3: Mạng 2 chặng tối ưu vị trí relay U_1(d, 0) (Hình 8, 9, 10)
    """
    if scenario == 1:
        coords_U = [(0.0, 0.0), (0.5, 0.3), (0.7, 0.2), (1.0, 0.0)]
        coord_LR = (0.6, 0.4)
    elif scenario == 2:
        coords_U = [(k / N, 0.0) for k in range(N + 1)]
    elif scenario == 3:
        coords_U = [(0.0, 0.0), (float(d_relay), 0.0), (1.0, 0.0)]
    else:
        raise ValueError("scenario chỉ nhận giá trị 1, 2 hoặc 3.")

    d_an, d_aL, rho_an, rho_aL = calc_distances_and_rho(coords_U, coord_LR, tau)
    return {
        "N": len(coords_U) - 1,
        "coords_U": np.array(coords_U),
        "coord_LR": np.array(coord_LR),
        "tau": tau,
        "d_an": d_an,
        "d_aL": d_aL,
        "rho_an": rho_an,
        "rho_aL": rho_aL,
    }


def ber_multihop(Be_hops):
    """
    Công thức (6): Tính BER trung bình đầu cuối B_e của mạng DF N chặng.
    Tham số:
        Be_hops : danh sách hoặc mảng 1D gồm [B_e(1), B_e(2), ..., B_e(N)]
    Trả về:
        B_e (float) : xác suất lỗi bit đầu cuối
    """
    Be_hops = np.asarray(Be_hops, dtype=float)
    N = len(Be_hops)
    Be_total = 0.0
    for n in range(N):
        prod_term = np.prod(1.0 - 2.0 * Be_hops[n + 1:]) if n + 1 < N else 1.0
        Be_total += Be_hops[n] * prod_term
    return float(Be_total)


if __name__ == "__main__":
    # 1. Kiểm chứng tham số Kịch bản 1 (Mạng 3 chặng, tau = 3)
    prm1 = get_scenario_params(scenario=1, tau=3.0)
    print("1/rho_an tính được     :", np.round(1.0 / prm1["rho_an"], 4))
    print("1/rho_an trong bài báo : [ 5.0441 89.4427 21.3346]")

    # 2. Kiểm chứng công thức (6) bằng tay (N = 3) và mô phỏng Monte-Carlo bit-flip
    Be_test = np.array([0.05, 0.02, 0.03])
    Be_eq6 = ber_multihop(Be_test)
    b1, b2, b3 = Be_test
    Be_manual = b1 * (1 - 2 * b2) * (1 - 2 * b3) + b2 * (1 - 2 * b3) + b3

    rng = np.random.default_rng(42)
    N_bits = 2_000_000
    errors_per_hop = rng.random((N_bits, 3)) < Be_test
    Be_mc = np.mean((np.sum(errors_per_hop, axis=1) % 2) == 1)

    print(f"BER từ hàm ber_multihop (6) : {Be_eq6:.8f}")
    print(f"BER từ công thức tính tay   : {Be_manual:.8f}")
    print(f"Sai số tuyệt đối (6) vs tay : {abs(Be_eq6 - Be_manual):.2e}")
    print(f"BER mô phỏng 2 triệu bit    : {Be_mc:.8f}")
