# Mô phỏng Hiệu năng Mạng Vô tuyến Nhận thức Chuyển tiếp Chế độ Underlay

Mã nguồn Python tái hiện các kết quả lý thuyết và mô phỏng Monte-Carlo của bài báo:
> **On The Performance of Underlay Relay Cognitive Networks** — *Khuong Ho-Van & Vo Nguyen Quoc Bao (REV Journal on Electronics and Communications, Vol. 3, No. 1-2, pp. 12–20, 2013).*

---

## 1. Cấu trúc thư mục & Phân công file (Tránh xung đột code)

Mỗi thành viên chỉ chỉnh sửa đúng tệp được phân công trong thư mục `src/`:

| Thành viên | Tệp phụ trách | Nhiệm vụ chính |
| :--- | :--- | :--- |
| **TV1 – Huy Hoàng (Nhóm trưởng)** | `src/tv1_params.py` | **(Đã hoàn thành)** Bộ tham số 3 kịch bản (Mục 5) & hàm `ber_multihop` tính công thức (6). |
| **TV2 – Yến Nhi** | `src/tv2_snr.py` | Hàm `cdf_snr` (4), `pdf_snr` (5) và kiểm chứng phân phối $10^6$ mẫu SNR. |
| **TV3 – Nguyễn Tâm** | `src/tv3_numint.py` | Hàm `zeta_numint` tính trực tiếp tích phân (17) bằng `scipy.integrate.quad`. |
| **TV4 – Đặng Tấn Khoa** | `src/tv4_exact.py` | Hàm `zeta_exact` tính biểu thức dạng đóng (22) dùng `scipy.special.erfcx`. |
| **TV5 – Huỳnh Hoàng Giang** | `src/tv5_asym_figs.py` | Hàm tiệm cận `ber_asym_Pm` (23), `ber_asym_Im` (24) & xuất `figures/fig2.png`–`fig4.png`. |
| **TV6 – Nguyễn Thanh Tuấn** | `src/tv6_mc_figs.py` | Hàm `ber_montecarlo`, tìm $d_{\text{opt}}$ & xuất `figures/fig5.png`, `fig7.png`–`fig10.png`. |

---
