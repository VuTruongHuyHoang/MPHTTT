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

## 2. Hướng dẫn cài đặt và chạy code

### Cách 1: Chạy trên máy tính cá nhân (VS Code / Terminal)
```bash
# 1. Tải repository về máy
git clone <link-github-cua-nhom>
cd <ten-thu-muc-repo>

# 2. Cài đặt thư viện cần thiết
pip install -r requirements.txt

# 3. Chạy kiểm tra phần của TV1
python src/tv1_params.py

# 4. Chạy tổng hợp toàn bộ dự án (sau khi các thành viên hoàn thiện)
python main_run_all.py
```

### Cách 2: Chạy trực tiếp trên Google Colab (Không cần cài Python trên máy)
1. Truy cập [colab.research.google.com](https://colab.research.google.com/) $\rightarrow$ chọn tab **GitHub**.
2. Dán đường link repository GitHub của nhóm vào ô tìm kiếm.
3. Hoặc chạy lệnh sau ở ô đầu tiên của Google Colab để kéo toàn bộ code về chạy:
```python
!git clone <link-github-cua-nhom> repo_cr
%cd repo_cr
!python src/tv1_params.py
```
