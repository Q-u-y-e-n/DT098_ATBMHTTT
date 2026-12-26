# Đề tài DT098: Differential Privacy cho thống kê log bảo mật

* **Môn học:** An toàn và Bảo mật Hệ thống Thông tin
* **Sinh viên thực hiện:** Châu Thị Ngọc Quyên (MSSV: 1150080113, Lớp: 11_ĐH_CNPM2)
* **Giảng viên hướng dẫn:** ThS. Phạm Trọng Huynh
* **Khóa học:** 2022 - 2026

## Nội dung chính

Kho lưu trữ này chứa mã nguồn tái lập có chọn lọc hệ logic De Re / De Dicto của Jiang & Naumov (*Journal of Cybersecurity*, 11(1), tyae025, 2025, [DOI](https://doi.org/10.1093/cybsec/tyae025)) và phần mở rộng định lượng bằng Differential Privacy (Laplace, Classical Gaussian, Analytic Gaussian, biến thể đề xuất Adaptive Clamped DP) cho thống kê cảnh báo bảo mật. Kèm theo là kế toán ngân sách riêng tư (Basic, Advanced, zCDP), dữ liệu SOC mô phỏng, kiểm thử tự động, kết quả thực nghiệm và 14 hình minh họa.

## Cấu trúc thư mục

```
DT098_ATBMHTTT/
|-- config/experiment_config.json   # Tham số thí nghiệm, seed, lưới epsilon
|-- data/                           # generate_dataset.py, dữ liệu thô/sạch, manifest SHA-256
|-- src/
|   |-- logic_de_re_de_dicto.py     # Tái lập logic De Re / De Dicto
|   |-- dp_mechanisms.py            # 4 cơ chế nhiễu DP
|   |-- privacy_accountant.py       # Basic, Advanced, zCDP composition
|   |-- queries_and_utility.py      # Truy vấn, ngưỡng tau*, chỉ số đánh giá
|   |-- run_experiments.py          # Chạy ma trận thí nghiệm
|   |-- advanced_evaluation.py      # Hiệu chuẩn, McNemar, phân tích lỗi
|-- tests/                          # 13 ca kiểm thử
|-- results/                        # Kết quả CSV, JSON, XLSX
|-- figures/                        # 14 biểu đồ
|-- demo.py                         # Chương trình demo
|-- DT098_Slide_ThuyetTrinh_ChauThiNgocQuyen.pptx
|-- requirements.txt
|-- README.md
```

**Ghi chú:** Dữ liệu `SecLogAlert-DP-2026` là dữ liệu mô phỏng tổng hợp (CC0-1.0), gồm 7.200 bản ghi sạch, 120 máy, 60 ngày; chia train/val/test theo máy, không trùng máy giữa các tập. Dự án không chứa thông tin cá nhân thật và không quét hay tấn công hệ thống nào.

## Cài đặt và chạy thử

**Yêu cầu:** Python 3.10 hoặc 3.11 (kết quả lưu trong `results/` được chạy trên Python 3.10.16).

```bash
# 1. Tạo môi trường ảo và cài thư viện
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Chạy 13 ca kiểm thử
python -m pytest -v

# 3. Chạy thực nghiệm và đánh giá nâng cao
python src/run_experiments.py
python src/advanced_evaluation.py

# 4. Chạy demo
python demo.py
```

## Tóm tắt kết quả chính (ε = 1, trung bình trên 5 seed)

| Cơ chế | MAE | F1@τ* | AUROC |
|---|---|---|---|
| Không DP (baseline) | 0,000 | 0,881 | 0,983 |
| Laplace | 1,002 | 0,731 | 0,950 |
| Adaptive Clamped DP | 2,101 | 0,517 | 0,815 |
| Analytic Gaussian | 2,980 | 0,517 | 0,818 |
| Classical Gaussian | 3,870 | 0,474 | 0,768 |

* Adaptive Clamped DP giảm MAE so với Analytic Gaussian, giữ nguyên F1, AUROC thấp hơn nhẹ.
* **Laplace cho kết quả tốt nhất** trong bốn cơ chế tại ε = 1.
* Với 20 truy vấn (ε₀ = 0,5), zCDP (Analytic Gaussian) cho tổng ε ≈ 3,25, so với 10,0 của Basic Composition.