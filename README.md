# DT098: Tái lập Hệ Logic De Re / De Dicto và Differential Privacy cho Thống kê Log Bảo mật

## 1. Giới thiệu
Dự án này thực hiện đề tài **DT098 — Differential Privacy cho thống kê log bảo mật**, kết hợp:
1. **Tái lập tính toán có chọn lọc bài báo Q1**: Junli Jiang & Pavel Naumov (2025), *"De re/de dicto distinction: a logicians' perspective on data anonymity"*, *Journal of Cybersecurity*, 11(1), tyae025 (`https://doi.org/10.1093/cybsec/tyae025`).
2. **Mở rộng định lượng bằng Differential Privacy (DP)**: Thiết kế và đánh giá nguyên mẫu thêm nhiễu Laplace, Classical Gaussian, Analytic Gaussian (Balle & Wang, 2018) và biến thể đề xuất **Adaptive Clamped DP** vào các truy vấn thống kê cảnh báo bảo mật tổng hợp (*aggregate alerts*), kèm theo kiểm toán ngân sách riêng tư (Basic, Advanced, zCDP) và quy trình đánh giá công bằng khóa ngưỡng vận hành $\tau^*$ trên tập validation.

## 2. Cấu trúc thư mục
```text
dt098_dp_security_logs/
├── config/experiment_config.json      # Toàn bộ tham số thí nghiệm, seed, epsilon-grid
├── data/
│   ├── generate_dataset.py            # Script sinh dữ liệu mô phỏng SOC + khử trùng lặp + SHA-256 manifest
│   ├── seclog_alerts_raw.csv          # Dữ liệu thô (có bản ghi trùng lặp để kiểm chứng tiền xử lý)
│   ├── seclog_alerts_clean.csv        # Dữ liệu sạch đã khử trùng lặp, tách cụm theo host_id
│   └── manifest.json                  # Nguồn, giấy phép CC0-1.0, checksum SHA-256, thống kê split
├── src/
│   ├── logic_de_re_de_dicto.py        # Tái lập đầy đủ ĐN 1-2, Hình 1-6, ĐL 1-4, Tiên đề 1-9, k-anonymity
│   ├── dp_mechanisms.py               # Laplace, Classical Gaussian, Analytic Gaussian, Adaptive Clamped DP
│   ├── privacy_accountant.py          # Basic, Advanced, zCDP composition & kiểm tra cạn ngân sách
│   ├── queries_and_utility.py         # Truy vấn cảnh báo, khóa ngưỡng tau*, MAE/RMSE/FlipRate/AUROC/AUPRC
│   └── run_experiments.py             # Script chạy toàn bộ ma trận thí nghiệm & kiểm định thống kê
├── tests/                             # Unit, Integration và Negative tests (chạy bằng pytest hoặc unittest)
├── results/                           # Raw CSV, bảng tổng hợp, kiểm định Wilcoxon/Bootstrap, ablation, runtime
└── figures/                           # 14 biểu đồ (gồm Sơ đồ kiến trúc, Calibration/DCA, Forest Plot CI, Giải thích lỗi) phân tích độ phân giải 300 DPI
```

## 3. Hướng dẫn cài đặt và chạy tái lập từ đầu
```bash
# 1. Tạo môi trường ảo và cài thư viện
python -m venv .venv
source .venv/bin/activate   # Trên Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Chạy toàn bộ pipeline: sinh dữ liệu -> tái lập logic -> thực nghiệm DP -> xuất kết quả
python src/run_experiments.py
python src/advanced_evaluation.py

# 3. Chạy bộ kiểm thử tự động (Unit / Integration / Negative tests)
python -m unittest discover -s tests -v
# Hoặc bằng pytest:
pytest -v
```

## 4. Ràng buộc an toàn và đạo đức
- Dự án chỉ sử dụng dữ liệu mô phỏng tổng hợp (`SecLogAlert-DP-2026`, giấy phép CC0-1.0), không chứa PII thực và không quét hay tấn công bất kỳ hệ thống thực tế nào.
