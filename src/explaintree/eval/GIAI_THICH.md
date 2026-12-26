# GIAI_THICH — Module `src/explaintree/eval/` (N1, MR)

## (a) Module này làm gì? (kèm ví dụ đời thường)
- **`metrics.py`:** Chấm điểm mô hình bằng **kiểm chứng chéo `k` lần** (ví dụ `k = 10`: chia dữ liệu thành 10 phần, lần lượt lấy 1 phần làm đề thi và 9 phần còn lại học, rồi lấy trung bình). Đo `accuracy`, `F1-macro` và `F1-weighted`.
- **`fairness.py` (hướng mở rộng):** Kiểm tra xem tỷ lệ dự đoán dương tính (ví dụ dự đoán `>50K`) có bị chênh lệch quá lớn giữa các nhóm nhạy cảm (`sex`, `race`) hay không.

## (b) Ví dụ số nhỏ chạy tay từng bước
Giả sử dự đoán thu nhập `>50K` cho 4 người:
- Nhóm `Female`: 2 người, 0 người được dự đoán `>50K` → tỷ lệ `0.0`.
- Nhóm `Male`: 2 người, 1 người được dự đoán `>50K` → tỷ lệ `0.5`.
- Chênh lệch công bằng nhân khẩu học (`demographic_parity_diff`) = `|0.5 - 0.0| = 0.5`.


