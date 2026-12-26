# GIAI_THICH — Module `src/explaintree/tree/` (F2, T1)

## (a) Module này làm gì? (kèm ví dụ đời thường)

Module `tree/` giống như **"chơi trò 20 câu hỏi thông minh nhất"**:
Mỗi bước, cây chọn một câu hỏi (thuộc tính) giúp phân loại dữ liệu rõ ràng nhất (giảm độ hỗn loạn nhiều nhất):
1. **`node.py`:** Khuôn mẫu chung của mọi nút trên cây (lá thì ghi nhãn dự đoán, nút trong thì ghi câu hỏi và các nhánh con). Toàn bộ phần cắt tỉa, quy tắc, phản thực tế và API đều dùng đúng khuôn này.
2. **`metrics.py`:** Tính độ hỗn loạn (`entropy`), mức giảm hỗn loạn (`information_gain` cho ID3) và tỷ số độ lợi (`gain_ratio` cho C4.5).
3. **`builder.py`:** Dựng cây đệ quy từ gốc đến lá, dừng lại khi tất cả mẫu cùng nhãn, đạt `max_depth`, hoặc không đủ `min_samples_leaf`. Bảng được đọc theo cột đúng một lần; mỗi nút chỉ giữ **chỉ số** các dòng đi tới nó (ví dụ `[0, 2, 5]`), nên không phải chép lại dữ liệu ở từng nút.

---

## (b) Ví dụ số nhỏ chạy tay từng bước

Xét 4 mẫu về việc đi chơi (`play`: `yes` / `no`):

| Mẫu | `weather` | `temp` | `play` |
|---|---|---|---|
| 1 | `sunny` | `30` | `no` |
| 2 | `sunny` | `28` | `no` |
| 3 | `rain` | `18` | `yes` |
| 4 | `rain` | `20` | `yes` |

1. **Entropy gốc:** 2 `yes`, 2 `no` → `H(D) = -(2/4)log2(2/4) - (2/4)log2(2/4) = 1.0`.
2. **Xét cột rời rạc `weather`:**
   - Nhánh `sunny`: `{no, no}` → `H = 0`.
   - Nhánh `rain`: `{yes, yes}` → `H = 0`.
   - `IG(D, weather) = 1.0 - (0.5 · 0 + 0.5 · 0) = 1.0`.
3. **Xét cột liên tục `temp`:**
   - Điểm biên đổi nhãn: `t = (20 + 28) / 2 = 24.0`.
   - Nhánh `<= 24`: `{yes, yes}` (`H = 0`); nhánh `> 24`: `{no, no}` (`H = 0`).
   - `IG(D, temp; 24.0) = 1.0`.
4. **Dựng cây:** Chọn `weather` (cột đầu tiên đạt `IG = 1.0`) làm nút gốc, sinh 2 lá thuần: `sunny → no` và `rain → yes`.

---


