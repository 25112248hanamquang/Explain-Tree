# GIAI_THICH — Module `src/explaintree/explain/` (F4, F5, T4)

## (a) Module này làm gì? (kèm ví dụ đời thường)
- **`rules.py` (F4):** Chuyển một quyết định "âm thầm" của cây thành câu giải thích rõ ràng kiểu **NẾU … THÌ …** (ví dụ: *NẾU thu nhập > 10 VÀ nợ ≤ 0 THÌ duyệt vay*), và xuất toàn bộ cây thành danh sách quy tắc.
- **`counterfactual.py` (F5):** Trả lời câu hỏi **"tôi cần thay đổi ít điều nhất là gì để được duyệt?"** bằng cách duyệt qua các lá mang nhãn mục tiêu và chọn đường đi khác ít thuộc tính nhất so với hồ sơ hiện tại.

## (b) Ví dụ số nhỏ chạy tay từng bước
Giả sử cây có 2 nhánh:
- Nếu `tuoi ≤ 30` và `diem > 7` → `Dau`.
- Nếu `tuoi ≤ 30` và `diem ≤ 7` → `Rot`.
- Nếu `tuoi > 30` → `Dau`.
Với hồ sơ `(tuoi = 25, diem = 6)`:
- **`rules.py`:** dự đoán `Rot` theo quy tắc `NẾU tuoi <= 30 VÀ diem <= 7 THÌ lớp = Rot`.
- **`counterfactual.py`:**
  - Lá `(tuoi ≤ 30, diem > 7)` cần đổi **1** thuộc tính (`diem`).
  - Lá `(tuoi > 30)` cần đổi **1** thuộc tính (`tuoi`).
  - Thuật toán trả về nghiệm tối tiểu `num_changes = 1`.


