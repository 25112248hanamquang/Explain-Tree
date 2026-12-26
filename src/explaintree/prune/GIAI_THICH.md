# GIAI_THICH — Module `src/explaintree/prune/` (F3)

## (a) Module này làm gì? (kèm ví dụ đời thường)
`prune/` giống như **cắt tỉa cành thừa của cây**: nếu một cây quyết định mọc quá sâu, nó dễ học thuộc cả dữ liệu nhiễu. Cắt tỉa giảm lỗi (REP) duyệt từ dưới lên trên; tại mỗi nút trong, nó thử thay cả cây con bằng **một lá mang nhãn đa số**, rồi so độ chính xác trên các mẫu của **tập kiểm định riêng** đi tới nút đó. Nếu độ chính xác **không giảm** (`≥`), ta giữ lá đó và bỏ cây con.

## (b) Ví dụ số nhỏ chạy tay từng bước
Giả sử nút con `N` có `class_counts = {yes: 3, no: 1}` (`majority_label = yes`).
- Trên tập kiểm định (4 mẫu rơi vào `N`):
  - Trước khi cắt tỉa, cây con dưới `N` đoán đúng 2/4 mẫu (`acc = 0.50`).
  - Thử thay `N` bằng lá `yes`: đoán đúng 3/4 mẫu (`acc = 0.75`).
- Vì `0.75 ≥ 0.50`, ta thay `N` bằng lá `yes`. Số nút giảm đi, độ chính xác trên tập kiểm định tăng.


