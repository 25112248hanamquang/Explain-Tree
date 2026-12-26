# experiments

Chứa script thực nghiệm, đối chứng `scikit-learn`, đo hiệu năng (`cProfile`) và kiểm tra công bằng.
- `run_all.py`: chạy toàn bộ thực nghiệm qua lệnh `make experiments`.
- `bench_optimization.py`: đo dựng cây trước/sau tối ưu (R8), bản cũ nằm trong `baseline_before_r8.tar.gz`.
- `prune_and_sklearn.py`: cắt tỉa trước/sau (F3) và tách nguyên nhân khác biệt với `scikit-learn` (N2); `run_all.py` tự gọi.
- `plot_results.py`: vẽ biểu đồ PNG cho báo cáo từ CSV có sẵn, chạy sau `run_all.py` (cần `matplotlib`).
- `summarize_mutation.py`: tóm tắt kết quả `mutmut` theo module (R3).
- `results/`: nơi duy nhất lưu CSV và biểu đồ PNG cho báo cáo.
- Liên quan: N1–N3, R4, R8.
