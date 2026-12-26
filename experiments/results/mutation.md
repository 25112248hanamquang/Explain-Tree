# Kiểm thử đột biến (R3)

- Công cụ: `mutmut` 3.10.0, Python 3.14.4, Linux (WSL), toàn bộ `src/explaintree/`, chạy với mọi test trong `tests/`.
- Kết quả: `mutation.csv` (tóm tắt), `mutation_before.txt` (76 test) và `mutation_after.txt` (100 test).
- 76 test bắt được 1679/2108 đột biến (79,65%). Sau khi thêm `tests/unit/test_mutation_gaps.py`: 1867/2108 (88,57%).
- 241 đột biến còn sót: 86 chỉ đổi chữ trong thông báo lỗi; phần còn lại gồm đột biến tương đương và chỗ chưa có test.
- Số bắt được có thể lệch một vài đơn vị giữa các lần chạy, vì có đột biến bỏ seed cố định.

## Chạy lại (Linux hoặc WSL, làm trên một bản sao của kho)

`setup.cfg` của bản sao:

```
[mutmut]
source_paths=src
paths_to_mutate=src/explaintree
tests_dir=tests
also_copy=
    api
    tests
    data
    pyproject.toml
```

```
CI=1 python -m mutmut run
python -m mutmut results --all true
```

`CI=1` để Hypothesis sinh dữ liệu cố định. Chép đầu ra vào hai file `.txt` rồi chạy `python experiments/summarize_mutation.py`.
