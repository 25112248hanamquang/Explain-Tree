"""Tóm tắt kết quả kiểm thử đột biến theo module từ đầu ra `mutmut results --all true`.

mutmut cần Linux (hoặc WSL), nên việc chạy mutmut tách riêng; lệnh nằm trong
experiments/results/mutation.md. File này chỉ đếm lại từ hai bản ghi đã lưu.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

RESULTS_DIR = Path("experiments/results")


def count_by_module(path: Path) -> Counter[tuple[str, str]]:
    """Đếm (module, trạng thái). Ví dụ dòng: explaintree.tree.node.x...: killed."""
    counts: Counter[tuple[str, str]] = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        name, status = line.rsplit(": ", 1)
        counts[name.split(".")[1], status] += 1
    return counts


def main() -> None:
    before = count_by_module(RESULTS_DIR / "mutation_before.txt")
    after = count_by_module(RESULTS_DIR / "mutation_after.txt")
    rows: list[list[str]] = []
    totals = [0, 0, 0]
    for module in sorted({key[0] for key in after}):
        total = after[module, "killed"] + after[module, "survived"]
        numbers = [total, before[module, "killed"], after[module, "killed"]]
        totals = [old + new for old, new in zip(totals, numbers, strict=True)]
        rows.append(_row(module, numbers))
    rows.append(_row("total", totals))
    with (RESULTS_DIR / "mutation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["module", "mutants", "killed_before", "score_before", "killed_after", "score_after"]
        )
        writer.writerows(rows)


def _row(module: str, numbers: list[int]) -> list[str]:
    total, old, new = numbers
    return [module, str(total), str(old), f"{old / total:.4f}", str(new), f"{new / total:.4f}"]


if __name__ == "__main__":
    main()
