"""Vẽ biểu đồ cho báo cáo từ các file CSV trong results/ (không tính lại số liệu)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).parent / "results"
DATASETS = [("credit_approval", "credit_approval"), ("mushroom", "mushroom"), ("adult", "adult (mẫu)")]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"


def _read_rows(name: str) -> dict[tuple[str, str], dict[str, str]]:
    with (RESULTS_DIR / name).open(encoding="utf-8") as f:
        return {(row["dataset"], row["criterion"]): row for row in csv.DictReader(f)}


def _vn(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _clean_axes(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_cv_accuracy() -> None:
    """Dùng chấm và thanh sai số vì trục không bắt đầu từ 0."""
    rows = _read_rows("summary.csv")
    series = [("ID3", "id3", "ours", BLUE, "o"), ("C4.5", "c45", "ours", ORANGE, "s"),
              ("scikit-learn", "id3", "sklearn", AQUA, "D")]
    fig, ax = plt.subplots(figsize=(6.3, 2.75))
    for j, (label, criterion, source, color, marker) in enumerate(series):
        for i, (key, _) in enumerate(DATASETS):
            row = rows[(key, criterion)]
            mean, std = float(row[f"{source}_cv10_acc"]), float(row[f"{source}_cv10_acc_std"])
            y = i + (j - 1) * 0.26
            ax.errorbar(mean, y, xerr=std, fmt=marker, color=color, markersize=7, linewidth=2,
                        label=label if i == 0 else None)
            ax.text(mean + std + 0.006, y, _vn(mean, 4), va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(DATASETS)), [name for _, name in DATASETS], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0.74, 1.05)
    ax.set_xticks([0.75, 0.8, 0.85, 0.9, 0.95, 1.0], ["0,75", "0,80", "0,85", "0,90", "0,95", "1,00"])
    ax.set_xlabel("Độ chính xác (trung bình ± độ lệch chuẩn, 10 fold)", color=MUTED)
    _clean_axes(ax)
    fig.legend(loc="upper center", ncols=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS_DIR / "cv_accuracy.png", dpi=200)
    plt.close(fig)


def plot_pruning_nodes() -> None:
    rows = _read_rows("pruning.csv")
    labels = []
    fig, ax = plt.subplots(figsize=(6.3, 2.85))
    groups = [(key, name, c) for key, name in DATASETS for c in ("id3", "c45")]
    for i, (key, name, criterion) in enumerate(groups):
        labels.append(f"{name}, {'ID3' if criterion == 'id3' else 'C4.5'}")
        row = rows[(key, criterion)]
        for j, (column, color, label) in enumerate(
            [("nodes_before", BLUE, "Trước cắt tỉa"), ("nodes_after", ORANGE, "Sau cắt tỉa")]
        ):
            value, y = float(row[column]), i + (j - 0.5) * 0.38
            ax.barh(y, value, height=0.34, color=color, label=label if i == 0 else None)
            ax.text(value + 5, y, _vn(value, 1), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(labels)), labels, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 550)
    ax.set_xlabel("Số nút trung bình của cây (10 lần chia)", color=MUTED)
    _clean_axes(ax)
    fig.legend(loc="upper center", ncols=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS_DIR / "pruning_nodes.png", dpi=200)
    plt.close(fig)


def main() -> None:
    plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["font.size"] = 9.5
    plot_cv_accuracy()
    plot_pruning_nodes()
    print(f"Đã vẽ 2 biểu đồ vào {RESULTS_DIR}")


if __name__ == "__main__":
    main()
