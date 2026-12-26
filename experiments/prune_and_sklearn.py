"""Hai thí nghiệm bổ sung: cắt tỉa trước/sau (F3) và tách nguyên nhân khác biệt với sklearn (N2)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from run_all import (
    DATA_DIR,
    MAX_DEPTH,
    RESULTS_DIR,
    SEED,
    _mean_std,
    _run_paired_10fold_cv,
    _subset_dataset,
)

from explaintree.data import (
    Dataset,
    apply_imputer,
    fit_imputer,
    load_csv,
    train_val_test_split,
)
from explaintree.eval import compute_metrics
from explaintree.prune import reduced_error_prune
from explaintree.tree import Criterion, Node, build_tree, predict

SPECS = [("credit_approval", "A16"), ("mushroom", "class"), ("adult", "income")]
CRITERIA: tuple[Criterion, ...] = ("id3", "c45")
PRUNE_SEEDS = range(SEED, SEED + 10)


def load_specs() -> list[tuple[str, Dataset]]:
    """Đọc 3 bộ dữ liệu; Adult lấy đúng mẫu 2.000 dòng như run_all.py."""
    loaded: list[tuple[str, Dataset]] = []
    for name, target in SPECS:
        dataset = load_csv(Path(DATA_DIR) / f"{name}.csv", target_column=target)
        if name == "adult":
            chosen = random.Random(SEED).sample(range(len(dataset)), 2000)
            dataset = _subset_dataset(dataset, chosen)
        loaded.append((name, dataset))
    return loaded


def one_hot(dataset: Dataset) -> Dataset:
    """Đổi mỗi giá trị rời rạc thành một cột 0/1, giống đầu vào của scikit-learn.

    Giá trị vắng mặt trong fold huấn luyện cho cột toàn 0 nên không bao giờ được chọn để chia.
    """
    values = {
        feat: sorted({str(row[feat]) for row in dataset.rows})
        for feat in dataset.features
        if dataset.feature_types[feat] == "categorical"
    }
    features: list[str] = []
    for feat in dataset.features:
        features += [f"{feat}={val}" for val in values[feat]] if feat in values else [feat]
    rows = []
    for row in dataset.rows:
        new_row = {feat: row[feat] for feat in dataset.features if feat not in values}
        for feat, vals in values.items():
            for val in vals:
                new_row[f"{feat}={val}"] = 1.0 if str(row[feat]) == val else 0.0
        rows.append(new_row)
    return Dataset(
        features=features,
        target=dataset.target,
        feature_types={feat: "numeric" for feat in features},
        rows=rows,
        labels=list(dataset.labels),
    )


def _score(tree: Node, dataset: Dataset) -> tuple[float, float]:
    metrics = compute_metrics(dataset.labels, predict(tree, dataset.rows))
    return metrics.accuracy, metrics.f1_macro


def prune_once(dataset: Dataset, criterion: Criterion, seed: int) -> list[float]:
    """Chia 60/20/20, dựng cây không giới hạn độ sâu, cắt tỉa, đo trên tập kiểm tra."""
    train_raw, val_raw, test_raw = train_val_test_split(dataset, seed=seed)
    plan = fit_imputer(train_raw)
    train, val, test = (apply_imputer(part, plan) for part in (train_raw, val_raw, test_raw))
    tree = build_tree(train, criterion=criterion)
    result = reduced_error_prune(tree, val)
    acc_before, f1_before = _score(tree, test)
    acc_after, f1_after = _score(result.tree, test)
    return [
        float(result.nodes_before), float(result.nodes_after),
        result.val_acc_before, result.val_acc_after,
        acc_before, acc_after, f1_before, f1_after,
    ]


def run_pruning(datasets: list[tuple[str, Dataset]]) -> None:
    """Lặp 10 cách chia (seed 42 đến 51), ghi từng lần chạy và bản tóm tắt."""
    columns = [
        "nodes_before", "nodes_after", "val_acc_before", "val_acc_after",
        "test_acc_before", "test_acc_after", "test_f1_before", "test_f1_after",
    ]
    runs: list[list[str]] = []
    summary: list[list[str]] = []
    for name, dataset in datasets:
        for criterion in CRITERIA:
            table = [prune_once(dataset, criterion, seed) for seed in PRUNE_SEEDS]
            for seed, values in zip(PRUNE_SEEDS, table, strict=True):
                runs.append([name, criterion, str(seed)] + [f"{val:.4f}" for val in values])
            row = [name, str(len(dataset)), criterion]
            for col in range(len(columns)):
                mean, std = _mean_std([values[col] for values in table])
                row += [f"{mean:.4f}", f"{std:.4f}"]
            diffs = [values[5] - values[4] for values in table]
            row += [str(sum(d > 0 for d in diffs)), str(sum(d == 0 for d in diffs)),
                    str(sum(d < 0 for d in diffs))]
            summary.append(row)
    header = ["dataset", "n_rows", "criterion"]
    for col_name in columns:
        header += [col_name, f"{col_name}_std"]
    header += ["test_acc_up", "test_acc_same", "test_acc_down"]
    _write("pruning_runs.csv", ["dataset", "criterion", "seed", *columns], runs)
    _write("pruning.csv", header, summary)


def run_sklearn_ablation(datasets: list[tuple[str, Dataset]]) -> None:
    """Chỉ đổi cách mã hóa cột rời rạc (chia nhiều nhánh hoặc one-hot), giữ nguyên phần còn lại."""
    rows: list[list[str]] = []
    for name, dataset in datasets:
        plain = {crit: _run_paired_10fold_cv(dataset, criterion=crit) for crit in CRITERIA}
        # Điền ô trống theo từng fold phải xảy ra TRƯỚC one-hot, nên tự chạy vòng lặp riêng.
        encoded = _one_hot_cv(dataset)
        for variant, acc, acc_std, f1, f1_std in (
            *((f"ours_{crit}_multiway", res["ours_cv10_acc"], res["ours_cv10_acc_std"],
               res["ours_cv10_f1"], res["ours_cv10_f1_std"]) for crit, res in plain.items()),
            ("ours_id3_onehot", *encoded),
            ("sklearn_onehot", plain["id3"]["sklearn_cv10_acc"], plain["id3"]["sklearn_cv10_acc_std"],
             plain["id3"]["sklearn_cv10_f1"], plain["id3"]["sklearn_cv10_f1_std"]),
        ):
            rows.append([name, variant] + [f"{val:.4f}" for val in (acc, acc_std, f1, f1_std)])
    _write("sklearn_ablation.csv", ["dataset", "variant", "acc", "acc_std", "f1", "f1_std"], rows)


def _one_hot_cv(dataset: Dataset, k: int = 10) -> tuple[float, float, float, float]:
    """ID3 của nhóm trên dữ liệu one-hot, dùng đúng 10 fold của run_all.py."""
    indices = list(range(len(dataset)))
    random.Random(SEED).shuffle(indices)
    folds = [indices[i::k] for i in range(k)]
    accs: list[float] = []
    f1s: list[float] = []
    for fold in folds:
        held_out = set(fold)
        train_idx = [idx for idx in indices if idx not in held_out]
        plan = fit_imputer(_subset_dataset(dataset, train_idx))
        encoded = one_hot(apply_imputer(dataset, plan))
        tree = build_tree(_subset_dataset(encoded, train_idx), criterion="id3", max_depth=MAX_DEPTH)
        acc, f1 = _score(tree, _subset_dataset(encoded, fold))
        accs.append(acc)
        f1s.append(f1)
    return (*_mean_std(accs), *_mean_std(f1s))


def _write(file_name: str, header: list[str], rows: list[list[str]]) -> None:
    with (RESULTS_DIR / file_name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Đã ghi {RESULTS_DIR / file_name}")


def run_extra_experiments() -> None:
    """Chạy cả hai thí nghiệm bổ sung."""
    datasets = load_specs()
    run_pruning(datasets)
    run_sklearn_ablation(datasets)


if __name__ == "__main__":
    run_extra_experiments()
