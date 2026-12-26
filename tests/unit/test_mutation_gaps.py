"""Kiểm thử bổ sung cho các chỗ mà kiểm thử đột biến (mutmut) cho thấy còn hở.

Mọi giá trị kỳ vọng được tính tay từ định nghĩa, không chép từ kết quả chạy.
"""

from __future__ import annotations

import pytest

from explaintree.data import (
    DataFormatError,
    Dataset,
    apply_imputer,
    best_numeric_threshold,
    complete_row,
    drop_features,
    fit_imputer,
    load_csv,
    train_test_split,
    train_val_test_split,
)
from explaintree.data.loader import ValueType
from explaintree.eval import compute_metrics, group_fairness_audit, k_fold_cross_validate
from explaintree.eval.fairness import _wilson_interval
from explaintree.explain import explain_prediction, extract_rules, find_counterfactual
from explaintree.explain.counterfactual import FeatureChange
from explaintree.prune import reduced_error_prune
from explaintree.tree import Node, build_tree, gain_ratio


def _csv(header: str, *lines: str) -> Dataset:
    text = "\n".join([header, *lines])
    return load_csv(text, target_column=header.split(",")[-1], from_text=True)


def _leaf(label: str) -> Node:
    return Node(class_counts={label: 1}, label=label)


def _numeric(threshold: float, low: Node, high: Node, majority: str = "A") -> Node:
    return Node(
        class_counts={"A": 1, "B": 1},
        feature="x",
        kind="numeric",
        threshold=threshold,
        children={"<=": low, ">": high},
        majority_label=majority,
    )


def _band_tree() -> Node:
    """Nhãn B chỉ khi 5 < x <= 7, còn lại là A."""
    return _numeric(5.0, _leaf("A"), _numeric(7.0, _leaf("B"), _leaf("A")))


def test_gain_ratio_matches_hand_value() -> None:
    # IG = 1 - 3/4 * H(1/3) = 0,311278; SplitInfo = H(1/4) = 0,811278.
    ratio = gain_ratio(["a", "a", "a", "b"], ["y", "y", "n", "n"])
    assert ratio == pytest.approx(0.311278 / 0.811278, abs=1e-5)


def test_id3_and_c45_choose_different_categorical_root() -> None:
    # "ma" có 8 giá trị: IG = 1 nhưng GR = 1/3. "nhom": IG = 0,549 nhưng GR = 0,575.
    lines = [f"m{i},{grp},{lbl}" for i, (grp, lbl) in enumerate(zip("aaabbbbb", "yyyynnnn"))]
    dataset = _csv("ma,nhom,nhan", *lines)
    assert build_tree(dataset, criterion="id3").feature == "ma"
    assert build_tree(dataset).feature == "ma"
    assert build_tree(dataset, criterion="c45").feature == "nhom"


def test_id3_and_c45_score_numeric_column_differently() -> None:
    # x: IG = 0,199 và GR = 0,366. c: IG = 0,348 và GR = 0,364.
    dataset = _csv(
        "x,c,nhan", "1,a,y", "8,a,y", "8,a,y", "8,a,n", "8,a,n", "8,b,n", "8,b,n", "8,b,n"
    )
    assert build_tree(dataset, criterion="id3").feature == "c"
    assert build_tree(dataset, criterion="c45").feature == "x"


def test_min_samples_leaf_and_max_depth_are_respected() -> None:
    numeric = _csv("x,nhan", "1,y", "2,n", "3,n", "4,n")
    assert build_tree(numeric).threshold == 1.5
    assert build_tree(numeric, min_samples_leaf=2).threshold == 2.5
    assert build_tree(_csv("c,nhan", "a,y", "a,y", "a,y", "b,n"), min_samples_leaf=2).is_leaf()

    nested = _csv("x,nhan", "1,n", "2,y", "3,n")
    assert build_tree(nested, max_depth=2).depth() == 2
    assert build_tree(nested, max_depth=1).depth() == 1


def test_threshold_uses_gain_ratio_score_for_c45() -> None:
    result = best_numeric_threshold([1, 2, 3, 4], ["y", "n", "n", "n"], criterion="c45")
    assert result is not None
    assert (result.threshold, result.criterion) == (1.5, "c45")
    assert result.score == pytest.approx(1.0)


def test_to_dict_has_exact_keys_used_by_the_web() -> None:
    tree = _numeric(5.0, _leaf("A"), _leaf("B"))
    assert tree.to_dict() == {
        "is_leaf": False,
        "feature": "x",
        "kind": "numeric",
        "threshold": 5.0,
        "majority_label": "A",
        "class_counts": {"A": 1, "B": 1},
        "children": {
            "<=": {"is_leaf": True, "label": "A", "class_counts": {"A": 1}},
            ">": {"is_leaf": True, "label": "B", "class_counts": {"B": 1}},
        },
    }


def test_prune_reports_exact_accuracy_and_count() -> None:
    val = _csv("x,nhan", "1,A", "2,B", "3,A", "9,B")
    kept = reduced_error_prune(_numeric(5.0, _leaf("A"), _leaf("B")), val)
    assert (kept.val_acc_before, kept.val_acc_after, kept.pruned_count) == (0.75, 0.75, 0)

    # Cả hai nút trong đều thừa vì mọi mẫu kiểm định mang nhãn A.
    all_a = _csv("x,nhan", "1,A", "6,A", "6.5,A", "9,A")
    collapsed = reduced_error_prune(_band_tree(), all_a)
    assert (collapsed.val_acc_before, collapsed.val_acc_after) == (0.5, 1.0)
    assert (collapsed.nodes_after, collapsed.pruned_count) == (1, 2)


def test_rule_text_and_fallback() -> None:
    colors = Node(
        class_counts={"A": 2, "B": 1},
        feature="mau",
        kind="categorical",
        children={"do": _leaf("A"), "xanh": _leaf("B")},
        majority_label="A",
    )
    rules = extract_rules(colors)
    assert [rule.to_vietnamese() for rule in rules] == [
        "NẾU mau = do THÌ lớp = A",
        "NẾU mau = xanh THÌ lớp = B",
        "NẾU mau không thuộc {do, xanh} THÌ lớp = A",
    ]
    assert rules[0].class_counts == {"A": 1} and rules[2].class_counts == {"A": 2, "B": 1}
    assert extract_rules(_leaf("A"))[0].to_vietnamese() == "MẶC ĐỊNH THÌ lớp = A"

    unseen = explain_prediction(colors, {"mau": "tim"})
    assert unseen.fallback_used and unseen.label == "A"
    missing = explain_prediction(_band_tree(), {"x": None})
    assert missing.fallback_used and missing.label == "A"
    assert not extract_rules(_band_tree())[0].matches({"x": None})


def test_counterfactual_describes_numeric_interval() -> None:
    result = find_counterfactual(_band_tree(), {"x": 2.0})
    assert result is not None
    assert result.changes == [FeatureChange("x", 2.0, "(5.0, 7.0]", "in", 5.0, 7.0)]
    assert result.to_vietnamese() == (
        "Để đổi dự đoán từ 'A' sang 'B', chỉ cần thay đổi 1 thuộc tính: x (2.0 → 5.0 < x <= 7.0)."
    )
    same = find_counterfactual(_band_tree(), {"x": 7.0}, target_label="B")
    assert same is not None
    assert (same.original_label, same.target_label, same.changes) == ("B", "B", [])


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2.0, FeatureChange("x", 2.0, "5.0", ">", 5.0, None)),
        (9.0, FeatureChange("x", 9.0, "5.0", "<=", None, 5.0)),
    ],
)
def test_counterfactual_one_sided_change(value: float, expected: FeatureChange) -> None:
    result = find_counterfactual(_numeric(5.0, _leaf("A"), _leaf("B")), {"x": value})
    assert result is not None
    assert result.changes == [expected]


def test_counterfactual_keeps_tightest_bounds() -> None:
    # Đường tới B là x <= 10, x <= 7, x > 1, x > 5; cận chặt nhất là (5, 7].
    inner = _numeric(1.0, _leaf("A"), _numeric(5.0, _leaf("A"), _leaf("B")))
    tree = _numeric(10.0, _numeric(7.0, inner, _leaf("A")), _leaf("A"))
    result = find_counterfactual(tree, {"x": 20.0})
    assert result is not None
    assert (result.changes[0].lower_bound, result.changes[0].upper_bound) == (5.0, 7.0)


def test_metrics_match_hand_values() -> None:
    # F1: a = 0,8; b = 0,5; c = 2/3; số mẫu thật 3, 2, 1.
    result = compute_metrics(list("aaabbc"), list("aabbcc"))
    assert result.accuracy == pytest.approx(4 / 6)
    assert result.f1_macro == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert result.f1_weighted == pytest.approx((3 * 0.8 + 2 * 0.5 + 2 / 3) / 6)
    empty = compute_metrics([], [])
    assert (empty.accuracy, empty.f1_macro, empty.f1_weighted) == (0.0, 0.0, 0.0)


def test_k_fold_edges_and_means() -> None:
    lines = [f"{i},{'y' if i < 10 else 'n'}" for i in range(20)]
    dataset = _csv("x,nhan", *lines)
    result = k_fold_cross_validate(dataset, criterion="c45")
    assert (result.k, result.criterion, len(result.accuracies)) == (10, "c45", 10)
    assert result.mean_f1_weighted == pytest.approx(sum(result.f1_weighteds) / 10)
    assert result.mean_accuracy >= 0.9
    assert k_fold_cross_validate(dataset, seed=42) == k_fold_cross_validate(dataset)
    assert len(k_fold_cross_validate(dataset, k=2).accuracies) == 2
    assert len(k_fold_cross_validate(dataset, k=20).accuracies) == 20


@pytest.mark.parametrize(
    ("successes", "total", "low", "high"),
    [(5, 10, 0.2366, 0.7634), (3, 10, 0.1078, 0.6032), (10, 10, 0.7225, 1.0), (1, 1, 0.2065, 1.0)],
)
def test_wilson_interval_known_values(successes: int, total: int, low: float, high: float) -> None:
    assert _wilson_interval(successes, total) == pytest.approx((low, high), abs=1e-4)
    assert _wilson_interval(0, 0) == (0.0, 0.0)


def test_fairness_report_fields() -> None:
    report = group_fairness_audit(
        ["+"] * 30 + ["-"] * 5, ["g1"] * 30 + ["g2"] * 5,
        sensitive_feature="nhom", positive_label="+",
    )
    assert (report.sensitive_feature, report.positive_label) == ("nhom", "+")
    assert report.positive_rates == {"g1": 1.0, "g2": 0.0}
    assert report.sufficient_sample == {"g1": True, "g2": False}
    # Chỉ một nhóm đủ mẫu nên không có gì để so sánh.
    assert (report.demographic_parity_diff, report.min_group_size) == (0.0, 30)


@pytest.mark.parametrize(
    ("rows", "ratio", "sizes"),
    [(3, 0.2, (1, 1, 1)), (10, 0.2, (6, 2, 2)), (10, 0.48, (1, 5, 4))],
)
def test_three_way_split_sizes(rows: int, ratio: float, sizes: tuple[int, int, int]) -> None:
    dataset = _csv("x,nhan", *[f"{i},{'yn'[i % 2]}" for i in range(rows)])
    parts = train_val_test_split(dataset, val_ratio=ratio, test_ratio=ratio)
    assert tuple(len(part) for part in parts) == sizes
    assert sorted(str(row["x"]) for part in parts for row in part.rows) == sorted(
        str(row["x"]) for row in dataset.rows
    )


def test_split_defaults_and_invalid_ratios() -> None:
    dataset = _csv("x,nhan", *[f"{i},{'yn'[i % 2]}" for i in range(10)])
    assert [len(part) for part in train_val_test_split(dataset)] == [6, 2, 2]
    assert [len(part) for part in train_test_split(dataset)] == [8, 2]
    assert train_test_split(dataset) == train_test_split(dataset, 0.2, 42)
    two = _csv("x,nhan", "1,y", "2,n")
    assert [len(part) for part in train_test_split(two, test_ratio=0.9)] == [1, 1]
    for val_ratio, test_ratio in ((0.0, 0.2), (0.2, 0.0)):
        with pytest.raises(DataFormatError):
            train_val_test_split(dataset, val_ratio=val_ratio, test_ratio=test_ratio)
    for ratio in (0.0, 1.0):
        with pytest.raises(DataFormatError):
            train_test_split(dataset, test_ratio=ratio)


def test_imputer_keeps_counts_and_fills_blank_strings() -> None:
    dataset = _csv("x,c,nhan", "1,a,y", "?,a,n", "?,?,y", "3,b,n")
    plan = fit_imputer(dataset)
    clean = apply_imputer(dataset, plan)
    assert (clean.target, clean.missing_counts) == ("nhan", {"x": 2, "c": 1})
    assert clean.imputation_info["x"].endswith("đã điền 2 ô")
    blank: dict[str, ValueType] = {"x": " ", "c": "b"}
    assert complete_row(blank, plan, dataset.feature_types) == ({"x": 2.0, "c": "b"}, {"x": 2.0})

    kept = drop_features(dataset, ["c"])
    assert (kept.features, kept.missing_counts) == (["x"], {"x": 2})
    assert kept.feature_types == {"x": "numeric"} and set(kept.rows[0]) == {"x"}
