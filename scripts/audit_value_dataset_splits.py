#!/usr/bin/env python3
"""Value 数据集切分组成与平凡基线审计（只读）。

用途：在做任何"选型 / 验收 / 标定阈值"之前，先看清**每个划分的组成与可用基线**。
2026-09-18 的教训：`p1_v5/val` 与 `p1_v5/test` 的和棋占比差 10 个百分点
（44.8% vs 54.8%），导致"恒预测 Draw"的 MAE 分别是 **0.5518 / 0.4517** ——
同一组阈值在两个划分上完全不是一回事（用测试集刻度的阈值去筛验证集轮次会必然空转）。

    python scripts/audit_value_dataset_splits.py                     # 默认 datasets/p1_v5
    python scripts/audit_value_dataset_splits.py --p1 datasets/p1_v3  # 对照旧集（标签反向）

输出：每划分的 n / 类别占比 / 恒 Draw 基线 / 纯子力差符号规则的 acc·MAE·AUC。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.train_value_distill import value_health_metrics, win_loss_auc  # noqa: E402


def _load(p1_dir: str, split: str):
    d = np.load(os.path.join(p1_dir, f"{split}.npz"))
    hv = d["has_values"].astype(bool)
    return (d["states"][hv], d["val_classes"][hv].astype(np.int64),
            d["values"][hv], int(len(hv)), int(hv.sum()))


def audit_split(p1_dir: str, split: str) -> dict:
    x, y, v, n_total, n_lab = _load(p1_dir, split)
    n = len(y)
    comp = {c: int((y == c).sum()) for c in range(3)}
    # 基线 1：恒预测 Draw（预测类别 1、value 0）—— 防塌缩的最低参照
    draw = value_health_metrics(np.ones(n, dtype=np.int64), np.zeros(n), y, v)
    # 基线 2：纯子力差（通道 25）符号规则 —— "一行 if"能到哪
    md = x[:, 25, 0, 0]
    mat_pred = np.where(md > 0, 0, np.where(md < 0, 2, 1)).astype(np.int64)
    mat = value_health_metrics(mat_pred, np.sign(md), y, v)
    return {
        "split": split, "rows_total": n_total, "rows_labeled": n_lab,
        "classes": {"Win": comp[0], "Draw": comp[1], "Loss": comp[2]},
        "draw_share": round(comp[1] / n, 4) if n else 0.0,
        "baseline_const_draw": {"balanced_acc": round(draw["balanced_acc"], 4),
                               "mae": round(draw["mae"], 4)},
        "baseline_material_sign": {
            "balanced_acc": round(mat["balanced_acc"], 4),
            "mae": round(mat["mae"], 4),
            "auc": round(win_loss_auc(np.sign(md), y), 4)},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Value 数据集切分组成与平凡基线审计")
    ap.add_argument("--p1", default="datasets/p1_v5", help="数据集目录")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--out", default=None, help="可选：JSON 落盘路径")
    args = ap.parse_args(argv)

    meta_path = os.path.join(args.p1, "metadata.json")
    rows = []
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        print(f"数据集 {args.p1}: version={meta.get('version')} "
              f"label_frame={meta.get('label_frame', '（未标注，≤p1_v4 为 seat_index）')} "
              f"leak_free={meta.get('leak_free')} seed={meta.get('seed')} "
              f"min_plies={meta.get('min_plies')}")
    else:
        print(f"数据集 {args.p1}: 无 metadata.json")

    print()
    hdr = (f"{'划分':6s} {'有标签':>7s} {'Win%':>6s} {'Draw%':>6s} {'Loss%':>6s} "
           f"{'恒Draw acc':>10s} {'恒Draw MAE':>10s} "
           f"{'子力 acc':>9s} {'子力 MAE':>9s} {'子力 AUC':>9s}")
    print(hdr)
    print("-" * len(hdr))
    for sp in args.splits:
        if not os.path.exists(os.path.join(args.p1, f"{sp}.npz")):
            continue
        r = audit_split(args.p1, sp)
        rows.append(r)
        n = r["rows_labeled"] or 1
        c = r["classes"]
        print(f"{sp:6s} {r['rows_labeled']:7d} {c['Win'] / n * 100:6.1f} "
              f"{c['Draw'] / n * 100:6.1f} {c['Loss'] / n * 100:6.1f} "
              f"{r['baseline_const_draw']['balanced_acc']:10.4f} "
              f"{r['baseline_const_draw']['mae']:10.4f} "
              f"{r['baseline_material_sign']['balanced_acc']:9.4f} "
              f"{r['baseline_material_sign']['mae']:9.4f} "
              f"{r['baseline_material_sign']['auc']:9.4f}")

    if len(rows) >= 2:
        shares = {r["split"]: r["draw_share"] for r in rows}
        spread = max(shares.values()) - min(shares.values())
        print()
        print(f"划分间和棋占比极差 = {spread * 100:.1f} 个百分点"
              f"（{ {k: f'{v * 100:.1f}%' for k, v in shares.items()} }）")
        if spread > 0.05:
            print("⚠️ 极差 > 5pp ⇒ **不要把某个划分标定的阈值直接用到另一个划分**"
                  "（例如按 test 的恒 Draw MAE 设的线，在 val 上会必然空转）")
    # 健全性：纯子力差 AUC 必须显著 > 0.5（旧 p1_v3/test = 0.2946 反转）
    bad = [r["split"] for r in rows if r["baseline_material_sign"]["auc"] < 0.6]
    if bad:
        print(f"❌ 纯子力差 AUC < 0.6 的划分：{bad} —— 标签方向可疑，不要用于验收")
    else:
        print("✅ 所有划分的纯子力差 AUC ≥ 0.6（标签方向健全）")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"p1_dir": args.p1, "splits": rows}, f,
                      ensure_ascii=False, indent=1)
        print(f"已写出 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
