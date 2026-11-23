#!/usr/bin/env python3
"""基座多种子验收（**唯一判定规则**：≥3 个 seed 的**均值**过线）。

为什么单次通过不算（2026-09-18 实证）：
  `models/bc_v5.pt` 单次 0.4515 只比线（0.45）高 **0.0015**；确定性多种子复测
  5 个 seed 只有 **1/5** 过线（acc 0.4153~0.4732，均值 0.4453）。
  ⇒ 任何"某个权重过线了"的说法都必须给出多种子分布。

用法
----
    # 评估已有的一组权重（模板或显式列表）
    python scripts/verify_base_across_seeds.py --template "models/bc_v5v_seed{seed}.pt"
    python scripts/verify_base_across_seeds.py --models models/a.pt models/b.pt models/c.pt

    # 先按 seed 训练再评估（train_bc 已开确定性，可复现）
    python scripts/verify_base_across_seeds.py --train --out-dir models/seedrun \
        --train-npz datasets/p1_v5/train.npz --val-npz datasets/p1_v5/val.npz

判定：均值满足 平衡acc ≥0.45、MAE <0.55、AUC ≥0.70，且**没有任何 seed 塌缩**。
退出码 0 = 就绪，1 = 未就绪（可直接用于 CI / 脚本门禁）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.train_rl import (_probe_base_value_health,  # noqa: E402
                            VALUE_ACCEPT_AUC, VALUE_ACCEPT_BALANCED_ACC,
                            VALUE_ACCEPT_MAE, VALUE_RESIGN_MIN_PRECISION,
                            resign_safety)

DEFAULT_SEEDS = (2026, 2027, 2028, 2029, 2030)


def train_seeds(seeds, out_dir: str, train_npz: str, val_npz: str,
                select_metric: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for s in seeds:
        out = os.path.join(out_dir, f"seed{s}.pt")
        cmd = [sys.executable, "-m", "junqi", "train_bc",
               "--train-npz", train_npz, "--val-npz", val_npz, "--out", out,
               "--seed", str(s), "--select-metric", select_metric]
        print(f"[train] seed={s} → {out}", flush=True)
        subprocess.run(cmd, check=True)
        paths.append(out)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="基座多种子验收（≥3 seed 均值规则）")
    ap.add_argument("--template", default=None, help='如 "models/bc_v5v_seed{seed}.pt"')
    ap.add_argument("--models", nargs="*", default=None, help="显式权重列表")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--min-seeds", type=int, default=3, help="生效所需最少 seed 数")
    ap.add_argument("--train", action="store_true", help="先用 train_bc 按 seed 训练")
    ap.add_argument("--out-dir", default="models/seedrun")
    ap.add_argument("--train-npz", default="datasets/p1_v5/train.npz")
    ap.add_argument("--val-npz", default="datasets/p1_v5/val.npz")
    ap.add_argument("--select-metric", default="value_balacc")
    ap.add_argument("--out", default=None, help="可选：JSON 落盘")
    args = ap.parse_args(argv)

    if args.train:
        paths = train_seeds(args.seeds, args.out_dir, args.train_npz,
                            args.val_npz, args.select_metric)
    elif args.models:
        paths = args.models
    elif args.template:
        paths = [args.template.format(seed=s) for s in args.seeds]
    else:
        ap.error("需要 --template / --models / --train 之一")

    paths = [p for p in paths if os.path.exists(p)]
    print(f"线（均值口径）：平衡acc ≥{VALUE_ACCEPT_BALANCED_ACC} / "
          f"MAE <{VALUE_ACCEPT_MAE} / AUC ≥{VALUE_ACCEPT_AUC}；"
          f"最少 {args.min_seeds} 个 seed；任一 seed 塌缩即否决")
    print(f"{'权重':44s} {'平衡acc':>8s} {'MAE':>7s} {'AUC':>7s} {'塌缩':>5s} "
          f"{'过线':>5s} 认输")
    rows = []
    for p in paths:
        h = _probe_base_value_health(p, "cpu")
        if h is None:
            print(f"{p:44s} 无法加载")
            continue
        ok = (h["balanced_acc"] >= VALUE_ACCEPT_BALANCED_ACC
              and h["mae"] < VALUE_ACCEPT_MAE
              and float(h.get("auc") or 0.0) >= VALUE_ACCEPT_AUC
              and not h["collapse_warning"])
        r_ok, _ = resign_safety(h)
        r = h.get("resign") or {}
        prec = r.get("precision")
        rows.append({"path": p, "balanced_acc": round(h["balanced_acc"], 4),
                     "mae": round(h["mae"], 4), "auc": round(float(h["auc"]), 4),
                     "collapse": bool(h["collapse_warning"]), "accepted": ok,
                     "resign_safe": r_ok, "resign_fired": r.get("fired"),
                     "resign_precision": prec})
        print(f"{p:44s} {h['balanced_acc']:8.4f} {h['mae']:7.4f} "
              f"{float(h['auc']):7.4f} {str(h['collapse_warning']):>5s} "
              f"{'✅' if ok else '❌':>5s} "
              f"{r.get('fired')}局/{'—' if prec is None else f'{prec * 100:.0f}%'}")

    if len(rows) < args.min_seeds:
        print(f"\n❌ 可用样本 {len(rows)} < 最少 {args.min_seeds} ⇒ **不能判定就绪**")
        return 1
    mean = {k: sum(r[k] for r in rows) / len(rows)
            for k in ("balanced_acc", "mae", "auc")}
    any_collapse = any(r["collapse"] for r in rows)
    ready = (mean["balanced_acc"] >= VALUE_ACCEPT_BALANCED_ACC
             and mean["mae"] < VALUE_ACCEPT_MAE
             and mean["auc"] >= VALUE_ACCEPT_AUC
             and not any_collapse)
    print(f"\n均值：平衡acc={mean['balanced_acc']:.4f} / MAE={mean['mae']:.4f} / "
          f"AUC={mean['auc']:.4f}；过线 seed {sum(1 for r in rows if r['accepted'])}"
          f"/{len(rows)}；塌缩 {any_collapse}")
    print(f"认输安全 seed {sum(1 for r in rows if r['resign_safe'])}/{len(rows)}"
          f"（线 精度≥{VALUE_RESIGN_MIN_PRECISION}）")
    print(f"⇒ {'✅ 基座就绪（多种子均值过线）' if ready else '❌ 未就绪'}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "mean": mean, "ready": ready,
                       "min_seeds": args.min_seeds}, f, ensure_ascii=False, indent=1)
        print(f"已写出 {args.out}")
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
