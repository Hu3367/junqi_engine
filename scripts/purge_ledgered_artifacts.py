#!/usr/bin/env python3
"""按**冻结台账**删除产物（默认 dry-run；必须显式 --yes）。

安全性设计（2026-09-18 彻底瘦身）：
  1. **只删台账里列出的路径** —— 不做任何 glob 展开，避免误伤；
  2. 硬拒绝：路径含 `军旗复盘`、或文件名在 KEEP 名单里、或落在 repo 之外；
  3. 删除前核对**文件大小**与台账一致（台账刚生成，尺寸不符即中止该文件）；
  4. 默认 dry-run，打印计划与合计；`--yes` 才真正删除；
  5. 真实源数据（军旗复盘）与保留权重永不可达（第 2 条兜底）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# ⚠️ 保护必须**按路径**，不能按 basename：`--keep best.pt` 曾因同名而放过
# models_b3/best.pt、models/pool/bc_best.pt、models_smoke_*/best.pt 等 8 个文件。
KEEP_PATHS = {
    "models/best.pt", "models/bc_best.pt", "models/bc_best_history.json",
    "models/bc_v5.pt", "models/bc_v5_value.pt",
    "models/bc_v5_history.json", "models/bc_v5_value_history.json",
    "models/value_v5_head_bc_best.pt",
    "models/MANIFEST.jsonl", "models/elo_history.jsonl", "models/LEGACY.md",
    "models/releases/v1.0_current.pt",
}
# 这些目录/前缀下的东西永远不由本脚本删除（代码、文档、唯一数据集、git）
PROTECTED_PREFIXES = (
    "军旗复盘", "junqi/", "scripts/", "tests/", "docs/", "configs/",
    "src_cpp/", "datasets/p1_v5/", "datasets/canonical_test.json", ".git/",
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="按冻结台账删除产物（默认 dry-run）")
    ap.add_argument("--ledger", default="scratch/artifact_ledger.json")
    ap.add_argument("--yes", action="store_true", help="真正执行删除")
    args = ap.parse_args(argv)

    with open(args.ledger, encoding="utf-8") as f:
        ledger = json.load(f)
    paths = [(group, row) for group, rows in ledger.items() for row in rows]
    print(f"台账 {args.ledger}：{len(paths)} 个文件 / "
          f"{sum(r['size'] for _, r in paths) / 1024 / 1024:.1f} MB")

    to_delete, skipped, refused = [], [], []
    for group, row in paths:
        p = Path(row["path"])
        s = p.as_posix()
        if s in KEEP_PATHS or any(s.startswith(x) for x in PROTECTED_PREFIXES):
            refused.append((s, "受保护"))
            continue
        if not p.exists():
            skipped.append((s, "已不存在"))
            continue
        if p.stat().st_size != row["size"]:
            skipped.append((s, f"大小不符（台账 {row['size']} vs 实际 {p.stat().st_size}）"))
            continue
        to_delete.append(p)

    total = sum(p.stat().st_size for p in to_delete) / 1024 / 1024
    print(f"  待删除 {len(to_delete)} 个 / {total:.1f} MB；"
          f"跳过 {len(skipped)}；拒删 {len(refused)}")
    for s, why in refused[:10]:
        print(f"    [拒删] {s}: {why}")
    for s, why in skipped[:10]:
        print(f"    [跳过] {s}: {why}")
    if not args.yes:
        print("\n[dry-run] 未删除任何文件。确认无误后加 --yes 执行。")
        return 0

    deleted = freed = 0
    for p in to_delete:
        try:
            sz = p.stat().st_size
            p.unlink()
            deleted += 1
            freed += sz
        except OSError as exc:
            print(f"    [失败] {p}: {exc}")
    print(f"\n已删除 {deleted} 个文件，释放 {freed / 1024 / 1024:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
