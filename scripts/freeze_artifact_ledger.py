#!/usr/bin/env python3
"""冻结产物台账（只读扫描 → 写 Markdown/JSON），**必须在删除任何字节之前运行**。

为什么需要：`models/`、`datasets/` 都被 `.gitignore` 忽略（`*.pt` 等），
删除后**无法从 git 恢复**。台账把"名字 / 大小 / sha256"固定下来，
使"删掉字节"仍然保留可审计的溯源（谁、多大、指纹多少、为什么删）。

    python scripts/freeze_artifact_ledger.py --out docs/ARTIFACT_LEDGER.md \
        --include datasets/p1_v1 datasets/p1_v2 datasets/p1_v3 datasets/p1_v4 \
                  reports metrics reviews models_b3 models_b3opp models_smoke_v5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

SKIP_DIRS = {"__pycache__", ".git"}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def scan(root: Path, keep: list[str]) -> list[dict]:
    """扫描 root 下所有文件；keep 里的 fnmatch 模式（匹配 basename 或相对路径）跳过。"""
    import fnmatch
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_dir() or any(part in SKIP_DIRS for part in p.parts):
            continue
        rel = p.relative_to(root).as_posix() if root.is_dir() else p.name
        if any(fnmatch.fnmatch(p.name, k) or fnmatch.fnmatch(rel, k) for k in keep):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        rows.append({"path": p.as_posix(), "size": st.st_size,
                     "mtime": time.strftime("%Y-%m-%d %H:%M",
                                            time.localtime(st.st_mtime)),
                     "sha256": sha256(p)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="冻结产物指纹台账（删除前必跑）")
    ap.add_argument("--include", nargs="+", required=True, help="要记账的目录或文件")
    ap.add_argument("--keep", nargs="*", default=[], help="保留模式（fnmatch，不记账）")
    ap.add_argument("--out", default="docs/ARTIFACT_LEDGER.md")
    ap.add_argument("--json-out", default=None, help="可选：JSON 明细落盘路径")
    ap.add_argument("--note", default="", help="删除理由（写进表头）")
    args = ap.parse_args(argv)

    all_rows = {}
    for target in args.include:
        root = Path(target)
        if not root.exists():
            print(f"[skip] 不存在: {target}")
            continue
        # ⚠️ keep 只对**目录**目标生效；显式列出的文件必须记账（否则 basename 同名的
        # 文件会被误保留：`--keep best.pt` 曾因此放过 models_b3/best.pt 等 8 个文件）
        rows = scan(root if root.is_dir() else root.parent,
                    args.keep if root.is_dir() else [])
        if root.is_file():
            rows = [r for r in rows if r["path"] == root.as_posix()]
        if not rows:
            continue
        all_rows[target] = rows
        mb = sum(r["size"] for r in rows) / 1024 / 1024
        print(f"[ledger] {target:24s} {len(rows):5d} 文件 {mb:9.2f} MB")

    total_files = sum(len(v) for v in all_rows.values())
    total_mb = sum(r["size"] for v in all_rows.values() for r in v) / 1024 / 1024

    lines = ["# 已删除产物指纹台账（ARTIFACT LEDGER）", "",
             f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"- 合计：**{total_files} 个文件 / {total_mb:.2f} MB**",
             f"- 删除理由：{args.note or '（未填写）'}",
             "",
             "> ⚠️ 本台账是这些文件**唯一的存续记录**：`models/`、`datasets/` 受 `.gitignore` "
             "忽略（`*.pt` 等），字节删除后**无法从 git 恢复**。",
             "> 若日后需要复核某个结论，用本表的 sha256 与尺寸判断『是否曾是那个文件』。",
             ""]
    for target, rows in all_rows.items():
        sub = sum(r["size"] for r in rows) / 1024 / 1024
        lines += [f"## `{target}`（{len(rows)} 文件 / {sub:.2f} MB）", "",
                  "| 文件 | 大小(MB) | 修改时间 | sha256 |", "|---|---|---|---|"]
        for r in sorted(rows, key=lambda x: -x["size"]):
            lines.append(f"| `{r['path']}` | {r['size'] / 1024 / 1024:.2f} | "
                         f"{r['mtime']} | `{r['sha256'][:32]}…` |")
        lines.append("")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"已写出 {args.out}（{total_files} 文件 / {total_mb:.2f} MB）")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, ensure_ascii=False, indent=1)
        print(f"已写出 {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
