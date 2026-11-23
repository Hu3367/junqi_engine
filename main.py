#!/usr/bin/env python3
"""军棋翻棋推演引擎统一入口（零配置自动切换项目虚拟环境）。

用法示例（无论当前终端 PATH 指向哪个系统 Python 均可直接运行）：
  python main.py                     # 默认直接启动人机对战图形界面 (gui)
  python main.py gui                 # 启动人机对战图形界面
  python main.py calc                # 启动交互式局面计算器
  python main.py replay_gui          # 启动复盘与点评工作台
  python main.py test                # 运行全量单元测试 (pytest)
  python main.py --help              # 查看全部子命令与参数
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _norm(p: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def find_venv_python(root: Path = ROOT) -> tuple[Path, Path] | None:
    """按工程内 venv -> 同级 ../venv_junqi_engine 顺序定位项目虚拟环境解释器。"""
    candidates = [
        root / "venv",
        root.parent / "venv_junqi_engine",
    ]
    rel_bins = (
        Path("Scripts") / "python.exe",
        Path("bin") / "python",
    )
    for venv_dir in candidates:
        for rel in rel_bins:
            py = venv_dir / rel
            if py.is_file():
                return venv_dir, py
    return None


def _in_target_venv(venv_dir: Path, venv_py: Path) -> bool:
    return (
        _norm(sys.prefix) == _norm(venv_dir)
        or _norm(getattr(sys, "exec_prefix", "")) == _norm(venv_dir)
        or _norm(sys.executable) == _norm(venv_py)
    )


def ensure_project_venv(argv: list[str]) -> None:
    """若当前解释器不是项目虚拟环境，则透明转发至项目虚拟环境重新执行。"""
    found = find_venv_python(ROOT)
    if found is None:
        return
    venv_dir, venv_py = found
    if _in_target_venv(venv_dir, venv_py):
        return
    if os.environ.get("_JUNQI_MAIN_REEXEC") == "1":
        return

    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    print(f"[junqi] 检测到非项目解释器 ({sys.executable})，已自动切换至虚拟环境: {venv_py}",
          file=sys.stderr, flush=True)

    env = os.environ.copy()
    env["_JUNQI_MAIN_REEXEC"] = "1"
    rc = subprocess.call(
        [str(venv_py), str(Path(__file__).resolve()), *argv],
        cwd=str(ROOT),
        env=env,
    )
    raise SystemExit(rc)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ensure_project_venv(raw_argv)

    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    effective_argv = raw_argv if raw_argv else ["gui"]

    if effective_argv[0].lower() == "test":
        import pytest
        pytest_args = effective_argv[1:] or ["tests/", "-v", "--tb=short"]
        return int(pytest.main(pytest_args))

    from junqi.__main__ import main as junqi_main
    junqi_main(effective_argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

