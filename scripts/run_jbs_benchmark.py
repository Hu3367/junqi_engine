"""运行 JBS 军棋科学量化评测套件（L1 六维棋理题库 + L2 原生 12×5 微战区复式接力赛）。

用法示例：
  ..\venv_junqi_engine\Scripts\python.exe scripts/run_jbs_benchmark.py --mode all \
      --l1-engines search2,nn_policy,expert3,p4_hybrid \
      --a p4_hybrid --b expert2 --boards-per-track 6 --time-ms 350 \
      --out reports/jbs_baseline_20261124.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from junqi.jbs_suite import (
    L1_DIMENSIONS,
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)


def _print_l1_report(l1_results: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 96)
    print("【JBS-L1】六维战术与棋理标准题库评测成绩单（共 36 题 · 零随机方差）")
    print("=" * 96)
    hdr = f"{'引擎规格':<38} | {'总分':>6} | {'Top1率':>7} | {'Top3率':>7} | {'恶手率':>7} | {'平均遗憾':>8} | {'耗时':>6}"
    print(hdr)
    print("-" * 96)
    for r in l1_results:
        print(
            f"{r['agent']:<38} | {r['overall_score_100']:>6.2f} | "
            f"{r['top1_rate']*100:>6.1f}% | {r['top3_rate']*100:>6.1f}% | "
            f"{r['blunder_rate']*100:>6.1f}% | {r['mean_ev_regret']:>7.2f} | {r['elapsed_sec']:>5.1f}s"
        )

    print("\n--- 六大棋理维度百分制雷达拆分 ---")
    dim_hdr = f"{'能力维度':<24}" + "".join(f" | {r['agent'][:16]:>16}" for r in l1_results)
    print(dim_hdr)
    print("-" * len(dim_hdr))
    for dk, dname in L1_DIMENSIONS.items():
        row = f"{dname:<20}"
        for r in l1_results:
            sc = r["dimensions"][dk]["score_100"]
            row += f" | {sc:>16.1f}"
        print(row)

    if l1_results:
        focus = l1_results[-1]
        missed = focus.get("missed_puzzles", [])
        print(f"\n--- 主测引擎 [{focus['agent']}] 未命中 Top-1 题目诊断 ({len(missed)}/{focus['total_puzzles']}) ---")
        for m in missed:
            tag = " [BLUNDER!]" if m["blunder"] else ""
            print(
                f"  - {m['id']} ({m['title']}): 实选={m['chosen']} | 正解={m['good']} "
                f"| 得分={m['score']} | 遗憾={m['ev_regret']}{tag}"
            )


def _print_l2_report(l2: Dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print(f"【JBS-L2】原生 12×5 微战区复式同牌换边接力赛: {l2['agent_a']} vs {l2['agent_b']}")
    print("=" * 96)
    print(
        f"总局数: {l2['total_games']} ({l2['boards_per_track']} 副牌/轨道 × 4 轨道 × 先后手) | "
        f"耗时: {l2['elapsed_sec']}s | 平均手数: {l2['avg_plies']} 手 (告别 300 手垃圾时间)"
    )
    print(
        f"战绩 (A 视角): {l2['wins_a']} 胜 / {l2['draws']} 和 / {l2['losses_a']} 负 | "
        f"综合得分率: {l2['score_rate_a']*100:.2f}% (Wilson 95% CI {l2['wilson_95_ci']}) | "
        f"决胜局胜率: {l2['decisive_win_rate_a']*100:.2f}% | Elo 差: {l2['elo_diff_a']:+.1f}"
    )
    pz = l2["paired_z"]
    pd = l2["paired_delta"]
    print(
        f"配对统计: paired_z={pz['z']:.2f} (p={pz['p_two_sided']:.4f}) | "
        f"paired_Δ={pd['mean']:+.2f} (t={pd['t']:.2f}, p={pd['p_two_sided']:.4f}) | "
        f"SPRT={l2['sprt']['decision']}"
    )
    qm = l2["quality_metrics"]
    print("\n--- 过程棋理质量硬指标（优势收官能力 vs 循环踱步倾向） ---")
    print(
        f"  1. 优势破阵转化率 (fortress_breaker 执优赢棋率): "
        f"A={qm['adv_conversion_rate_a']*100:.1f}%  vs  B={qm['adv_conversion_rate_b']*100:.1f}%"
    )
    print(
        f"  2. 劣势铁桶守御率 (fortress_breaker 执劣不败率): "
        f"A={qm['fortress_hold_rate_a']*100:.1f}%  vs  B={qm['fortress_hold_rate_b']*100:.1f}%"
    )
    print(
        f"  3. 往复踱步频率   (每 100 步移动中 A->B->A 次数): "
        f"A={qm['ping_pong_per_100_moves_a']:.2f}   vs  B={qm['ping_pong_per_100_moves_b']:.2f}"
    )
    print(
        f"  4. 平均赢棋收官手数: A={qm['avg_win_plies_a']} 手 vs B={qm['avg_win_plies_b']} 手 | "
        f"终局原因分布: {l2['end_reasons']}"
    )
    print("\n--- 四大微战区轨道明细 ---")
    for tk, ts in l2["tracks"].items():
        print(
            f"  - {tk:<22}: {ts['wins_a']:>2}W / {ts['draws']:>2}D / {ts['losses_a']:>2}L "
            f"(得分率 {ts['score_rate_a']*100:5.1f}%, 均长 {ts['avg_plies']:4.1f} 手)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="JBS 军棋科学量化评测基准 (L1 六维题库 + L2 微战区接力赛)")
    parser.add_argument("--mode", choices=["all", "l1", "l2"], default="all")
    parser.add_argument("--l1-engines", type=str, default="search2,nn_policy,expert3,p4_hybrid",
                        help="逗号分隔的 L1 横向对比引擎列表")
    parser.add_argument("--model-a", type=str, default=None, help="主测模型路径（默认 v3_62ch_selfplay_best.pt）")
    parser.add_argument("--model-b", type=str, default=None, help="对照模型路径")
    parser.add_argument("--a", type=str, default="p4_hybrid", help="L2 候选引擎 A")
    parser.add_argument("--b", type=str, default="expert2", help="L2 基准引擎 B")
    parser.add_argument("--boards-per-track", type=int, default=6, help="L2 每个微战区轨道的独立牌面数（每牌面赛2局）")
    parser.add_argument("--time-ms", type=int, default=350, help="单步思考时间上限(ms)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--out", type=str, default="reports/jbs_benchmark_latest.json")
    args = parser.parse_args()

    payload: Dict[str, Any] = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "args": vars(args),
    }

    if args.mode in ("all", "l1"):
        puzzles = build_jbs_l1_puzzles()
        oracle_map = _compute_oracle_scores(puzzles, oracle_depth=3, oracle_ms=1000)
        specs = [s.strip() for s in args.l1_engines.split(",") if s.strip()]
        l1_list = []
        for sp in specs:
            ag = make_jbs_agent(sp, model_path=args.model_a, device=args.device,
                                time_limit_ms=max(args.time_ms, 500), seed=args.seed)
            l1_list.append(evaluate_jbs_l1(ag, puzzles=puzzles, oracle_map=oracle_map))
        _print_l1_report(l1_list)
        payload["l1"] = l1_list

    if args.mode in ("all", "l2"):
        l2_res = run_jbs_l2_duplicate(
            args.a, args.b,
            boards_per_track=args.boards_per_track,
            model_a=args.model_a,
            model_b=args.model_b,
            device=args.device,
            time_limit_ms=args.time_ms,
            seed=args.seed,
        )
        _print_l2_report(l2_res)
        payload["l2"] = l2_res

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\n[OK] 完整量化评测报告已落盘至: {args.out}")


if __name__ == "__main__":
    main()
