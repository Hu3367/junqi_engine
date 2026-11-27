"""运行 JBS-v2 Hard (90 题) 全引擎基线摸底评测并落盘 reports/jbs_v2_hard_baseline.json (阶段归属: P4)。"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.jbs_suite import make_jbs_agent
from junqi.jbs_v2_hard import (
    build_jbs_v2_hard_puzzles,
    compute_jbs_v2_oracle_scores,
    evaluate_jbs_v2_hard,
)


def main() -> None:
    puzzles = build_jbs_v2_hard_puzzles()
    print(f"[JBS-v2] 构建完成: {len(puzzles)} 道题，开始计算 d=6 C++ Oracle 参考表 ...", flush=True)
    oracle_map = compute_jbs_v2_oracle_scores(puzzles, oracle_depth=6, oracle_ms=250)

    specs = [
        ("v3_2_bare_policy", "nn_policy", "models/v3_2_62ch_breakout_best.pt", 200),
        ("v4_2_bare_policy", "nn_policy", "models/v4_2_62ch_rail_attn.pt", 200),
        ("v4_3_bare_policy", "nn_policy", "models/v4_3_62ch_rail_attn.pt", 200),
        ("v4_2_gumbel_48", "gumbel_mcts_48", "models/v4_2_62ch_rail_attn.pt", 200),
        ("apk_master", "apk_master", None, 250),
        ("expert3", "expert3", None, 250),
        ("expert3_nnue40", "expert3_nnue40", None, 250),
        ("p4_hybrid_v4_2", "p4_hybrid", "models/v4_2_62ch_rail_attn.pt", 280),
    ]

    summary = {"benchmark": "JBS-v2-Hard-90", "agents": {}}
    for label, sp, mp, ms in specs:
        if mp is not None and not os.path.exists(mp):
            continue
        ag = make_jbs_agent(sp, model_path=mp, device="cuda", time_limit_ms=ms, seed=2026)
        res = evaluate_jbs_v2_hard(ag, puzzles=puzzles, oracle_map=oracle_map)
        dims = {k: v["score_100"] for k, v in res["dimensions"].items()}
        print(
            f"[{label:18s}] 总分={res['overall_score_100']:6.2f} | "
            f"Top1={res['top1_rate']*100:5.1f}% | Blunder={res['blunder_rate']*100:5.1f}% | "
            f"EV_Reg={res['mean_ev_regret']:5.2f} | 维度={dims}",
            flush=True,
        )
        summary["agents"][label] = {
            k: v for k, v in res.items() if k != "details"
        }

    os.makedirs("reports", exist_ok=True)
    out_path = "reports/jbs_v2_hard_baseline.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[JBS-v2] 基线报告已保存至 {out_path}", flush=True)


if __name__ == "__main__":
    main()
