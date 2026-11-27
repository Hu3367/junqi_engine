"""阶段二（P3 / P4）量化验收：48 sims Gumbel Stochastic MCTS vs 常规 PUCT MCTS 对标（JBS-L1 + JBS-L2 32局同牌互换赛）。"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)


def main() -> None:
    mp = "models/v4_0_62ch_rail_attn.pt"
    pzs = build_jbs_l1_puzzles()
    omap = _compute_oracle_scores(pzs)

    l1_out = {}
    for sp in ("nn_policy", "nn_mcts_48", "gumbel_mcts_48"):
        ag = make_jbs_agent(sp, model_path=mp, seed=2026)
        r = evaluate_jbs_l1(ag, pzs, omap)
        l1_out[sp] = {
            "overall_score_100": r["overall_score_100"],
            "top1_rate": r["top1_rate"],
            "top3_rate": r["top3_rate"],
            "blunder_rate": r["blunder_rate"],
            "mean_ev_regret": r["mean_ev_regret"],
            "dimensions": {k: v["score_100"] for k, v in r["dimensions"].items()},
        }

    # 32 局（4 轨 × 4 副牌 × 先后手互换）微战区同模型纯搜索算法对决
    l2_rep = run_jbs_l2_duplicate(
        "gumbel_mcts_48",
        "nn_mcts_48",
        boards_per_track=4,
        model_a=mp,
        model_b=mp,
        seed=202611,
    )

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": mp,
        "jbs_l1_compare": l1_out,
        "jbs_l2_gumbel48_vs_puct48_32g": l2_rep,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/phase2_gumbel_vs_puct_bench.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
