"""第六十四批（动作 2，P1 / P3 / P4）空载权威验收脚本：
1. `gumbel_mcts_48(v6_1)` 升级前后对比：
   - `JBS-L1` (36 题)
   - 冻结 `JBS-v2 Hard` (90 题)
   - `JBS-v2.1 Audited` (100 题，重点检验残池翻牌轨与 3v2 破阵轨跃升)
2. `p4_hybrid(v6_1)` 基准回归：
   - `JBS-L1` == 100.00、冻结 `JBS-v2 Hard`、`JBS-v2.1 Audited`
3. GUI 四档算力（快 400ms / 标准 1800ms / 深算 5000ms）真实搜索深度穿透与必杀早停实测；
4. 标准 `JBS-L2` 64 局四轨实战赛（`seed=20261129` 同种子对标，`p4_hybrid` 开启升级后走廊二阶段 MCTS）。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.config import RuleConfig
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles, evaluate_jbs_v2_1_audited
from junqi.jbs_v2_hard import (
    build_jbs_v2_hard_puzzles,
    compute_jbs_v2_oracle_scores,
    evaluate_jbs_v2_hard,
)
from junqi.micro_sandbox import make_conserved_state
from junqi.nnue import ensure_default_nnue_loaded
from junqi.rules import Rank
from junqi.state import Piece


def _bench_gui_presets() -> Dict[str, Any]:
    p_aud = {p.puzzle_id: p for p in build_jbs_v2_1_audited_puzzles()}
    st_mate = p_aud["MS_01"].state
    st_mid_dark = p_aud["RF_19"].state
    st_open_end = make_conserved_state(
        {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (7, 1): Piece("r", Rank.SI, True),
            (8, 2): Piece("r", Rank.JUN, True),
            (9, 3): Piece("r", Rank.LV, True),
            (2, 1): Piece("b", Rank.SI, True),
            (3, 2): Piece("b", Rank.JUN, True),
            (4, 3): Piece("b", Rank.LV, True),
        },
        turn=0,
        seat_color={0: "r", 1: "b"},
        quiet=6,
        ply=118,
        cfg=RuleConfig(),
    )

    out: Dict[str, Any] = {}
    for label, base_d, ms in (("fast_400ms", 3, 400), ("std_1800ms", 6, 1800), ("deep_5000ms", 9, 5000)):
        hyb = HybridDecisionEngine(
            model_path="models/v6_1_74ch_rl.pt",
            tactical_depth=base_d,
            time_limit_ms=ms,
            seed=2026,
        )
        t0 = time.perf_counter()
        hyb.choose_actions(st_open_end, topn=1)
        t_end = round(time.perf_counter() - t0, 3)
        d_end = hyb.last_completed_depth

        t1 = time.perf_counter()
        hyb.choose_actions(st_mid_dark, topn=1)
        t_mid = round(time.perf_counter() - t1, 3)
        d_mid = hyb.last_completed_depth
        sims_mid = hyb.last_mcts_sims

        t2 = time.perf_counter()
        hyb.choose_actions(st_mate, topn=1)
        t_mate = round(time.perf_counter() - t2, 3)
        d_mate = hyb.last_completed_depth

        out[label] = {
            "open_3v3_depth": d_end,
            "open_3v3_sec": t_end,
            "dark_4hid_depth": d_mid,
            "dark_4hid_mcts_sims": sims_mid,
            "dark_4hid_sec": t_mid,
            "mate_lock_depth": d_mate,
            "mate_lock_sec": t_mate,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    assert ensure_default_nnue_loaded()

    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)

    # 预热一次 CUDA / C++ 多核线程池页面，消除首题冷启动计时抖动
    _warm = make_jbs_agent("p4_hybrid", model_path="models/v6_1_74ch_rl.pt", time_limit_ms=350)
    _warm.choose_actions(p_l1[0].state, topn=1)
    del _warm

    ag_gum = make_jbs_agent("gumbel_mcts_48", model_path="models/v6_1_74ch_rl.pt", time_limit_ms=350)
    ag_hyb = make_jbs_agent("p4_hybrid", model_path="models/v6_1_74ch_rl.pt", time_limit_ms=350)

    print("[Batch64 Eval] 1/4 评测升级后纯树搜索 gumbel_mcts_48(v6_1) ...", flush=True)
    gum_l1 = evaluate_jbs_l1(ag_gum, p_l1, o_l1)
    gum_v2f = evaluate_jbs_v2_hard(ag_gum, p_v2f, o_v2f)
    gum_v2a = evaluate_jbs_v2_1_audited(ag_gum, p_v2a, o_v2a)
    print(
        f"  gumbel_mcts_48 | L1={gum_l1['overall_score_100']:.2f} (blunder={gum_l1['blunder_rate']:.4f}) | "
        f"V2_Frozen={gum_v2f['overall_score_100']:.2f} (blunder={gum_v2f['blunder_rate']:.4f}) | "
        f"V2.1_Audited={gum_v2a['overall_score_100']:.2f} (blunder={gum_v2a['blunder_rate']:.4f}, "
        f"dims={ {k: v['score_100'] for k, v in gum_v2a['dimensions'].items()} })",
        flush=True,
    )

    print("[Batch64 Eval] 2/4 评测升级后主力引擎 p4_hybrid(v6_1) ...", flush=True)
    hyb_l1 = evaluate_jbs_l1(ag_hyb, p_l1, o_l1)
    hyb_v2f = evaluate_jbs_v2_hard(ag_hyb, p_v2f, o_v2f)
    hyb_v2a = evaluate_jbs_v2_1_audited(ag_hyb, p_v2a, o_v2a)
    print(
        f"  p4_hybrid      | L1={hyb_l1['overall_score_100']:.2f} | "
        f"V2_Frozen={hyb_v2f['overall_score_100']:.2f} | "
        f"V2.1_Audited={hyb_v2a['overall_score_100']:.2f} "
        f"(dims={ {k: v['score_100'] for k, v in hyb_v2a['dimensions'].items()} })",
        flush=True,
    )

    print("[Batch64 Eval] 3/4 实测 GUI 快/标准/深算档真实深度穿透与必杀早停 ...", flush=True)
    gui_prof = _bench_gui_presets()
    print(f"  GUI Presets: {gui_prof}", flush=True)

    print("[Batch64 Eval] 4/4 标准 JBS-L2 64 局四轨实战赛 (p4_hybrid 400ms 开启双阶段走廊 MCTS vs expert2) ...", flush=True)
    l2_64g = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        model_a="models/v6_1_74ch_rl.pt",
        boards_per_track=8,
        time_limit_ms=360,
        seed=20261129,
    )
    print(
        f"  JBS-L2 64g (360ms dual-stage): {l2_64g['wins_a']}W/{l2_64g['draws']}D/{l2_64g['losses_a']}L "
        f"score={l2_64g['score_rate_a']:.4f} sprt={l2_64g['sprt']['decision']}",
        flush=True,
    )

    summary = {
        "stage": "Batch 64 (P1/P3/P4: Action 2 MCTS Exact Low-Hidden Quota & EndgameTB Leaf + GUI Deep Depth Unlock)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gumbel_mcts_48_v6_1": {
            "jbs_l1": {
                "score_100": gum_l1["overall_score_100"],
                "top1_rate": gum_l1["top1_rate"],
                "blunder_rate": gum_l1["blunder_rate"],
            },
            "jbs_v2_hard_frozen": {
                "score_100": gum_v2f["overall_score_100"],
                "top1_rate": gum_v2f["top1_rate"],
                "blunder_rate": gum_v2f["blunder_rate"],
                "dimensions": {k: v["score_100"] for k, v in gum_v2f["dimensions"].items()},
            },
            "jbs_v2_1_audited": {
                "score_100": gum_v2a["overall_score_100"],
                "top1_rate": gum_v2a["top1_rate"],
                "blunder_rate": gum_v2a["blunder_rate"],
                "dimensions": {k: v["score_100"] for k, v in gum_v2a["dimensions"].items()},
            },
        },
        "p4_hybrid_v6_1": {
            "jbs_l1": hyb_l1["overall_score_100"],
            "jbs_v2_hard_frozen": hyb_v2f["overall_score_100"],
            "jbs_v2_1_audited": {
                "score_100": hyb_v2a["overall_score_100"],
                "top1_rate": hyb_v2a["top1_rate"],
                "blunder_rate": hyb_v2a["blunder_rate"],
                "dimensions": {k: v["score_100"] for k, v in hyb_v2a["dimensions"].items()},
            },
        },
        "gui_depth_and_mate_early_exit": gui_prof,
        "jbs_l2_64g_dual_stage_360ms": l2_64g,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/batch64_action2_mcts_and_depth_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved reports/batch64_action2_mcts_and_depth_eval.json", flush=True)


if __name__ == "__main__":
    main()
