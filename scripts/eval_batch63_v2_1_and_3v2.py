"""第六十三批（P1 / P4）权威验收脚本：JBS-v2.1 Audited (100 题) 完备化基准 + 3v2 残局破阵转换门控：
1. 历史冻结标尺回归：
   - `JBS-L1` (36 题)：`expert3_nnue40` & `p4_hybrid(v6_1)` == 100.00；
   - `JBS-v2 Hard` (90 题冻结标尺)：`expert3_nnue40`, `expert6_nnue40`, `p4_hybrid(v6_1)`；
2. 完备化审计新标尺 `JBS-v2.1 Audited` (100 题，含新增 10 题 `endgame_3v2_fortress_break`)：
   - 横评 `nn_policy(v6_1)`, `gumbel_mcts_48(v6_1)`, `expert3_nnue40`, `expert6_nnue40`, `p4_hybrid(v6_1)`；
3. 专项 `3v2` 破营与简化赛道 48 局同底牌互换赛（`simplify_3v2` + `fortress_breaker` + `sapper_escort`，各 8 副牌×2）：
   - `p4_hybrid(v6_1)` vs `expert2`；
4. 标准 `JBS-L2` 64 局四轨复式实战赛（`seed=20261129` 同种子对标第六十二批 `22W/38D/4L = 64.06%`）：
   - `p4_hybrid(v6_1)` vs `expert2`。
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.config import RuleConfig
from junqi.eval_gate import sprt_trinomial, wilson_ci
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
from junqi.micro_sandbox import gen_micro_scenario
from junqi.nnue import ensure_default_nnue_loaded
from junqi.state import position_key


def _run_3v2_specialist_arena(
    *,
    boards_per_track: int = 8,
    time_limit_ms: int = 240,
    seed: int = 202663,
) -> Dict[str, Any]:
    tracks = ("simplify_3v2", "fortress_breaker", "sapper_escort")
    cfg = RuleConfig()
    wins_a = draws = losses_a = 0
    track_res: Dict[str, Any] = {}

    for ti, trk in enumerate(tracks):
        tw = td = tl = 0
        for bi in range(boards_per_track):
            b_seed = seed + ti * 1000 + bi * 19
            init_st = gen_micro_scenario(trk, random.Random(b_seed), cfg)
            for side_a in (0, 1):
                st = init_st.copy()
                ag_a = make_jbs_agent("p4_hybrid", model_path="models/v6_1_74ch_rl.pt", time_limit_ms=time_limit_ms, seed=b_seed + 1)
                ag_b = make_jbs_agent("expert2", time_limit_ms=time_limit_ms, seed=b_seed + 2)
                hist: Counter = Counter({position_key(st): 1})
                for _ in range(180):
                    if st.is_terminal():
                        break
                    cur = st.turn
                    avoid = {
                        position_key(st.apply(mv))
                        for mv in st.legal_actions()
                        if hist[position_key(st.apply(mv))] >= cfg.repetition_draw_count - 1
                    }
                    ag = ag_a if (cur == side_a) else ag_b
                    act = ag.select_action(st, avoid=avoid or None, history_counts=dict(hist))
                    st = st.apply(act)
                    pk = position_key(st)
                    hist[pk] += 1
                    if hist[pk] >= cfg.repetition_draw_count:
                        st.winner = -1
                        st.win_reason = "repetition_draw"
                        break
                if st.winner == side_a:
                    tw += 1
                elif st.winner == (1 - side_a):
                    tl += 1
                else:
                    td += 1
        wins_a += tw
        draws += td
        losses_a += tl
        tg = tw + td + tl
        track_res[trk] = {
            "games": tg,
            "wins_a": tw,
            "draws": td,
            "losses_a": tl,
            "score_rate_a": round((tw + 0.5 * td) / max(1, tg), 4),
            "win_conversion_rate": round(tw / max(1, tg), 4),
        }

    total = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(1, total)
    ci_lo, ci_hi = wilson_ci(wins_a + 0.5 * draws, total)
    return {
        "games": total,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "score_rate_a": round(sc, 4),
        "win_conversion_rate": round(wins_a / max(1, total), 4),
        "wilson_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "sprt": sprt_trinomial(wins_a, draws, losses_a),
        "tracks": track_res,
    }


def main() -> None:
    t0 = time.perf_counter()
    assert ensure_default_nnue_loaded()

    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2_frozen = build_jbs_v2_hard_puzzles()
    o_v2_frozen = compute_jbs_v2_oracle_scores(p_v2_frozen, oracle_depth=6, oracle_ms=250)
    p_v2_aud = build_jbs_v2_1_audited_puzzles()
    o_v2_aud = compute_jbs_v2_oracle_scores(p_v2_aud, oracle_depth=6, oracle_ms=250)

    ag_bare = make_jbs_agent("nn_policy", model_path="models/v6_1_74ch_rl.pt", time_limit_ms=350)
    ag_gum = make_jbs_agent("gumbel_mcts_48", model_path="models/v6_1_74ch_rl.pt", time_limit_ms=350)
    ag_e3 = make_jbs_agent("expert3_nnue40", time_limit_ms=350)
    ag_e6 = make_jbs_agent("expert6_nnue40", time_limit_ms=350)
    ag_hyb = make_jbs_agent("p4_hybrid", model_path="models/v6_1_74ch_rl.pt", time_limit_ms=350)

    print("[Batch63 Eval] 1/4 评测冻结标尺 JBS-L1 (36) & JBS-v2 Hard (90) ...", flush=True)
    l1_e3 = evaluate_jbs_l1(ag_e3, p_l1, o_l1)
    l1_hyb = evaluate_jbs_l1(ag_hyb, p_l1, o_l1)
    v2f_e3 = evaluate_jbs_v2_hard(ag_e3, p_v2_frozen, o_v2_frozen)
    v2f_e6 = evaluate_jbs_v2_hard(ag_e6, p_v2_frozen, o_v2_frozen)
    v2f_hyb = evaluate_jbs_v2_hard(ag_hyb, p_v2_frozen, o_v2_frozen)
    print(
        f"  Frozen L1 : exp3={l1_e3['overall_score_100']:.2f} | p4_hybrid={l1_hyb['overall_score_100']:.2f}\n"
        f"  Frozen V2 : exp3={v2f_e3['overall_score_100']:.2f} | exp6={v2f_e6['overall_score_100']:.2f} | p4_hybrid={v2f_hyb['overall_score_100']:.2f}",
        flush=True,
    )

    print("[Batch63 Eval] 2/4 评测完备化审计标尺 JBS-v2.1 Audited (100 题，含 3v2 破阵轨) ...", flush=True)
    v2a_res: Dict[str, Any] = {}
    for tag, ag in (
        ("nn_policy_v6_1", ag_bare),
        ("gumbel_mcts_48_v6_1", ag_gum),
        ("expert3_nnue40", ag_e3),
        ("expert6_nnue40", ag_e6),
        ("p4_hybrid_v6_1", ag_hyb),
    ):
        r = evaluate_jbs_v2_1_audited(ag, p_v2_aud, o_v2_aud)
        v2a_res[tag] = {
            "score_100": r["overall_score_100"],
            "top1_rate": r["top1_rate"],
            "top3_rate": r["top3_rate"],
            "blunder_rate": r["blunder_rate"],
            "mean_ev_regret": r["mean_ev_regret"],
            "dimensions": {k: v["score_100"] for k, v in r["dimensions"].items()},
            "missed_ids": [m["id"] for m in r["missed_puzzles"]],
        }
        print(
            f"  {tag:20s}: score={r['overall_score_100']:.2f} top1={r['top1_rate']:.4f} "
            f"blunder={r['blunder_rate']:.4f} dims={v2a_res[tag]['dimensions']}",
            flush=True,
        )

    print("[Batch63 Eval] 3/4 专项 3v2 破营/简化/护工三轨 48 局实战赛 (p4_hybrid vs expert2) ...", flush=True)
    arena_3v2 = _run_3v2_specialist_arena(boards_per_track=8, time_limit_ms=240, seed=202663)
    print(
        f"  3v2 Specialist 48g: {arena_3v2['wins_a']}W/{arena_3v2['draws']}D/{arena_3v2['losses_a']}L "
        f"score={arena_3v2['score_rate_a']:.4f} win_conv={arena_3v2['win_conversion_rate']:.4f} "
        f"sprt={arena_3v2['sprt']['decision']}",
        flush=True,
    )

    print("[Batch63 Eval] 4/4 标准 JBS-L2 64 局四轨实战赛 (seed=20261129 同种子对标) ...", flush=True)
    l2_64g = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        model_a="models/v6_1_74ch_rl.pt",
        boards_per_track=8,
        time_limit_ms=260,
        seed=20261129,
    )
    print(
        f"  JBS-L2 64g: {l2_64g['wins_a']}W/{l2_64g['draws']}D/{l2_64g['losses_a']}L "
        f"score={l2_64g['score_rate_a']:.4f} sprt={l2_64g['sprt']['decision']}",
        flush=True,
    )

    summary = {
        "stage": "Batch 63 (P1/P4: JBS-v2.1 Audited 100-Puzzle Calibration + 3v2 Endgame Fortress-Breaking Optimization)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "frozen_benchmarks": {
            "jbs_l1": {
                "expert3_nnue40": l1_e3["overall_score_100"],
                "p4_hybrid_v6_1": l1_hyb["overall_score_100"],
            },
            "jbs_v2_hard_90_frozen": {
                "expert3_nnue40": v2f_e3["overall_score_100"],
                "expert6_nnue40": v2f_e6["overall_score_100"],
                "p4_hybrid_v6_1": v2f_hyb["overall_score_100"],
            },
        },
        "jbs_v2_1_audited_100": v2a_res,
        "specialist_3v2_arena_48g": arena_3v2,
        "jbs_l2_64g_p4_hybrid_vs_expert2": l2_64g,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/batch63_v2_1_audited_and_3v2_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved reports/batch63_v2_1_audited_and_3v2_eval.json", flush=True)


if __name__ == "__main__":
    main()
