"""阶段一（P1 / P4）权威量化基准：
1. 测量 Finny Table + Hadamard AVX2 增量 NNUE 单次延迟（ns）；
2. 测量 JBS-L1 36 题（expert3 / expert3_nnue40 / p4_hybrid(v4_0)）；
3. 测量 380ms（标准档）与 1800ms（深算档）在 24 个中残局典型盘面上的 d>=4/5/6 穿透率与节点吞吐。
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import junqi_core
from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import encode_state_blob
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import _compute_oracle_scores, build_jbs_l1_puzzles, evaluate_jbs_l1, make_jbs_agent
from junqi.micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
from junqi.nnue import ensure_default_nnue_loaded
from junqi.search import ExpertSearchEngine
from junqi.state import deal


def main() -> None:
    ensure_default_nnue_loaded()
    cfg = RuleConfig()

    # 1. NNUE 增量延迟
    ns_samples = []
    for i, tk in enumerate(("bomb_commander_duel", "fortress_breaker", "half_board_brawl", "open_endgame_sprint")):
        st = gen_micro_scenario(tk, random.Random(2026 + i), cfg)
        blob = encode_state_blob(st)
        junqi_core.bench_nnue_incremental_ns(blob, 5000)
        ns = junqi_core.bench_nnue_incremental_ns(blob, 400_000)
        ns_samples.append((tk, round(ns, 2)))
    mean_ns = round(sum(v for _, v in ns_samples) / len(ns_samples), 2)

    # 2. JBS-L1
    pzs = build_jbs_l1_puzzles()
    omap = _compute_oracle_scores(pzs)
    jbs_l1 = {}
    for sp in ("expert3", "expert3_nnue40"):
        ag = make_jbs_agent(sp, time_limit_ms=500, seed=2026)
        r = evaluate_jbs_l1(ag, pzs, omap)
        jbs_l1[sp] = {
            "overall_score_100": r["overall_score_100"],
            "top1_rate": r["top1_rate"],
            "top3_rate": r["top3_rate"],
            "blunder_rate": r["blunder_rate"],
            "mean_ev_regret": r["mean_ev_regret"],
            "dimensions": {k: v["score_100"] for k, v in r["dimensions"].items()},
            "missed": [m["id"] for m in r["missed_puzzles"]],
        }

    # 3. 380ms / 1800ms LMR 关闭 vs 开启 深度穿透率对比（24 组中盘+微战区混合局面）
    bench_states = []
    rng = random.Random(20261127)
    for i in range(12):
        st = deal(random.Random(8000 + i), cfg)
        for _ in range(rng.randint(36, 85)):
            if st.is_terminal():
                break
            st = st.apply(rng.choice(st.legal_actions()))
        if not st.is_terminal() and len(st.legal_actions()) >= 4:
            bench_states.append(st)
    while len(bench_states) < 24:
        tk = ALL_MICRO_TRACKS[len(bench_states) % len(ALL_MICRO_TRACKS)]
        bench_states.append(gen_micro_scenario(tk, rng, cfg))

    depth_bench = {}
    for ms in (380, 1800):
        for lmr_flag in (False, True):
            depths = []
            nodes_list = []
            lmr_cnt = 0
            eng = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.40), seed=1, use_lmr=lmr_flag)
            for st in bench_states:
                eng.tt.clear()
                eng.clear_heuristics()
                _, _, stats = eng.search(st, max_depth=8, time_limit_ms=ms)
                depths.append(stats.max_depth)
                nodes_list.append(stats.nodes + stats.qnodes)
                lmr_cnt += stats.lmr_reductions
            n = len(depths)
            key = f"expert_nnue40_{ms}ms_lmr_{'on' if lmr_flag else 'off'}"
            depth_bench[key] = {
                "mean_depth": round(sum(depths) / n, 3),
                "d_ge_4_rate": round(sum(1 for d in depths if d >= 4) / n, 4),
                "d_ge_5_rate": round(sum(1 for d in depths if d >= 5) / n, 4),
                "d_ge_6_rate": round(sum(1 for d in depths if d >= 6) / n, 4),
                "mean_total_nodes": int(round(sum(nodes_list) / n)),
                "total_lmr_reductions": lmr_cnt,
            }

    # 同时测 HybridDecisionEngine (p4_hybrid, V4.0 + SharedTT + LMR) 在 380ms / 1800ms 的战术深度穿透
    if os.path.exists("models/v4_0_62ch_rail_attn.pt"):
        for ms in (380, 1800):
            hyb = HybridDecisionEngine(
                model_path="models/v4_0_62ch_rail_attn.pt",
                device="cuda",
                tactical_depth=3,
                time_limit_ms=ms,
                strategic_sims=32 if ms <= 500 else 64,
            )
            h_depths = []
            for st in bench_states[:16]:
                hyb.engine.tt.clear()
                if hyb.engine._cpp_search is not None:
                    hyb.engine._cpp_search.clear_tt()
                hyb.choose_actions(st, topn=1)
                h_depths.append(hyb.last_completed_depth)
            m = len(h_depths)
            depth_bench[f"p4_hybrid_v4_{ms}ms"] = {
                "mean_depth": round(sum(h_depths) / m, 3),
                "d_ge_4_rate": round(sum(1 for d in h_depths if d >= 4) / m, 4),
                "d_ge_5_rate": round(sum(1 for d in h_depths if d >= 5) / m, 4),
                "d_ge_6_rate": round(sum(1 for d in h_depths if d >= 6) / m, 4),
            }

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "nnue_incremental_ns": {
            "mean_ns": mean_ns,
            "per_track_ns": dict(ns_samples),
            "prev_baseline_ns": 594.9,
            "speedup_x": round(594.9 / max(1.0, mean_ns), 2),
        },
        "jbs_l1": jbs_l1,
        "depth_penetration": depth_bench,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/phase1_nnue_lmr_jbs_bench.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
