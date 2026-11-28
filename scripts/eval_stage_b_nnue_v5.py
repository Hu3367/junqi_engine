"""Stage B (P1/P2/P4) authoritative evaluation script for Stockfish-style Multi-Bucket NNUE v5 (`models/nnue_v5_mb.jnnue`):
1. Unloaded C++ AVX2 Finny incremental leaf latency (`bench_nnue_incremental_ns`);
2. Side-by-side comparison (`nnue_v4_v5co.jnnue` vs `nnue_v5_mb.jnnue`) on:
   - JBS-L1 (36 puzzles) for `expert3_nnue40` & `p4_hybrid`
   - JBS-v2 Hard (90 puzzles) for `expert3_nnue40` & `p4_hybrid`
3. Direct 64-game duplicate head-to-head: `expert3_nnue40(v5_mb)` vs `expert3_nnue40(v4_v5co)`;
4. JBS-L2 64-game duplicate match: `p4_hybrid(v5_mb)` vs `expert2` (same seed=20261128 as Stage A).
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

import junqi_core
from junqi.ai import ExpertAgent
from junqi.config import EvalWeights, RuleConfig, SearchConfig
from junqi.core_bridge import encode_state_blob
from junqi.eval_gate import sprt_trinomial, wilson_ci
from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)
from junqi.jbs_v2_hard import (
    build_jbs_v2_hard_puzzles,
    compute_jbs_v2_oracle_scores,
    evaluate_jbs_v2_hard,
)
from junqi.micro_sandbox import MICRO_TRACKS, gen_micro_scenario
from junqi.nnue import ensure_default_nnue_loaded, load_global_nnue_dual
from junqi.state import position_key


def _eval_nnue_puzzles(nnue_path: str, p1, o1, p2, o2, ms: int = 350) -> Dict[str, Any]:
    assert load_global_nnue_dual(nnue_path), f"Failed to load {nnue_path}"
    st_bench = gen_micro_scenario("bomb_commander_duel", random.Random(2026), RuleConfig())
    blob_bench = encode_state_blob(st_bench)
    junqi_core.bench_nnue_incremental_ns(blob_bench, 5000)
    ns_inc = junqi_core.bench_nnue_incremental_ns(blob_bench, 250_000)

    ag_exp = make_jbs_agent("expert3_nnue40", time_limit_ms=ms)
    ag_hyb = make_jbs_agent("p4_hybrid", time_limit_ms=ms)

    l1_exp = evaluate_jbs_l1(ag_exp, p1, o1)
    l1_hyb = evaluate_jbs_l1(ag_hyb, p1, o1)
    v2_exp = evaluate_jbs_v2_hard(ag_exp, p2, o2)
    v2_hyb = evaluate_jbs_v2_hard(ag_hyb, p2, o2)
    return {
        "nnue_path": nnue_path,
        "file_bytes": os.path.getsize(nnue_path),
        "incremental_ns": round(float(ns_inc), 2),
        "jbs_l1": {
            "expert3_nnue40": {
                "score_100": l1_exp["overall_score_100"],
                "top1_rate": l1_exp["top1_rate"],
                "blunder_rate": l1_exp["blunder_rate"],
                "missed": [m["id"] for m in l1_exp["missed_puzzles"]],
            },
            "p4_hybrid": {
                "score_100": l1_hyb["overall_score_100"],
                "top1_rate": l1_hyb["top1_rate"],
                "blunder_rate": l1_hyb["blunder_rate"],
                "missed": [m["id"] for m in l1_hyb["missed_puzzles"]],
            },
        },
        "jbs_v2_hard": {
            "expert3_nnue40": {
                "score_100": v2_exp["overall_score_100"],
                "top1_rate": v2_exp["top1_rate"],
                "blunder_rate": v2_exp["blunder_rate"],
                "dimensions": v2_exp["dimensions"],
            },
            "p4_hybrid": {
                "score_100": v2_hyb["overall_score_100"],
                "top1_rate": v2_hyb["top1_rate"],
                "blunder_rate": v2_hyb["blunder_rate"],
                "dimensions": v2_hyb["dimensions"],
            },
        },
    }


def _run_direct_nnue_duplicate(
    nnue_a: str,
    nnue_b: str,
    *,
    boards_per_track: int = 8,
    time_limit_ms: int = 180,
    nnue_weight: float = 0.40,
    seed: int = 20261128,
) -> Dict[str, Any]:
    """同底牌先后手互换直面对决：Seat A 挂载 nnue_a vs Seat B 挂载 nnue_b。"""
    cfg = RuleConfig()
    w = EvalWeights(nnue_weight=nnue_weight)
    scfg = SearchConfig(depth=3, time_limit_ms=time_limit_ms)
    wins_a = draws = losses_a = 0

    for ti, track in enumerate(MICRO_TRACKS):
        for bi in range(boards_per_track):
            b_seed = seed + ti * 1000 + bi * 17
            init_st = gen_micro_scenario(track, random.Random(b_seed), cfg)
            for side_a in (0, 1):
                st = init_st.copy()
                ag0 = ExpertAgent(scfg, weights=w, seed=b_seed + 1)
                ag1 = ExpertAgent(scfg, weights=w, seed=b_seed + 2)
                hist: Counter = Counter({position_key(st): 1})
                max_plies = 220
                for _ in range(max_plies):
                    if st.is_terminal():
                        break
                    cur = st.turn
                    use_path = nnue_a if (cur == side_a) else nnue_b
                    load_global_nnue_dual(use_path)
                    avoid = {
                        position_key(st.apply(mv))
                        for mv in st.legal_actions()
                        if hist[position_key(st.apply(mv))] >= cfg.repetition_draw_count - 1
                    }
                    ag = ag0 if cur == 0 else ag1
                    scored = ag.choose_actions(st, topn=1, avoid=avoid)
                    if not scored:
                        break
                    st = st.apply(scored[0][0])
                    pk = position_key(st)
                    hist[pk] += 1
                    if hist[pk] >= cfg.repetition_draw_count:
                        st.winner = -1
                        st.win_reason = "repetition_draw"
                        break
                if st.winner == side_a:
                    wins_a += 1
                elif st.winner == (1 - side_a):
                    losses_a += 1
                else:
                    draws += 1

    total = wins_a + draws + losses_a
    score_a = (wins_a + 0.5 * draws) / max(1, total)
    ci_lo, ci_hi = wilson_ci(wins_a + 0.5 * draws, total)
    sprt = sprt_trinomial(wins_a, draws, losses_a)
    return {
        "nnue_a": nnue_a,
        "nnue_b": nnue_b,
        "games": total,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "score_rate_a": round(score_a, 4),
        "wilson_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "sprt": sprt,
    }


def main() -> None:
    t0 = time.perf_counter()
    v4_path = "models/nnue_v4_v5co.jnnue"
    v5_path = "models/nnue_v5_mb.jnnue"
    assert os.path.isfile(v4_path) and os.path.isfile(v5_path)

    p1 = build_jbs_l1_puzzles()
    o1 = _compute_oracle_scores(p1)
    p2 = build_jbs_v2_hard_puzzles()
    o2 = compute_jbs_v2_oracle_scores(p2, oracle_depth=6, oracle_ms=250)

    print("[Stage-B Eval] 1/4 评测旧版单头基线 models/nnue_v4_v5co.jnnue ...", flush=True)
    res_v4 = _eval_nnue_puzzles(v4_path, p1, o1, p2, o2, ms=350)
    print(
        f"  v4_v5co | ns={res_v4['incremental_ns']}ns | "
        f"L1(exp={res_v4['jbs_l1']['expert3_nnue40']['score_100']:.2f}, hyb={res_v4['jbs_l1']['p4_hybrid']['score_100']:.2f}) | "
        f"V2(exp={res_v4['jbs_v2_hard']['expert3_nnue40']['score_100']:.2f}, hyb={res_v4['jbs_v2_hard']['p4_hybrid']['score_100']:.2f})",
        flush=True,
    )

    print("[Stage-B Eval] 2/4 评测新版五分桶 models/nnue_v5_mb.jnnue ...", flush=True)
    res_v5 = _eval_nnue_puzzles(v5_path, p1, o1, p2, o2, ms=350)
    print(
        f"  v5_mb   | ns={res_v5['incremental_ns']}ns | "
        f"L1(exp={res_v5['jbs_l1']['expert3_nnue40']['score_100']:.2f}, hyb={res_v5['jbs_l1']['p4_hybrid']['score_100']:.2f}) | "
        f"V2(exp={res_v5['jbs_v2_hard']['expert3_nnue40']['score_100']:.2f}, hyb={res_v5['jbs_v2_hard']['p4_hybrid']['score_100']:.2f})",
        flush=True,
    )

    print("[Stage-B Eval] 3/4 64 局直面对决: expert3_nnue40(v5_mb) vs expert3_nnue40(v4_v5co) ...", flush=True)
    h2h_nnue = _run_direct_nnue_duplicate(v5_path, v4_path, boards_per_track=8, time_limit_ms=180, nnue_weight=0.40, seed=20261128)
    print(
        f"  Direct NNUE 64g: {h2h_nnue['wins_a']}W/{h2h_nnue['draws']}D/{h2h_nnue['losses_a']}L "
        f"score={h2h_nnue['score_rate_a']:.4f} sprt={h2h_nnue['sprt']['decision']}",
        flush=True,
    )

    print("[Stage-B Eval] 4/4 JBS-L2 64 局实战赛: p4_hybrid(v5_mb) vs expert2 ...", flush=True)
    load_global_nnue_dual(v5_path)
    l2_hyb = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        time_limit_ms=260,
        seed=20261128,
    )
    print(
        f"  JBS-L2 64g p4_hybrid(v5_mb) vs expert2: {l2_hyb['wins_a']}W/{l2_hyb['draws']}D/{l2_hyb['losses_a']}L "
        f"score={l2_hyb['score_rate_a']:.4f} sprt={l2_hyb['sprt']['decision']}",
        flush=True,
    )
    ensure_default_nnue_loaded()

    summary = {
        "stage": "V6-Roadmap Stage B (P1/P2/P4: Stockfish-style 5-Bucket NNUE v5 Evaluation)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "nnue_v4_v5co": res_v4,
        "nnue_v5_mb": res_v5,
        "direct_nnue_64g_v5_vs_v4": h2h_nnue,
        "jbs_l2_64g_p4_hybrid_v5_vs_expert2": l2_hyb,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/stage_b_nnue_v5_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved reports/stage_b_nnue_v5_eval.json", flush=True)


if __name__ == "__main__":
    main()
