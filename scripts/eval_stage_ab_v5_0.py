"""Stage A+B 权威多标尺综合验收与正式晋升门控脚本 (阶段归属: P2 / P3 / P4)。

评测四重权威标尺（全程串行无 CPU 争抢）：
1. 标尺 1：冻结测试集 `datasets/p1_v6_62ch/test` Value 健康度四代横向对比 (V3.2 / V4.2 / V4.3 / V5.0)；
2. 标尺 2：`JBS-L1` (36题) + `JBS-v2 Hard` (90题) 裸网 / Gumbel-MCTS-48 / P4-Hybrid 全面对比；
3. 标尺 3：`JBS-L2` 64 局四轨微战区同牌换边复式接力赛 (`p4_hybrid(v5_0)` vs `expert2`)；
4. 标尺 4：
   - 240 局跨四场景对称配对门控 (`gumbel_mcts_32(v5_0)` vs `gumbel_mcts_32(v4_2)`)；
   - 480 局官方正式晋级协议 (`nn_mcts_32(v5_0)` vs `nn_mcts_32(models/best.pt)`)，
     若同时通过 `p1_test` Value 硬门槛与 `promote_candidate` 统计显著判据，自动备份并升级 `models/best.pt`。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.eval_gate import promote_candidate, run_gate, sprt_trinomial, wilson_ci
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
from junqi.net import JunqiNet
from junqi.train_rl import GATE_STAGES, _load_eval_jsons, decide_promotion, value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays


def _run_four_stage_gate(
    spec: str,
    model_a: str,
    model_b: str,
    seeds_per_stage: int,
    workers: int,
    device: str,
    base_seed: int,
) -> Dict[str, Any]:
    stage_stats: Dict[str, dict] = {}
    tot_w = tot_d = tot_l = 0
    all_reasons: Dict[str, Dict[str, int]] = {}

    scenarios = [(st, _load_eval_jsons(st, seeds_per_stage)) for st in GATE_STAGES]
    scenarios.append(("random", [None] * seeds_per_stage))

    for s_idx, (name, jsons) in enumerate(scenarios):
        n_sd = len(jsons)
        seeds = [base_seed + s_idx * 10000 + i for i in range(n_sd)]
        t_s = time.perf_counter()
        rep = run_gate(
            spec,
            spec,
            seeds=seeds,
            workers=workers,
            model_a=model_a,
            model_b=model_b,
            init_states=jsons,
            device=device,
        )
        el = round(time.perf_counter() - t_s, 2)
        t = rep["totals"]
        tot_w += t["wins"]
        tot_d += t["draws"]
        tot_l += t["losses"]
        for r_k, r_v in rep.get("reason_breakdown", {}).items():
            dst = all_reasons.setdefault(r_k, {"wins": 0, "draws": 0, "losses": 0})
            for bk in ("wins", "draws", "losses"):
                dst[bk] += r_v.get(bk, 0)

        stage_stats[name] = {
            "wins": t["wins"],
            "draws": t["draws"],
            "losses": t["losses"],
            "games": rep["n_games"],
            "score_rate": round(rep["score_rate"], 4),
            "wilson_95": [round(x, 4) for x in rep["score_rate_wilson"]],
            "adjudicated_score_rate": round(rep["adjudicated"]["score_rate"], 4),
            "elapsed_sec": el,
        }
        print(
            f"  [Gate-{name:8s}] {t['wins']}W/{t['draws']}D/{t['losses']}L "
            f"(score={rep['score_rate']*100:.2f}%, adj={rep['adjudicated']['score_rate']*100:.2f}%, {el:.1f}s)",
            flush=True,
        )

    n_tot = tot_w + tot_d + tot_l
    sc_sum = tot_w + 0.5 * tot_d
    sc_rate = sc_sum / max(1, n_tot)
    wil = wilson_ci(sc_sum, n_tot)
    sprt = sprt_trinomial(tot_w, tot_d, tot_l)
    promote_flag = bool(n_tot > 0 and wil[0] > 0.5 and sprt["decision"] != "accept_h0")

    stage_stats["overall"] = {
        "wins": tot_w,
        "draws": tot_d,
        "losses": tot_l,
        "games": n_tot,
        "reasons": {k: sum(v.values()) for k, v in all_reasons.items()},
    }
    return {
        "spec": spec,
        "model_a": model_a,
        "model_b": model_b,
        "n_games": n_tot,
        "totals": {"wins": tot_w, "draws": tot_d, "losses": tot_l},
        "score_rate": round(sc_rate, 4),
        "score_rate_wilson": [round(wil[0], 4), round(wil[1], 4)],
        "sprt": {
            "llr": round(float(sprt["llr"]), 4),
            "decision": sprt["decision"],
            "lower": round(float(sprt["lower"]), 4),
            "upper": round(float(sprt["upper"]), 4),
        },
        "promote": promote_flag,
        "reason_breakdown": all_reasons,
        "stages": stage_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cand", default="models/v5_0_distill.pt")
    parser.add_argument("--v4-2", default="models/v4_2_62ch_rail_attn.pt")
    parser.add_argument("--best", default="models/best.pt")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="reports/stage_ab_v5_0_eval.json")
    parser.add_argument("--auto-promote-best", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    report: Dict[str, Any] = {"candidate": args.cand, "device": device}

    # ---------------- 1. 冻结测试集 p1_v6_62ch/test 四代 Value 健康度 ----------------
    print("\n=== [标尺 1] 冻结测试集 datasets/p1_v6_62ch/test Value 健康度 ===", flush=True)
    p1_test = load_p1_arrays("datasets/p1_v6_62ch", "test")
    val_models = [
        ("v3_2", "models/v3_2_62ch_breakout_best.pt"),
        ("v4_2", args.v4_2),
        ("v4_3", "models/v4_3_62ch_rail_attn.pt"),
        ("v5_0", args.cand),
    ]
    p1_results = {}
    for tag, mp in val_models:
        if not os.path.isfile(mp):
            continue
        net = JunqiNet.load_from_file(mp, device=device)
        vh = evaluate_value_health(net, p1_test["x"], p1_test["y"], p1_test["v"], device=device)
        ok, msg = value_acceptance(vh)
        vh["accepted"] = ok
        vh["accept_detail"] = msg
        p1_results[tag] = vh
        print(
            f"  [{tag:4s}] BalAcc={vh['balanced_acc']:.4f} | AUC={vh['auc']:.4f} | "
            f"MAE={vh['mae']:.4f} | collapse={vh['collapse_warning']} | accepted={ok}",
            flush=True,
        )
    report["scale1_p1_test_value"] = p1_results

    # ---------------- 2. JBS-L1 (36题) + JBS-v2 Hard (90题) ----------------
    print("\n=== [标尺 2] JBS-L1 (36题) 与 JBS-v2 Hard (90题) 棋理与战术测评 ===", flush=True)
    l1_pzs = build_jbs_l1_puzzles()
    l1_omap = _compute_oracle_scores(l1_pzs)
    v2_pzs = build_jbs_v2_hard_puzzles()
    v2_omap = compute_jbs_v2_oracle_scores(v2_pzs, oracle_depth=6, oracle_ms=220)

    jbs_specs = [
        ("v4_2_bare", "nn_policy", args.v4_2, 200),
        ("v5_0_bare", "nn_policy", args.cand, 200),
        ("v4_2_gumbel48", "gumbel_mcts_48", args.v4_2, 200),
        ("v5_0_gumbel48", "gumbel_mcts_48", args.cand, 200),
        ("p4_hybrid_v4_2", "p4_hybrid", args.v4_2, 280),
        ("p4_hybrid_v5_0", "p4_hybrid", args.cand, 280),
    ]
    jbs_out = {"jbs_l1_36": {}, "jbs_v2_hard_90": {}}
    for lbl, sp, mp, ms in jbs_specs:
        ag = make_jbs_agent(sp, model_path=mp, device=device, time_limit_ms=ms, seed=2026)
        r1 = evaluate_jbs_l1(ag, puzzles=l1_pzs, oracle_map=l1_omap)
        r2 = evaluate_jbs_v2_hard(ag, puzzles=v2_pzs, oracle_map=v2_omap)
        jbs_out["jbs_l1_36"][lbl] = {
            "score_100": r1["overall_score_100"],
            "top1_rate": r1["top1_rate"],
            "blunder_rate": r1["blunder_rate"],
            "mean_ev_regret": r1["mean_ev_regret"],
            "dimensions": {k: v["score_100"] for k, v in r1["dimensions"].items()},
        }
        jbs_out["jbs_v2_hard_90"][lbl] = {
            "score_100": r2["overall_score_100"],
            "top1_rate": r2["top1_rate"],
            "blunder_rate": r2["blunder_rate"],
            "mean_ev_regret": r2["mean_ev_regret"],
            "dimensions": {k: v["score_100"] for k, v in r2["dimensions"].items()},
        }
        print(
            f"  [{lbl:16s}] JBS-L1={r1['overall_score_100']:6.2f} (Top1={r1['top1_rate']*100:4.1f}%, Blun={r1['blunder_rate']*100:4.1f}%) | "
            f"JBS-v2-Hard={r2['overall_score_100']:6.2f} (Top1={r2['top1_rate']*100:4.1f}%, Blun={r2['blunder_rate']*100:4.1f}%)",
            flush=True,
        )
    report["scale2_jbs"] = jbs_out

    # ---------------- 3. JBS-L2 64 局微战区同牌换边复式赛 ----------------
    print("\n=== [标尺 3] JBS-L2 64 局微战区复式接力赛: p4_hybrid(v5_0) vs expert2 ===", flush=True)
    l2_rep = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        model_a=args.cand,
        boards_per_track=8,
        time_limit_ms=260,
        device=device,
        seed=20261124,
    )
    print(
        f"  [JBS-L2 64g] {l2_rep['wins_a']}W/{l2_rep['draws']}D/{l2_rep['losses_a']}L "
        f"| score={l2_rep['score_rate_a']*100:.2f}% | Wilson95={l2_rep['wilson_95_ci']} "
        f"| adv_conv={l2_rep['quality_metrics']['adv_conversion_rate_a']*100:.1f}%",
        flush=True,
    )
    report["scale3_jbs_l2_64g"] = l2_rep

    # ---------------- 4A. 240 局跨四场景对称配对门控: V5.0 vs V4.2 ----------------
    print("\n=== [标尺 4A] 240 局跨四场景对称 MCTS 门控: gumbel_mcts_32(v5_0) vs gumbel_mcts_32(v4_2) ===", flush=True)
    gate_v4_2 = _run_four_stage_gate(
        spec="gumbel_mcts_32",
        model_a=args.cand,
        model_b=args.v4_2,
        seeds_per_stage=30,
        workers=args.workers,
        device=device,
        base_seed=700000,
    )
    ok_v4_2, msg_v4_2 = decide_promotion(
        gate_v4_2["stages"], value_health=p1_results["v5_0"]
    )
    gate_v4_2["decide_promotion"] = ok_v4_2
    gate_v4_2["decide_detail"] = msg_v4_2
    print(
        f"  [V5.0 vs V4.2 总结] {gate_v4_2['totals']} | score={gate_v4_2['score_rate']*100:.2f}% "
        f"| Wilson={gate_v4_2['score_rate_wilson']} | SPRT={gate_v4_2['sprt']['decision']} | pass={ok_v4_2} ({msg_v4_2})",
        flush=True,
    )
    report["scale4a_vs_v4_2_240g"] = gate_v4_2

    # ---------------- 4B. 480 局官方正式晋级协议: V5.0 vs models/best.pt ----------------
    if os.path.isfile(args.best):
        print("\n=== [标尺 4B] 480 局官方正式晋级协议: nn_mcts_32(v5_0) vs nn_mcts_32(models/best.pt) ===", flush=True)
        gate_best = _run_four_stage_gate(
            spec="nn_mcts_32",
            model_a=args.cand,
            model_b=args.best,
            seeds_per_stage=60,
            workers=args.workers,
            device=device,
            base_seed=800000,
        )
        ok_best, msg_best = decide_promotion(
            gate_best["stages"], strict_stages=True, value_health=p1_results["v5_0"]
        )
        gate_best["strict_decide_promotion"] = ok_best
        gate_best["strict_decide_detail"] = msg_best

        promoted_best = False
        promote_msg = "未触发自动替换开关"
        if args.auto_promote_best and ok_best and gate_best["promote"]:
            promoted_best, promote_msg = promote_candidate(
                gate_best, model_a=args.cand, best_path=args.best
            )
        gate_best["best_pt_updated"] = promoted_best
        gate_best["best_pt_message"] = promote_msg
        print(
            f"  [V5.0 vs best.pt 总结] {gate_best['totals']} | score={gate_best['score_rate']*100:.2f}% "
            f"| Wilson={gate_best['score_rate_wilson']} | SPRT={gate_best['sprt']['decision']} "
            f"| strict_pass={ok_best} | {promote_msg}",
            flush=True,
        )
        report["scale4b_vs_best_480g"] = gate_best

    report["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[Stage A+B 权威验收完成] 耗时 {report['total_elapsed_sec']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
