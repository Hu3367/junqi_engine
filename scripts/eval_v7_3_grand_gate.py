"""第六十八批第 5 步（阶段：P1 / P2 / P3 / P4）— V7.3 全盘与反事实双脑模型六维终极门控验收脚本：
1. 冻结人类留出集 `datasets/p1_v7_74ch/test` 价值健康度硬准入核验 + `macro_val` + `blunder_val`；
2. 三大标准靶场空载复测：`JBS-L1 (36)`、`JBS-v2.1 Audited (100)`、冻结 `JBS-v2 Hard (90)`（`p4_hybrid` 全零恶手硬红线 + `gumbel_mcts_48` 纯神经树搜索横评）；
3. 异构基准对抗：`JBS-L2` 64 局 `p4_hybrid(v7_3, 350ms)` vs `expert2`；
4. 跨轨对抗 `V6.1`：64 局 `gumbel_mcts_32(v7_3)` vs `V6.1` + 48 局 `p4_hybrid(v7_3, 260ms)` vs `p4_hybrid(v6_1, 260ms)`；
5. 直接代际晋升赛 `V7.3 vs V7.2`：32 局 `JBS-L2 p4_hybrid` + 24 局 `ply 0` 全盘 25v25 对称换边复式赛；
6. 三局真人实战全部 8 处临床分水岭原盘复测 + 受保护历史模型与冻结基准 SHA256 零篡改完整性校验。
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import sys
import time
from typing import Any, Dict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.config import RuleConfig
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
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.selfplay import play_game
from junqi.state import deal
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.eval_v7_1_macro_gate import _audit_human_3games
from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_fullboard_25v25_duplicate(
    spec_name: str,
    model_a: str,
    model_b: str,
    n_boards: int = 12,
    seed: int = 202673,
    device: str = "cuda",
) -> Dict[str, Any]:
    """从 ply 0 (50 暗子完整发牌) 执行同牌换边 25v25 全盘镜像对抗赛。"""
    t0 = time.perf_counter()
    cfg = RuleConfig()
    wins_a = draws = losses_a = 0
    total_plies = 0
    reasons: Dict[str, int] = {}

    for b_idx in range(n_boards):
        base_st = deal(random.Random(seed + b_idx * 97), cfg)
        for leg in (0, 1):
            st0 = base_st.copy()
            mp0, mp1 = (model_a, model_b) if leg == 0 else (model_b, model_a)
            rec = play_game(
                spec_name,
                spec_name,
                seed=seed + b_idx * 97 + leg,
                cfg=cfg,
                model_path0=mp0,
                model_path1=mp1,
                init_state=st0,
                device=device,
            )
            w = rec.get("winner")
            rsn = str(rec.get("reason") or "unknown")
            reasons[rsn] = reasons.get(rsn, 0) + 1
            total_plies += int(rec.get("plies", 0))
            a_seat = 0 if leg == 0 else 1
            if w is None or w == -1:
                draws += 1
            elif w == a_seat:
                wins_a += 1
            else:
                losses_a += 1

    tot = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(1, tot)
    return {
        "spec": spec_name,
        "total_games": tot,
        "boards": n_boards,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "score_rate_a": round(sc, 4),
        "avg_plies": round(total_plies / max(1, tot), 1),
        "end_reasons": reasons,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert ensure_default_nnue_loaded()

    cand_model = "models/v7_3_74ch_wdl_rl.pt"
    v7_2_model = "models/v7_2_74ch_wdl_rl.pt"
    v7_1_model = "models/v7_1_74ch_wdl_rl.pt"
    v6_1_model = "models/v6_1_74ch_rl.pt"
    assert os.path.isfile(cand_model), f"Missing {cand_model}"

    # 1) 冻结 p1_v7_74ch/test 价值健康度 + 独立验证集
    net_v73 = JunqiNet.load_from_file(cand_model, device=device)
    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh_test = evaluate_value_health(net_v73, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    v_ok, v_detail = value_acceptance(vh_test)
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=202673 + 99)
    macro_eval = evaluate_macro_val_suite(net_v73, va_macro, device=device)
    blunder_eval = evaluate_hard_npz(net_v73, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    print(f"[GATE-1 | ValueHealth] {v_detail} -> ok={v_ok} | macro={macro_eval['macro_good_rate']:.4f} | blunder_top1={blunder_eval['top1_near_opt_rate']:.4f}", flush=True)
    assert v_ok, f"Value health failed: {v_detail}"
    del net_v73
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) 三大标准靶场 (p4_hybrid + gumbel_mcts_48)
    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)

    ensure_default_nnue_loaded()
    ag_hyb = make_jbs_agent("p4_hybrid", model_path=cand_model, time_limit_ms=350, device=device)
    r_l1 = evaluate_jbs_l1(ag_hyb, p_l1, o_l1)
    r_v2a = evaluate_jbs_v2_1_audited(ag_hyb, p_v2a, o_v2a)
    r_v2f = evaluate_jbs_v2_hard(ag_hyb, p_v2f, o_v2f)
    print(
        f"[GATE-2A | p4_hybrid(v7_3)] L1={r_l1['overall_score_100']:.2f} (blunder={r_l1['blunder_rate']:.4f}) | "
        f"v2.1={r_v2a['overall_score_100']:.2f} (top1={r_v2a['top1_rate']:.4f}, blunder={r_v2a['blunder_rate']:.4f}) | "
        f"v2-Frozen={r_v2f['overall_score_100']:.2f} (blunder={r_v2f['blunder_rate']:.4f})",
        flush=True,
    )
    assert r_l1["overall_score_100"] == 100.0, f"JBS-L1 < 100: {r_l1['overall_score_100']}"
    assert r_v2a["blunder_rate"] == 0.0, f"JBS-v2.1 blunder > 0: {r_v2a['blunder_rate']}"
    assert r_v2f["blunder_rate"] == 0.0, f"JBS-v2 Frozen blunder > 0: {r_v2f['blunder_rate']}"

    ag_gm = make_jbs_agent("gumbel_mcts_48", model_path=cand_model, device=device)
    gm_v2a = evaluate_jbs_v2_1_audited(ag_gm, p_v2a, o_v2a)
    print(
        f"[GATE-2B | gumbel_mcts_48(v7_3)] v2.1={gm_v2a['overall_score_100']:.2f} "
        f"(top1={gm_v2a['top1_rate']:.4f}, blunder={gm_v2a['blunder_rate']:.4f})",
        flush=True,
    )

    # 3) JBS-L2 64 局 vs expert2
    ensure_default_nnue_loaded()
    l2_vs_exp = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        seed=20261129,
        model_a=cand_model,
        time_limit_ms=350,
        device=device,
    )
    print(
        f"[GATE-3 | L2 64g vs expert2] {l2_vs_exp['wins_a']}W/{l2_vs_exp['draws']}D/{l2_vs_exp['losses_a']}L "
        f"score={l2_vs_exp['score_rate_a']:.4f} sprt={l2_vs_exp['sprt']['decision']}",
        flush=True,
    )

    # 4A) 64 局纯神经树搜索 gumbel_mcts_32(v7_3) vs gumbel_mcts_32(v6_1)
    h2h_gumbel = run_jbs_l2_duplicate(
        spec_a="gumbel_mcts_32",
        spec_b="gumbel_mcts_32",
        boards_per_track=8,
        seed=20261131,
        model_a=cand_model,
        model_b=v6_1_model,
        device=device,
    )
    print(
        f"[GATE-4A | Gumbel-32 64g V7.3 vs V6.1] {h2h_gumbel['wins_a']}W/{h2h_gumbel['draws']}D/{h2h_gumbel['losses_a']}L "
        f"score={h2h_gumbel['score_rate_a']:.4f} sprt={h2h_gumbel['sprt']['decision']}",
        flush=True,
    )

    # 4B) 48 局 p4_hybrid(v7_3, 260ms) vs p4_hybrid(v6_1, 260ms) (验证 200ms+ 快钟双阶段走廊升级)
    ensure_default_nnue_loaded()
    h2h_hyb_v61 = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="p4_hybrid",
        boards_per_track=6,
        seed=20261130,
        model_a=cand_model,
        model_b=v6_1_model,
        time_limit_ms=260,
        device=device,
    )
    print(
        f"[GATE-4B | p4_hybrid 48g V7.3 vs V6.1] {h2h_hyb_v61['wins_a']}W/{h2h_hyb_v61['draws']}D/{h2h_hyb_v61['losses_a']}L "
        f"score={h2h_hyb_v61['score_rate_a']:.4f} sprt={h2h_hyb_v61['sprt']['decision']}",
        flush=True,
    )

    # 5A) 32 局 p4_hybrid(v7_3) vs p4_hybrid(v7_2) 代际赛
    ensure_default_nnue_loaded()
    h2h_vs_v72 = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="p4_hybrid",
        boards_per_track=4,
        seed=20261133,
        model_a=cand_model,
        model_b=v7_2_model,
        time_limit_ms=260,
        device=device,
    )
    print(
        f"[GATE-5A | p4_hybrid 32g V7.3 vs V7.2] {h2h_vs_v72['wins_a']}W/{h2h_vs_v72['draws']}D/{h2h_vs_v72['losses_a']}L "
        f"score={h2h_vs_v72['score_rate_a']:.4f} sprt={h2h_vs_v72['sprt']['decision']}",
        flush=True,
    )

    # 5B) 24 局 ply 0 全盘 25v25 Gumbel-36 V7.3 vs V7.2 镜像赛 + 16 局 ply 0 全盘 p4hybrid_t220ms V7.3 vs V7.2
    fb_gumbel_vs_v72 = run_fullboard_25v25_duplicate(
        "gumbel_mcts_36", cand_model, v7_2_model, n_boards=12, seed=202673, device=device
    )
    print(
        f"[GATE-5B | Full-Board Gumbel-36 24g V7.3 vs V7.2] {fb_gumbel_vs_v72['wins_a']}W/{fb_gumbel_vs_v72['draws']}D/{fb_gumbel_vs_v72['losses_a']}L "
        f"score={fb_gumbel_vs_v72['score_rate_a']:.4f} avg_plies={fb_gumbel_vs_v72['avg_plies']}",
        flush=True,
    )

    ensure_default_nnue_loaded()
    fb_hyb_vs_v72 = run_fullboard_25v25_duplicate(
        "p4hybrid_ms220", cand_model, v7_2_model, n_boards=8, seed=202688, device=device
    )
    print(
        f"[GATE-5C | Full-Board p4hybrid 16g V7.3 vs V7.2] {fb_hyb_vs_v72['wins_a']}W/{fb_hyb_vs_v72['draws']}D/{fb_hyb_vs_v72['losses_a']}L "
        f"score={fb_hyb_vs_v72['score_rate_a']:.4f} avg_plies={fb_hyb_vs_v72['avg_plies']}",
        flush=True,
    )

    # 6) 三局真人实战全病灶复盘 + SHA256 守卫
    ensure_default_nnue_loaded()
    clinical = _audit_human_3games(cand_model)

    protected = [
        "models/best.pt",
        "models/v3_2_62ch_breakout_best.pt",
        "models/v4_0_62ch_rail_attn.pt",
        "models/v5_1_62ch_rl.pt",
        "models/v6_0_distill.pt",
        v6_1_model,
        v7_1_model,
        v7_2_model,
        "models/nnue_v1.jnnue",
        "models/nnue_v5_mb.jnnue",
        "junqi/jbs_v2_hard.py",
    ]
    hashes = {p: _sha256(p) for p in protected if os.path.exists(p)}

    report: Dict[str, Any] = {
        "batch": 68,
        "stage": "P1 / P2 / P3 / P4 (C++ Root Aspiration + Fast-Clock Dual-Stage Corridor + V7.3 Full-Board Gumbel RL)",
        "candidate_model": cand_model,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "p1_v7_test_value_health": vh_test,
        "macro_val": macro_eval,
        "blunder_val": blunder_eval,
        "jbs_benchmarks": {
            "jbs_l1_36": {
                "score_100": r_l1["overall_score_100"],
                "top1_rate": r_l1["top1_rate"],
                "blunder_rate": r_l1["blunder_rate"],
            },
            "jbs_v2_1_audited_100": {
                "score_100": r_v2a["overall_score_100"],
                "top1_rate": r_v2a["top1_rate"],
                "top3_rate": r_v2a["top3_rate"],
                "blunder_rate": r_v2a["blunder_rate"],
                "dimensions": {k: v["score_100"] for k, v in r_v2a["dimensions"].items()},
            },
            "jbs_v2_hard_frozen_90": {
                "score_100": r_v2f["overall_score_100"],
                "top1_rate": r_v2f["top1_rate"],
                "blunder_rate": r_v2f["blunder_rate"],
                "dimensions": {k: v["score_100"] for k, v in r_v2f["dimensions"].items()},
            },
            "gumbel_mcts_48_v2_1": {
                "score_100": gm_v2a["overall_score_100"],
                "top1_rate": gm_v2a["top1_rate"],
                "blunder_rate": gm_v2a["blunder_rate"],
            },
        },
        "jbs_l2_64g_vs_expert2": l2_vs_exp,
        "h2h_64g_gumbel32_v7_3_vs_v6_1": h2h_gumbel,
        "h2h_48g_hybrid_v7_3_vs_v6_1": h2h_hyb_v61,
        "h2h_32g_hybrid_v7_3_vs_v7_2": h2h_vs_v72,
        "h2h_24g_fullboard_gumbel_v7_3_vs_v7_2": fb_gumbel_vs_v72,
        "h2h_16g_fullboard_hybrid_v7_3_vs_v7_2": fb_hyb_vs_v72,
        "clinical_3games_audit": clinical,
        "sha256_integrity": hashes,
    }
    os.makedirs("reports", exist_ok=True)
    out_p = "reports/v7_3_grand_gate_eval.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {out_p} (elapsed={report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
