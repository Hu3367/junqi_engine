"""阶段 C 全自动推进管线：V5.0 Gumbel 联盟自博弈强化学习 (V5.1) + SWA 择优 + NNUE v4 双向反哺蒸馏。

阶段归属：P2 / P3 / P4（从最强指针+记牌蒸馏底座 v5_0_distill.pt 演进至 v5_1_62ch_rl.pt 与 nnue_v4_v5co.jnnue）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P3 / §7

核心特性：
1. 跨代强手联盟池预注入：在 RL 第 1 轮前即将 `v4_2`、`v4_3`、`v3_2` 注入 `pool/`，打破自博弈初期同质内卷；
2. 12 轮 Gumbel Stochastic MCTS + 焦点深算 (`sims=56->96`) + 全 7 轨微战区破和采样 + 4,708 题反事实错题重锚 (`mix=0.22`)；
3. SWA 随机权重平均融合候选生成与多标尺无泄漏选型（严格使用 `p1_val` + `JBS-L1` + `JBS-v2 Hard` + `JBS-L2 32g` 择优，`p1_test` 仅作健康度硬准入否决，绝不参与超参调优！）；
4. 双向反哺 QAT-STE 蒸馏：联合新产 `p2_teacher_v6_62ch/train` (44k) + `blunder_bank_w3` + `v5_1_62ch_rl.pt` 蒸馏产出 `models/nnue_v4_v5co.jnnue`。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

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
from junqi.train_rl import run_training, value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays, train_value_head_only
from scripts.run_spiral_wave import _live_eval_nnue_file
from scripts.train_nnue import train_nnue_pipeline

PROTECTED_MODELS = {
    os.path.abspath("models/best.pt"),
    os.path.abspath("models/v3_2_62ch_breakout_best.pt"),
    os.path.abspath("models/v4_0_62ch_rail_attn.pt"),
    os.path.abspath("models/v4_1_62ch_rail_attn.pt"),
    os.path.abspath("models/v4_2_62ch_rail_attn.pt"),
    os.path.abspath("models/nnue_v1.jnnue"),
    os.path.abspath("models/nnue_v2.jnnue"),
}


def _assert_safe_out(path: str) -> None:
    if os.path.abspath(path) in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁直接覆写受保护基线 {path}")


def _build_swa_candidate(paths: List[str], out_path: str, p1_train: dict, p1_val: dict, device: str) -> str:
    valid = [p for p in paths if os.path.isfile(p)]
    if len(valid) < 2:
        return valid[0]
    base_net = JunqiNet.load_from_file(valid[-1], device=device)
    avg_sd = copy.deepcopy(base_net.state_dict())
    for k in avg_sd:
        if avg_sd[k].is_floating_point():
            avg_sd[k].zero_()

    nets = [JunqiNet.load_from_file(p, device=device) for p in valid]
    w = 1.0 / len(nets)
    for n in nets:
        sd = n.state_dict()
        for k in avg_sd:
            if avg_sd[k].is_floating_point():
                avg_sd[k].add_(sd[k], alpha=w)
            else:
                avg_sd[k].copy_(sd[k])

    base_net.load_state_dict(avg_sd)
    # 轻量校准一次 Value 头确保平均后标定不漂移（严格仅用 p1_train / p1_val，keep_init_if_better=True）
    train_value_head_only(
        base_net,
        p1_train,
        p1_val,
        epochs=3,
        lr=8e-5,
        weight_decay=3e-3,
        mse_weight=0.25,
        batch_size=256,
        seed=20261128,
        device=device,
        patience=2,
        tag="[SWA-ValueCal]",
        verbose=True,
        freeze_scalar_skip=True,
        keep_init_if_better=True,
        spatial_l2_weight=0.45,
        label_smoothing=0.06,
    )
    base_net.save(out_path)
    return out_path


def _eval_candidate_selection(
    model_path: str,
    p1_val: dict,
    p1_test: dict,
    l1_pzs,
    l1_omap,
    v2_pzs,
    v2_omap,
    device: str,
) -> Dict[str, Any]:
    net = JunqiNet.load_from_file(model_path, device=device)
    vh_val = evaluate_value_health(net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
    vh_test = evaluate_value_health(net, p1_test["x"], p1_test["y"], p1_test["v"], device=device)
    test_ok, test_msg = value_acceptance(vh_test)
    # 加强准入硬线：要求 p1_test AUC >= 0.780 且 BalAcc >= 0.450 且 MAE < 0.550
    strict_healthy = bool(test_ok and float(vh_test.get("auc") or 0.0) >= 0.780)

    ag_pol = make_jbs_agent("nn_policy", model_path=model_path, device=device, seed=2026)
    ag_gum = make_jbs_agent("gumbel_mcts_48", model_path=model_path, device=device, seed=2026)
    r_l1_pol = evaluate_jbs_l1(ag_pol, puzzles=l1_pzs, oracle_map=l1_omap)
    r_l1_gum = evaluate_jbs_l1(ag_gum, puzzles=l1_pzs, oracle_map=l1_omap)
    r_v2_pol = evaluate_jbs_v2_hard(ag_pol, puzzles=v2_pzs, oracle_map=v2_omap)
    r_v2_gum = evaluate_jbs_v2_hard(ag_gum, puzzles=v2_pzs, oracle_map=v2_omap)

    l2_32g = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        model_a=model_path,
        boards_per_track=4,
        time_limit_ms=240,
        device=device,
        seed=20261127,
    )

    # 选型综合分严格由 p1_val + JBS-L1/v2 + JBS-L2 决定（绝不使用 p1_test 分数排序！）
    comp = (
        r_v2_gum["overall_score_100"] * 0.45
        + r_v2_pol["overall_score_100"] * 0.25
        + r_l1_gum["overall_score_100"] * 0.20
        + r_l1_pol["overall_score_100"] * 0.15
        + float(l2_32g["score_rate_a"]) * 50.0
        + float(vh_val["balanced_acc"]) * 25.0
        + float(vh_val.get("auc") or 0.0) * 20.0
    )
    return {
        "model_path": model_path,
        "strict_healthy": strict_healthy,
        "test_accept_detail": test_msg,
        "p1_val": {
            "balanced_acc": round(float(vh_val["balanced_acc"]), 4),
            "auc": round(float(vh_val.get("auc") or 0.0), 4),
            "mae": round(float(vh_val["mae"]), 4),
        },
        "p1_test": {
            "balanced_acc": round(float(vh_test["balanced_acc"]), 4),
            "auc": round(float(vh_test.get("auc") or 0.0), 4),
            "mae": round(float(vh_test["mae"]), 4),
            "collapse": bool(vh_test["collapse_warning"]),
        },
        "jbs_l1_bare": r_l1_pol["overall_score_100"],
        "jbs_l1_gumbel48": r_l1_gum["overall_score_100"],
        "jbs_v2_bare": r_v2_pol["overall_score_100"],
        "jbs_v2_gumbel48": r_v2_gum["overall_score_100"],
        "jbs_v2_gumbel48_blunder": r_v2_gum["blunder_rate"],
        "jbs_l2_32g_score": l2_32g["score_rate_a"],
        "selection_score": round(comp, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="models/v5_0_distill.pt")
    parser.add_argument("--rl-dir", default="models/rl_stage_c_v5_1")
    parser.add_argument("--out-v5", default="models/v5_1_62ch_rl.pt")
    parser.add_argument("--out-nnue", default="models/nnue_v4_v5co.jnnue")
    parser.add_argument("--prev-nnue", default="models/nnue_v2.jnnue")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--games-per-epoch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", default="reports/stage_c_v5_1_rl_nnue.json")
    args = parser.parse_args()

    _assert_safe_out(args.out_v5)
    _assert_safe_out(args.out_nnue)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    # ---------------- Phase C1: 预注入历史冠军联盟池 + 12 轮 Gumbel RL ----------------
    pool_dir = os.path.join(args.rl_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)
    rl_local_best = os.path.join(args.rl_dir, "best.pt")
    if not os.path.isfile(rl_local_best):
        shutil.copy2(args.base, rl_local_best)

    league_seeds = [
        ("models/v3_2_62ch_breakout_best.pt", "pool_01_v3_2.pt"),
        ("models/v4_2_62ch_rail_attn.pt", "pool_02_v4_2.pt"),
        ("models/v4_3_62ch_rail_attn.pt", "pool_03_v4_3.pt"),
    ]
    for src_p, dst_name in league_seeds:
        if os.path.isfile(src_p):
            dst_p = os.path.join(pool_dir, dst_name)
            if not os.path.isfile(dst_p):
                shutil.copy2(src_p, dst_p)

    rl_final_path = os.path.join(args.rl_dir, "v5_1_rl_final.pt")
    if os.path.isfile(rl_final_path):
        print(f"[Stage-C] 检测到已完成 RL 终态权重 {rl_final_path}，直接进入多候选比选。", flush=True)
    else:
        print(
            f"[Stage-C | Step 1] 启动 V5.0->V5.1 Gumbel 联盟自博弈强化学习 "
            f"(epochs={args.epochs}, games/ep={args.games_per_epoch}, sims=56->96, workers={args.workers}) ...",
            flush=True,
        )
        rl_net = run_training(
            epochs=args.epochs,
            games_per_epoch=args.games_per_epoch,
            sims=56,
            eval_games=6,
            ref_games=0,
            workers=args.workers,
            curriculum_prob=0.15,
            midgame_prob=0.15,
            micro_prob=0.50,
            batch_size=128,
            lr=3.2e-5,
            buffer_size=180_000,
            out_dir=args.rl_dir,
            seed=2026510,
            device=device,
            fresh=not os.path.isfile(os.path.join(args.rl_dir, "candidate_latest.pt")),
            resign_enabled=False,
            reanchor_enabled=True,
            anchor_p1_ratio=0.40,
            pool_weights="adaptive",
            opp_preset="diverse",
            inloop_gate_promote=True,
            buffer_save_every=-1,
            lr_schedule="cosine",
            base=args.base,
            mcts_batch_size=8,
            gpu_selfplay=True,
            policy_kl_weight=0.25,
            gate_sims=32,
            circuit_breaker=True,
            contempt=0.18,
            focal_sims=96,
            focal_prob=0.28,
            draw_policy_max_quiet=20,
            asym_prob=0.28,
            early_dead_draw=True,
            use_gumbel=True,
            blunder_anchor_npz="datasets/blunder_bank_w3_apk_clock_62ch/train.npz",
            blunder_policy_mix=0.22,
        )
        rl_net.save(rl_final_path)
        del rl_net
        torch.cuda.empty_cache()

    # ---------------- Phase C1.5: SWA 融合与多候选择优 ----------------
    p1_train = load_p1_arrays("datasets/p1_v6_62ch", "train")
    p1_val = load_p1_arrays("datasets/p1_v6_62ch", "val")
    p1_test = load_p1_arrays("datasets/p1_v6_62ch", "test")

    swa_path = os.path.join(args.rl_dir, "v5_1_rl_swa.pt")
    swa_srcs = [args.base, rl_local_best, rl_final_path]
    _build_swa_candidate(swa_srcs, swa_path, p1_train, p1_val, device)

    l1_pzs = build_jbs_l1_puzzles()
    l1_omap = _compute_oracle_scores(l1_pzs)
    v2_pzs = build_jbs_v2_hard_puzzles()
    v2_omap = compute_jbs_v2_oracle_scores(v2_pzs, oracle_depth=6, oracle_ms=200)

    cands = []
    for cp in (args.base, rl_local_best, rl_final_path, swa_path):
        if os.path.isfile(cp) and all(os.path.abspath(cp) != os.path.abspath(x) for x in cands):
            cands.append(cp)

    eval_rows = []
    for cp in cands:
        row = _eval_candidate_selection(cp, p1_val, p1_test, l1_pzs, l1_omap, v2_pzs, v2_omap, device)
        eval_rows.append(row)
        print(
            f"[Stage-C 选型] {os.path.basename(cp):24s} | healthy={row['strict_healthy']} | "
            f"p1_test={row['p1_test']} | L1(pol={row['jbs_l1_bare']}, gum={row['jbs_l1_gumbel48']}) | "
            f"V2(pol={row['jbs_v2_bare']}, gum={row['jbs_v2_gumbel48']}, blun={row['jbs_v2_gumbel48_blunder']}) | "
            f"L2_32g={row['jbs_l2_32g_score']*100:.1f}% | score={row['selection_score']}",
            flush=True,
        )

    # 优先在 RL 新产物中选择健康最高分（若全部 RL 候选均健康过线）
    rl_only_healthy = [r for r in eval_rows if r["strict_healthy"] and os.path.abspath(r["model_path"]) != os.path.abspath(args.base)]
    all_healthy = [r for r in eval_rows if r["strict_healthy"]]
    chosen = max(all_healthy or eval_rows, key=lambda r: r["selection_score"])
    # 若最佳 RL 候选与 base 分差极近 (<= 0.5) 且具备实战树搜索经验，优先选 RL/SWA 候选以释放 MCTS 对弈增益
    if rl_only_healthy:
        best_rl = max(rl_only_healthy, key=lambda r: r["selection_score"])
        if best_rl["selection_score"] >= chosen["selection_score"] - 0.8:
            chosen = best_rl

    shutil.copy2(chosen["model_path"], args.out_v5)
    print(f"[Stage-C | Step 1 完成] 胜出模型已导出 -> {args.out_v5} (源自 {chosen['model_path']})", flush=True)

    # ---------------- Phase C2: 双向反哺 QAT-STE 蒸馏产出 nnue_v4_v5co.jnnue ----------------
    print(f"\n[Stage-C | Step 2] 启动 NNUE v4 QAT-STE 双向反哺蒸馏 (教师={args.out_v5}) -> {args.out_nnue}", flush=True)
    extra_npzs = [
        p for p in (
            "datasets/p2_teacher_v6_62ch/train.npz",
            "datasets/blunder_bank_w3_apk_clock_62ch/train.npz",
            "datasets/blunder_bank_w2_62ch/train.npz",
        )
        if os.path.isfile(p)
    ]
    nnue_rep_path = "reports/nnue_v4_v5co_train.json"
    train_nnue_pipeline(
        out_path=args.out_nnue,
        v4_teacher_path=args.out_v5,
        report_path=nnue_rep_path,
        extra_teacher_npzs=extra_npzs,
        epochs=20,
        batch_size=512,
        lr=2.2e-3,
        seed=202655,
    )

    live_v4 = _live_eval_nnue_file(args.out_nnue)
    live_v2 = _live_eval_nnue_file(args.prev_nnue) if os.path.isfile(args.prev_nnue) else {}
    print(f"[Stage-C | NNUE 对比] 新版 {args.out_nnue}: {live_v4} | 现役 {args.prev_nnue}: {live_v2}", flush=True)

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "candidates_evaluated": eval_rows,
        "selected_v5_1": chosen,
        "out_v5_path": args.out_v5,
        "out_nnue_path": args.out_nnue,
        "nnue_v4_metrics": live_v4,
        "nnue_v2_metrics": live_v2,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Stage-C RL+NNUE 圆满收官] 总耗时 {summary['elapsed_sec']:.1f}s -> {args.report}", flush=True)


if __name__ == "__main__":
    main()
