"""阶段 D（P3 / P4）全自动推进管线：V6.0 (`74ch`) 战术校准 Gumbel 联赛自博弈强化学习 (`V6.1`) + 多轨迹 SWA 无泄漏择优。

遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P3 / §7

核心特性：
1. 纯公共态反事实错题 + 异构分歧难例 `74ch` 联合重锚池（`blunder_bank_w3` 无损升级至 `74ch` + `disagreement_v6_74ch/train` 2× 加权，合计 `5,831` 条严隔离训练锚点，`ch35 == 0.0`）；
2. 跨代强手联盟池预注入（`v3_2`、`v4_2`、双权重 `v5_1_62ch_rl` + `v6_0_distill` + 中程 `traj_ep06` 自演化快照），通过 `GPUInferenceServer` 按槽位独立输入通道 (`74ch` / `62ch`) 零开销混批服务；
3. 12 轮 Gumbel Stochastic MCTS + 焦点深算 (`sims=56->96`) + 纯公共态 C++ 3-ply `QSearch` 叶节点战术价值与反击先验校准 (`tactical_leaf_qsearch=True`)；
4. 余弦尾段轨迹 SWA (`ep06+ep08+ep10+ep12`) 与底座锚定 SWA 候选生成，严格仅凭 `p1_val` + `disagree_val` + `JBS-L1` + `JBS-v2 Hard` + `JBS-L2 32g` 择优（`p1_test` 仅作健康度二值硬准入否决，绝不参与排序！）。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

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
from junqi.v6_tactical_planes import upgrade_62ch_to_74ch_np

PROTECTED_MODELS = {
    os.path.abspath("models/best.pt"),
    os.path.abspath("models/v3_2_62ch_breakout_best.pt"),
    os.path.abspath("models/v4_0_62ch_rail_attn.pt"),
    os.path.abspath("models/v4_1_62ch_rail_attn.pt"),
    os.path.abspath("models/v4_2_62ch_rail_attn.pt"),
    os.path.abspath("models/v5_0_distill.pt"),
    os.path.abspath("models/v5_1_62ch_rl.pt"),
    os.path.abspath("models/v6_0_distill.pt"),
    os.path.abspath("models/nnue_v1.jnnue"),
    os.path.abspath("models/nnue_v2.jnnue"),
    os.path.abspath("models/nnue_v4_v5co.jnnue"),
    os.path.abspath("models/nnue_v5_mb.jnnue"),
}


def _assert_safe_out(path: str) -> None:
    if os.path.abspath(path) in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁直接覆写受保护基线 {path}")


def _pad_cols_2d(arr: np.ndarray, target_cols: int, pad_val: float | int) -> np.ndarray:
    cur = arr.shape[1]
    if cur == target_cols:
        return arr
    if cur > target_cols:
        return arr[:, :target_cols]
    out = np.full((arr.shape[0], target_cols), pad_val, dtype=arr.dtype)
    out[:, :cur] = arr
    return out


def build_merged_v6_blunder_anchor(
    w3_train_npz: str,
    disagree_train_npz: str,
    out_npz: str,
    disagree_repeat: int = 2,
) -> Dict[str, Any]:
    """合并 W3 反事实错题库 (`62ch->74ch`) 与 Stage C 分歧难例训练集 (`74ch`)，严禁混入任何 val/test 样本。"""
    if os.path.isfile(out_npz):
        with np.load(out_npz) as d:
            st = d["states"]
            assert st.shape[1] == 74 and float(np.abs(st[:, 35]).max()) == 0.0
            return {"path": out_npz, "total_rows": int(len(st)), "cached": True}

    with np.load(w3_train_npz) as d1:
        s1_62 = d1["states"].astype(np.float32)
        assert float(np.abs(s1_62[:, 35]).max()) == 0.0, "w3_train ch35 != 0"
        s1 = upgrade_62ch_to_74ch_np(s1_62)
        m1 = d1["masks"].astype(bool)
        idx1 = d1["teacher_act_indices"].astype(np.int32)
        sc1 = d1["teacher_act_scores"].astype(np.float32)

    with np.load(disagree_train_npz) as d2:
        s2 = d2["states"].astype(np.float32)
        assert s2.shape[1] == 74 and float(np.abs(s2[:, 35]).max()) == 0.0, "disagree_train 非合法 74ch 纯公共态"
        m2 = d2["masks"].astype(bool)
        idx2 = d2["teacher_act_indices"].astype(np.int32)
        sc2 = d2["teacher_act_scores"].astype(np.float32)

    max_k = max(int(idx1.shape[1]), int(idx2.shape[1]))
    idx1_p = _pad_cols_2d(idx1, max_k, -1)
    sc1_p = _pad_cols_2d(sc1, max_k, -1e9)
    idx2_p = _pad_cols_2d(idx2, max_k, -1)
    sc2_p = _pad_cols_2d(sc2, max_k, -1e9)

    rep = max(1, int(disagree_repeat))
    states = np.concatenate([s1] + [s2] * rep, axis=0)
    masks = np.concatenate([m1] + [m2] * rep, axis=0)
    t_idx = np.concatenate([idx1_p] + [idx2_p] * rep, axis=0)
    t_sc = np.concatenate([sc1_p] + [sc2_p] * rep, axis=0)

    assert float(np.abs(states[:, 35]).max()) == 0.0
    os.makedirs(os.path.dirname(out_npz) or ".", exist_ok=True)
    np.savez_compressed(
        out_npz,
        states=states,
        masks=masks,
        teacher_act_indices=t_idx,
        teacher_act_scores=t_sc,
    )
    return {
        "path": out_npz,
        "w3_rows": int(len(s1)),
        "disagree_rows": int(len(s2)),
        "disagree_repeat": rep,
        "total_rows": int(len(states)),
        "cached": False,
    }


def _eval_disagreement_val_blunder(net: JunqiNet, npz_path: str, device: str) -> Dict[str, float]:
    """在留出分歧难例验证集 `disagreement_v6_74ch/val.npz` 上评估 0-ply Top-1 与昏招率（用于选型监控防遗忘）。"""
    if not os.path.isfile(npz_path):
        return {"top1_acc": 0.0, "blunder_rate": 0.0}
    with np.load(npz_path) as d:
        xs = d["states"].astype(np.float32)
        mks = d["masks"].astype(bool)
        t_idx = d["teacher_act_indices"].astype(np.int64)
        t_sc = d["teacher_act_scores"].astype(np.float32)

    net.eval()
    top1_hits = 0
    blunders = 0
    total = len(xs)
    bs = 128
    with torch.no_grad():
        for i in range(0, total, bs):
            xb = torch.from_numpy(xs[i : i + bs]).to(device)
            mb = torch.from_numpy(mks[i : i + bs]).to(device)
            logits, _ = net(xb, legal_mask=mb)
            preds = logits.argmax(dim=-1).cpu().numpy()
            for j, pred_a in enumerate(preds):
                row_i = i + j
                valid = t_idx[row_i] >= 0
                ia = t_idx[row_i][valid]
                sa = t_sc[row_i][valid]
                if len(ia) == 0:
                    continue
                best_s = float(sa.max())
                best_set = set(int(ia[k]) for k in range(len(ia)) if sa[k] >= best_s - 1.0)
                if int(pred_a) in best_set:
                    top1_hits += 1
                match = np.where(ia == int(pred_a))[0]
                pred_s = float(sa[int(match[0])]) if len(match) > 0 else float(sa.min())
                if best_s - pred_s >= 25.0:
                    blunders += 1
    return {
        "top1_acc": round(top1_hits / max(1, total), 4),
        "blunder_rate": round(blunders / max(1, total), 4),
    }


def _build_swa_candidate(
    paths: Sequence[str],
    out_path: str,
    p1_train_74: dict,
    p1_val_74: dict,
    device: str,
    weights: Optional[Sequence[float]] = None,
) -> str:
    valid_pairs = []
    if weights is None:
        valid = [p for p in paths if os.path.isfile(p)]
        if len(valid) < 2:
            return valid[0]
        valid_pairs = [(p, 1.0 / len(valid)) for p in valid]
    else:
        raw = [(p, float(w)) for p, w in zip(paths, weights) if os.path.isfile(p) and float(w) > 0.0]
        if len(raw) < 2:
            return raw[0][0]
        sw = sum(w for _, w in raw)
        valid_pairs = [(p, w / sw) for p, w in raw]

    base_net = JunqiNet.load_from_file(valid_pairs[-1][0], device=device)
    avg_sd = copy.deepcopy(base_net.state_dict())
    for k in avg_sd:
        if avg_sd[k].is_floating_point():
            avg_sd[k].zero_()

    for p, w in valid_pairs:
        n = JunqiNet.load_from_file(p, device=device)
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
        p1_train_74,
        p1_val_74,
        epochs=3,
        lr=7e-5,
        weight_decay=3e-3,
        mse_weight=0.25,
        batch_size=256,
        seed=20261129,
        device=device,
        patience=2,
        tag="[StageD-SWA-ValueCal]",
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
    p1_val_74: dict,
    p1_test_74: dict,
    disagree_val_npz: str,
    l1_pzs,
    l1_omap,
    v2_pzs,
    v2_omap,
    device: str,
) -> Dict[str, Any]:
    net = JunqiNet.load_from_file(model_path, device=device)
    vh_val = evaluate_value_health(net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
    vh_test = evaluate_value_health(net, p1_test_74["x"], p1_test_74["y"], p1_test_74["v"], device=device)
    test_ok, test_msg = value_acceptance(vh_test)
    strict_healthy = bool(test_ok and float(vh_test.get("auc") or 0.0) >= 0.780)
    dis_val = _eval_disagreement_val_blunder(net, disagree_val_npz, device=device)
    del net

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
        seed=20261129,
    )

    # 选型综合分严格由 p1_val + disagree_val + JBS-L1/v2 + JBS-L2 决定（绝不使用 p1_test 排序！）
    comp = (
        r_v2_gum["overall_score_100"] * 0.45
        + r_v2_pol["overall_score_100"] * 0.25
        + r_l1_gum["overall_score_100"] * 0.20
        + r_l1_pol["overall_score_100"] * 0.15
        + float(l2_32g["score_rate_a"]) * 45.0
        + (1.0 - float(dis_val["blunder_rate"])) * 15.0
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
        "disagree_val": dis_val,
        "jbs_l1_bare": r_l1_pol["overall_score_100"],
        "jbs_l1_gumbel48": r_l1_gum["overall_score_100"],
        "jbs_v2_bare": r_v2_pol["overall_score_100"],
        "jbs_v2_gumbel48": r_v2_gum["overall_score_100"],
        "jbs_v2_gumbel48_blunder": r_v2_gum["blunder_rate"],
        "jbs_l2_32g_score": l2_32g["score_rate_a"],
        "selection_score": round(comp, 3),
    }


def _upgrade_p1_dict_to_74ch(d: dict) -> dict:
    if d["x"].shape[1] == 74:
        return d
    return {"x": upgrade_62ch_to_74ch_np(d["x"]), "y": d["y"], "v": d["v"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="models/v6_0_distill.pt")
    parser.add_argument("--rl-dir", default="models/rl_stage_d_v6_1")
    parser.add_argument("--out-v6", default="models/v6_1_74ch_rl.pt")
    parser.add_argument("--merged-anchor", default="datasets/blunder_anchor_v6_merged_74ch/train.npz")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--games-per-epoch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", default="reports/stage_d_v6_1_rl_pipeline.json")
    args = parser.parse_args()

    _assert_safe_out(args.out_v6)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    # ---------------- Step D0: 构建 74ch 合并错题与分歧难例重锚池 ----------------
    anchor_meta = build_merged_v6_blunder_anchor(
        w3_train_npz="datasets/blunder_bank_w3_apk_clock_62ch/train.npz",
        disagree_train_npz="datasets/disagreement_v6_74ch/train.npz",
        out_npz=args.merged_anchor,
        disagree_repeat=2,
    )
    print(f"[Stage-D | Step 0] 74ch 合并策略重锚池就绪: {anchor_meta}", flush=True)

    # ---------------- Step D1: 预注入跨代强手联盟池 + 12 轮战术校准 Gumbel RL ----------------
    pool_dir = os.path.join(args.rl_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)
    rl_local_best = os.path.join(args.rl_dir, "best.pt")
    if not os.path.isfile(rl_local_best):
        shutil.copy2(args.base, rl_local_best)

    league_seeds = [
        ("models/v3_2_62ch_breakout_best.pt", "pool_01_v3_2.pt"),
        ("models/v4_2_62ch_rail_attn.pt", "pool_02_v4_2.pt"),
        ("models/v5_1_62ch_rl.pt", "pool_03_v5_1_a.pt"),
        ("models/v5_1_62ch_rl.pt", "pool_04_v5_1_b.pt"),
    ]
    for src_p, dst_name in league_seeds:
        if os.path.isfile(src_p):
            dst_p = os.path.join(pool_dir, dst_name)
            if not os.path.isfile(dst_p):
                shutil.copy2(src_p, dst_p)

    rl_final_path = os.path.join(args.rl_dir, "v6_1_rl_final.pt")
    if os.path.isfile(rl_final_path):
        print(f"[Stage-D] 检测到已完成 RL 终态权重 {rl_final_path}，直接进入多轨迹 SWA 比选。", flush=True)
    else:
        print(
            f"[Stage-D | Step 1] 启动 V6.0->V6.1 74ch 战术校准 Gumbel 联赛自博弈强化学习 "
            f"(epochs={args.epochs}, games/ep={args.games_per_epoch}, sims=56->96, workers={args.workers}) ...",
            flush=True,
        )
        rl_net = run_training(
            epochs=args.epochs,
            games_per_epoch=args.games_per_epoch,
            sims=56,
            eval_games=4,
            ref_games=0,
            workers=args.workers,
            curriculum_prob=0.20,
            midgame_prob=0.22,
            micro_prob=0.38,
            batch_size=128,
            lr=2.8e-5,
            buffer_size=180_000,
            out_dir=args.rl_dir,
            seed=2026610,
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
            policy_kl_weight=0.26,
            gate_sims=32,
            circuit_breaker=True,
            contempt=0.18,
            focal_sims=96,
            focal_prob=0.28,
            draw_policy_max_quiet=20,
            asym_prob=0.26,
            early_dead_draw=True,
            use_gumbel=True,
            blunder_anchor_npz=args.merged_anchor,
            blunder_policy_mix=0.24,
            tactical_leaf_qsearch=True,
            snapshot_every=2,
        )
        rl_net.save(rl_final_path)
        del rl_net
        torch.cuda.empty_cache()

    # ---------------- Step D2: 预升级 p1 (62ch->74ch) + 多轨迹 SWA 融合与无泄漏择优 ----------------
    print("\n[Stage-D | Step 2] 预升级 p1_train/val/test 至 74ch 并构建多轨迹 SWA 候选...", flush=True)
    p1_train_74 = _upgrade_p1_dict_to_74ch(load_p1_arrays("datasets/p1_v6_62ch", "train"))
    p1_val_74 = _upgrade_p1_dict_to_74ch(load_p1_arrays("datasets/p1_v6_62ch", "val"))
    p1_test_74 = _upgrade_p1_dict_to_74ch(load_p1_arrays("datasets/p1_v6_62ch", "test"))

    ep06 = os.path.join(args.rl_dir, "traj_ep06.pt")
    ep08 = os.path.join(args.rl_dir, "traj_ep08.pt")
    ep10 = os.path.join(args.rl_dir, "traj_ep10.pt")
    ep12 = os.path.join(args.rl_dir, "traj_ep12.pt")

    swa_traj_path = os.path.join(args.rl_dir, "v6_1_rl_swa_traj.pt")
    traj_srcs = [p for p in (ep06, ep08, ep10, ep12, rl_final_path) if os.path.isfile(p)]
    # 去重后对余弦退火后半段做等权轨迹 SWA
    dedup_traj = []
    for p in traj_srcs:
        if all(os.path.abspath(p) != os.path.abspath(x) for x in dedup_traj):
            dedup_traj.append(p)
    if len(dedup_traj) >= 2:
        _build_swa_candidate(dedup_traj, swa_traj_path, p1_train_74, p1_val_74, device)

    swa_anchor_path = os.path.join(args.rl_dir, "v6_1_rl_swa_anchor.pt")
    anchor_srcs = [args.base, ep08 if os.path.isfile(ep08) else rl_local_best, rl_final_path]
    _build_swa_candidate(anchor_srcs, swa_anchor_path, p1_train_74, p1_val_74, device, weights=[0.28, 0.27, 0.45])

    l1_pzs = build_jbs_l1_puzzles()
    l1_omap = _compute_oracle_scores(l1_pzs)
    v2_pzs = build_jbs_v2_hard_puzzles()
    v2_omap = compute_jbs_v2_oracle_scores(v2_pzs, oracle_depth=6, oracle_ms=200)
    disagree_val_npz = "datasets/disagreement_v6_74ch/val.npz"

    cands: List[str] = []
    for cp in (args.base, ep08, rl_final_path, swa_traj_path, swa_anchor_path):
        if cp and os.path.isfile(cp) and all(os.path.abspath(cp) != os.path.abspath(x) for x in cands):
            cands.append(cp)

    eval_rows = []
    for cp in cands:
        row = _eval_candidate_selection(
            cp, p1_val_74, p1_test_74, disagree_val_npz, l1_pzs, l1_omap, v2_pzs, v2_omap, device
        )
        eval_rows.append(row)
        print(
            f"[Stage-D 选型] {os.path.basename(cp):24s} | healthy={row['strict_healthy']} | "
            f"p1_test={row['p1_test']} | dis_blun={row['disagree_val']['blunder_rate']*100:.1f}% | "
            f"L1(pol={row['jbs_l1_bare']}, gum={row['jbs_l1_gumbel48']}) | "
            f"V2(pol={row['jbs_v2_bare']}, gum={row['jbs_v2_gumbel48']}, blun={row['jbs_v2_gumbel48_blunder']}) | "
            f"L2_32g={row['jbs_l2_32g_score']*100:.1f}% | score={row['selection_score']}",
            flush=True,
        )

    rl_only_healthy = [
        r for r in eval_rows
        if r["strict_healthy"] and os.path.abspath(r["model_path"]) != os.path.abspath(args.base)
    ]
    all_healthy = [r for r in eval_rows if r["strict_healthy"]]
    chosen = max(all_healthy or eval_rows, key=lambda r: r["selection_score"])
    if rl_only_healthy:
        best_rl = max(rl_only_healthy, key=lambda r: r["selection_score"])
        if best_rl["selection_score"] >= chosen["selection_score"] - 0.8:
            chosen = best_rl

    shutil.copy2(chosen["model_path"], args.out_v6)
    elapsed_sec = round(time.perf_counter() - t0, 2)
    print(f"[Stage-D 完成] 胜出模型已导出 -> {args.out_v6} (源自 {chosen['model_path']}, 耗时 {elapsed_sec:.1f}s)", flush=True)

    summary = {
        "stage": "P3_P4_stage_d_v6_1_tactical_league_rl",
        "elapsed_sec": elapsed_sec,
        "merged_anchor": anchor_meta,
        "candidates_eval": eval_rows,
        "chosen_v6_1_source": chosen["model_path"],
        "out_v6_1": args.out_v6,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Stage-D] 完整报告已落盘 -> {args.report}", flush=True)


if __name__ == "__main__":
    main()
