"""第七十六批（阶段：P3）— 过夜双螺旋自博弈管线（复用支持 Phase 1 V7.7 与 Phase 3 V7.8）：
1. 基于当轮零泄漏新挖掘的高分歧锚点池（`ch35 == 0.0`，柔化温度 3.4）构建温控均衡防遗忘重锚池；
2. 启用 Batch 75 全套吞吐与探索升级：
   - 真对称 Playout Cap Randomization（`fast_sims` / `focal_sims` / `focal_prob` + 低暗子<=8 战术保底 + 专家>=32保底）；
   - 同初始暗阵镜像双局 Antithetic Paired Self-Play（`paired_antithetic=True`，消除发牌方差）；
   - 开中局安全主动分叉探索（`remaining_hidden >= 14` 守卫）+ 多档 Contempt `(0.0, 0.18, 0.36)` + 零和步距速胜微调；
   - 九/十代精英联盟对手池 + 现役 C++/NNUE 陪练，纯公共态 `world=None` 与官方 70 步对称规则；
3. 严禁 `p1_train` 单分布重刷 BN，完整保留同盆地余弦尾段平均 BN 统计量，合成：
   - `swa_pure_avgbn`
   - `wise_soup_55_45_avgbn`
   - `wise_soup_35_65_avgbn`（若传入不同于 `--base` 的 `--grand-anchor`，改为三向同盆地 Grand Soup `grand_soup_3way_avgbn`）
   经独立验证集价值健康度 + `gumbel_mcts_48` (`JBS-v2.1` & `JBS-v3`) + `ply 0` 全盘 12 局对抗联合择优落盘。
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.encoder import NUM_CHANNELS_V6
from junqi.jbs_suite import make_jbs_agent
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles, evaluate_jbs_v2_1_audited
from junqi.jbs_v2_hard import compute_jbs_v2_oracle_scores
from junqi.jbs_v3_clinical import (
    build_jbs_v3_clinical_puzzles,
    compute_jbs_v3_oracle_scores,
    evaluate_jbs_v3_clinical,
)
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import load_blunder_policy_anchors, run_training, value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.run_v7_4_elite_rl import _mini_fullboard_select, calibrate_value_bypass_only
from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite

PROTECTED_MODELS = {
    os.path.abspath("models/best.pt"),
    os.path.abspath("models/v3_2_62ch_breakout_best.pt"),
    os.path.abspath("models/v4_0_62ch_rail_attn.pt"),
    os.path.abspath("models/v4_2_62ch_rail_attn.pt"),
    os.path.abspath("models/v5_0_distill.pt"),
    os.path.abspath("models/v5_1_62ch_rl.pt"),
    os.path.abspath("models/v6_0_distill.pt"),
    os.path.abspath("models/v6_1_74ch_rl.pt"),
    os.path.abspath("models/v7_0_74ch_wdl_macro.pt"),
    os.path.abspath("models/v7_1_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_2_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_3_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_4_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_4_soup_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_5_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_6_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_7_74ch_wdl_rl.pt"),
}


def build_spiral_balanced_anchor_npz(
    blunder_npz: str,
    cf_npz: str,
    disagree_v73_npz: str,
    disagree_v75_npz: str,
    disagree_new_npz: str,
    out_npz: str,
    macro_groups: int = 800,
    seed: int = 202677,
) -> Dict[str, int]:
    """构建零泄漏温控均衡重锚池（柔化温度 3.4，最新高分歧错题 2× 注入，严格 ch35 == 0.0）。"""
    bp = load_blunder_policy_anchors(blunder_npz, in_channels=NUM_CHANNELS_V6)
    mb = build_macro_contrastive_tensors(n_groups=macro_groups, seed=seed)
    has_pol = mb["best_idx"] >= 0
    m_st = mb["states"][has_pol]
    m_mk = mb["masks"][has_pol]
    m_pi = mb["pi"][has_pol]

    parts_x = [bp["x"], m_st]
    parts_m = [bp["mask"], m_mk]
    parts_pi = [bp["pi"], m_pi]
    cf_cnt = d73_cnt = d75_cnt = dnew_cnt = 0

    if os.path.isfile(cf_npz):
        cf_loaded = load_blunder_policy_anchors(cf_npz, in_channels=NUM_CHANNELS_V6)
        cf_cnt = int(len(cf_loaded["x"]))
        if cf_cnt > 0:
            for _ in range(3):
                parts_x.append(cf_loaded["x"])
                parts_m.append(cf_loaded["mask"])
                parts_pi.append(cf_loaded["pi"])

    if os.path.isfile(disagree_v73_npz):
        d3 = load_blunder_policy_anchors(disagree_v73_npz, in_channels=NUM_CHANNELS_V6)
        d73_cnt = int(len(d3["x"]))
        if d73_cnt > 0:
            parts_x.append(d3["x"])
            parts_m.append(d3["mask"])
            parts_pi.append(d3["pi"])

    if os.path.isfile(disagree_v75_npz):
        d5 = load_blunder_policy_anchors(disagree_v75_npz, in_channels=NUM_CHANNELS_V6)
        d75_cnt = int(len(d5["x"]))
        if d75_cnt > 0:
            parts_x.append(d5["x"])
            parts_m.append(d5["mask"])
            parts_pi.append(d5["pi"])

    if disagree_new_npz and os.path.isfile(disagree_new_npz):
        dn = load_blunder_policy_anchors(disagree_new_npz, in_channels=NUM_CHANNELS_V6)
        dnew_cnt = int(len(dn["x"]))
        if dnew_cnt > 0:
            for _ in range(2):
                parts_x.append(dn["x"])
                parts_m.append(dn["mask"])
                parts_pi.append(dn["pi"])

    all_x = np.concatenate(parts_x, axis=0)
    all_m = np.concatenate(parts_m, axis=0)
    all_pi = np.concatenate(parts_pi, axis=0)
    assert float(np.abs(all_x[:, 35]).max()) == 0.0, "Spiral RL 锚点池 ch35 != 0.0！"

    n = len(all_x)
    top_k = 8
    act_indices = np.full((n, top_k), -1, dtype=np.int64)
    act_scores = np.full((n, top_k), -1e9, dtype=np.float32)
    for i in range(n):
        nz = np.flatnonzero(all_pi[i] > 1e-6)
        if len(nz) == 0:
            continue
        if len(nz) > top_k:
            order = np.argsort(all_pi[i, nz])[::-1][:top_k]
            nz = nz[order]
        act_indices[i, : len(nz)] = nz
        act_scores[i, : len(nz)] = (3.4 * np.log(np.maximum(all_pi[i, nz], 1e-8))).astype(np.float32)

    os.makedirs(os.path.dirname(out_npz) or ".", exist_ok=True)
    np.savez_compressed(
        out_npz,
        states=all_x.astype(np.float32),
        masks=all_m.astype(bool),
        teacher_act_indices=act_indices,
        teacher_act_scores=act_scores,
    )
    return {
        "total": int(n),
        "blunder": int(len(bp["x"])),
        "macro": int(len(m_st)),
        "counterfactual_3x": cf_cnt * 3,
        "disagree_v73_1x": d73_cnt,
        "disagree_v75_1x": d75_cnt,
        "disagree_new_2x": dnew_cnt * 2,
    }


def _blend_avgbn_soup(
    models_and_weights: List[tuple[JunqiNet, float, float]],
    template_pt: str,
    device: str,
) -> JunqiNet:
    """严格保留同盆地平均 BN 统计量，按主干/策略与价值头独立权重合成模型汤。"""
    out_net = JunqiNet.load_from_file(template_pt, device=device)
    sd_out = copy.deepcopy(out_net.state_dict())
    for k in sd_out:
        if sd_out[k].is_floating_point():
            sd_out[k].zero_()
    for net_i, w_body, w_val in models_and_weights:
        sd_i = net_i.state_dict()
        for k in sd_out:
            if k in sd_i and sd_out[k].is_floating_point() and sd_out[k].shape == sd_i[k].shape:
                w = w_val if any(k.startswith(pfx) for pfx in ("value_", "card_value_", "macro_value_")) else w_body
                sd_out[k].add_(sd_i[k].to(sd_out[k].device) * float(w))
    out_net.load_state_dict(sd_out)
    out_net.eval()
    return out_net


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 76 — P3 Overnight Spiral RL (V7.7 / V7.8)")
    ap.add_argument("--tag", default="V7.7")
    ap.add_argument("--base", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--grand-anchor", default="", help="可选第三锚点（用于 Phase 3 三向同盆地 Grand Soup）")
    ap.add_argument("--work-dir", default="models_v7_7_rl")
    ap.add_argument("--out", default="models/v7_7_74ch_wdl_rl.pt")
    ap.add_argument("--report", default="reports/v7_7_74ch_wdl_rl_train.json")
    ap.add_argument("--anchor-out", default="datasets/v7_7_rl_balanced_anchors_74ch.npz")
    ap.add_argument("--cf-npz", default="datasets/v7_2_counterfactual_forks_74ch.npz")
    ap.add_argument("--disagree-v73-npz", default="datasets/v7_3_fullboard_sprint_anchors_74ch.npz")
    ap.add_argument("--disagree-v75-npz", default="datasets/v7_5_disagreement_anchors_74ch.npz")
    ap.add_argument("--disagree-new", default="datasets/v7_7_disagreement_anchors_74ch.npz")
    ap.add_argument("--midgame-jsonl", default="datasets/v7_2_real_midgame_forks.jsonl")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--fast-sims", type=int, default=24)
    ap.add_argument("--focal-sims", type=int, default=120)
    ap.add_argument("--focal-prob", type=float, default=0.22)
    ap.add_argument("--branch-prob", type=float, default=0.08)
    ap.add_argument("--speed-tiebreak", type=float, default=0.004)
    ap.add_argument("--extra-pool", default="", help="可选额外注入精英池的强模型路径")
    ap.add_argument("--contempt-levels", default="0.0,0.18,0.36")
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--kl-weight", type=float, default=0.28)
    ap.add_argument("--swa-k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=202677)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if os.path.abspath(args.out) in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁覆盖受保护模型权重 {args.out}")
    if os.path.abspath(args.out) == os.path.abspath(args.base):
        raise RuntimeError(f"安全拦截：输出路径不可等于基座路径 {args.base}")

    assert ensure_default_nnue_loaded(), "Failed to load default NNUE"
    if os.path.isfile(args.midgame_jsonl):
        os.environ["JUNQI_MIDGAME_STARTS_JSONL"] = os.path.abspath(args.midgame_jsonl)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed % (2 ** 31))

    anc_stats = build_spiral_balanced_anchor_npz(
        "datasets/blunder_anchor_v6_merged_74ch/train.npz",
        args.cf_npz,
        args.disagree_v73_npz,
        args.disagree_v75_npz,
        args.disagree_new,
        args.anchor_out,
        macro_groups=800,
        seed=args.seed,
    )
    print(f"[{args.tag}-RL] 零泄漏重锚池就绪: {anc_stats}", flush=True)

    os.makedirs(args.work_dir, exist_ok=True)
    ckpt_latest = os.path.join(args.work_dir, "candidate_latest.pt")
    done_epochs = 0
    if args.resume and os.path.isfile(ckpt_latest):
        ck_meta = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
        done_epochs = int(ck_meta.get("epoch", 0))
        del ck_meta
        print(f"[{args.tag}-RL] 断点续训: 已完成 {done_epochs}/{args.epochs} 轮", flush=True)
    else:
        for fn in os.listdir(args.work_dir):
            fp = os.path.join(args.work_dir, fn)
            if os.path.isfile(fp) and fn.endswith((".pt", ".pkl", ".jsonl", ".json")):
                os.remove(fp)

    # 九/十代冠军精英池 [V5.1 .. V7.5 (+ CHAMP_1)]
    pool_dir = os.path.join(args.work_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)
    pool_specs = [
        ("models/v5_1_62ch_rl.pt", "pool_01_v5_1.pt"),
        ("models/v6_1_74ch_rl.pt", "pool_02_v6_1.pt"),
        ("models/v7_0_74ch_wdl_macro.pt", "pool_03_v7_0.pt"),
        ("models/v7_1_74ch_wdl_rl.pt", "pool_04_v7_1.pt"),
        ("models/v7_2_74ch_wdl_rl.pt", "pool_05_v7_2.pt"),
        ("models/v7_3_74ch_wdl_rl.pt", "pool_06_v7_3.pt"),
        ("models/v7_4_74ch_wdl_rl.pt", "pool_07_v7_4.pt"),
        ("models/v7_4_soup_74ch_wdl_rl.pt", "pool_08_v7_4_soup.pt"),
        ("models/v7_5_74ch_wdl_rl.pt", "pool_09_v7_5.pt"),
    ]
    if os.path.abspath(args.base) not in {os.path.abspath(p) for p, _ in pool_specs} and os.path.isfile(args.base):
        pool_specs.append((args.base, "pool_10_champ1.pt"))
    if args.extra_pool and os.path.isfile(args.extra_pool) and os.path.abspath(args.extra_pool) not in {os.path.abspath(p) for p, _ in pool_specs}:
        pool_specs.append((args.extra_pool, "pool_11_extra.pt"))
    for src_p, dst_fn in pool_specs:
        dst_p = os.path.join(pool_dir, dst_fn)
        if os.path.isfile(src_p) and not os.path.isfile(dst_p):
            shutil.copy2(src_p, dst_p)

    rem_epochs = max(0, int(args.epochs) - done_epochs)
    eff_lr = float(args.lr)
    if done_epochs > 0 and args.epochs > 1:
        cos_fac = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, done_epochs / float(args.epochs - 1))))
        eff_lr = float(args.lr) * cos_fac

    mc_levels = tuple(float(x.strip()) for x in str(args.contempt_levels).split(",") if x.strip())
    if rem_epochs > 0:
        net_last = run_training(
            epochs=rem_epochs,
            games_per_epoch=args.games,
            sims=args.sims,
            eval_games=0,
            ref_games=0,
            workers=args.workers,
            strategic_prob=0.20,
            micro_prob=0.10,
            curriculum_prob=0.05,
            midgame_prob=0.20,
            batch_size=128,
            lr=eff_lr,
            lr_schedule="cosine",
            out_dir=args.work_dir,
            seed=args.seed,
            device=device,
            fresh=(done_epochs == 0),
            resign_enabled=False,
            reanchor_enabled=True,
            anchor_p1_ratio=0.55,
            pool_weights="adaptive",
            opp_preset="elite_league",
            buffer_save_every=4,
            base=args.base,
            mcts_batch_size=16,
            gpu_selfplay=True,
            policy_kl_weight=float(args.kl_weight),
            contempt=0.24,
            focal_sims=args.focal_sims,
            focal_prob=args.focal_prob,
            draw_policy_max_quiet=22,
            asym_prob=0.15,
            early_dead_draw=True,
            use_gumbel=True,
            blunder_anchor_npz=args.anchor_out,
            blunder_policy_mix=0.22,
            tactical_leaf_qsearch=True,
            snapshot_every=1,
            rep_trip_limit=0.30,
            rep_consec_limit=0.20,
            official_rules=True,
            elite_expert=True,
            fast_sims=args.fast_sims,
            paired_antithetic=True,
            explore_branch_prob=args.branch_prob,
            explore_branch_max_ply=28,
            multi_contempt_levels=mc_levels,
            speed_tiebreak=args.speed_tiebreak,
        )
    else:
        net_last = JunqiNet.load_from_file(ckpt_latest, device=device)

    snaps = sorted(
        os.path.join(args.work_dir, fn)
        for fn in os.listdir(args.work_dir)
        if fn.startswith("traj_ep") and fn.endswith(".pt")
    )
    use_snaps = snaps[-min(int(args.swa_k), len(snaps)):] if snaps else []
    anchor_base = JunqiNet.load_from_file(args.base, device=device)
    anchor_base.eval()

    # 1. 余弦尾段 Avg-BN SWA（严禁重刷 p1_train BN）
    if len(use_snaps) >= 2:
        print(f"[{args.tag}-RL] 合成余弦尾段 Avg-BN SWA ({len(use_snaps)} 快照): {use_snaps}", flush=True)
        swa_pure = JunqiNet.load_from_file(use_snaps[-1], device=device)
        avg_sd = copy.deepcopy(swa_pure.state_dict())
        for k in avg_sd:
            if avg_sd[k].is_floating_point():
                avg_sd[k].zero_()
        for sp in use_snaps:
            m_i = JunqiNet.load_from_file(sp, device=device)
            sd_i = m_i.state_dict()
            for k in avg_sd:
                if avg_sd[k].is_floating_point():
                    avg_sd[k].add_(sd_i[k] / float(len(use_snaps)))
        swa_pure.load_state_dict(avg_sd)
    else:
        swa_pure = net_last

    calibrate_value_bypass_only(swa_pure, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    pure_pt = os.path.join(args.work_dir, "_cand_swa_pure_avgbn.pt")
    swa_pure.save(pure_pt)

    # 2. 55/45 同盆地轨迹汤
    wise55 = _blend_avgbn_soup(
        [(swa_pure, 0.55, 0.40), (anchor_base, 0.45, 0.60)],
        template_pt=pure_pt,
        device=device,
    )
    calibrate_value_bypass_only(wise55, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    wise55_pt = os.path.join(args.work_dir, "_cand_wise55_avgbn.pt")
    wise55.save(wise55_pt)

    # 3. 稳健汤（若有独立 grand_anchor 则合成三向 Grand Soup，否则合成 35/65 保守汤）
    has_grand = (
        bool(args.grand_anchor)
        and os.path.isfile(args.grand_anchor)
        and os.path.abspath(args.grand_anchor) != os.path.abspath(args.base)
    )
    if has_grand:
        grand_net = JunqiNet.load_from_file(args.grand_anchor, device=device)
        grand_net.eval()
        third_tag = "grand_soup_3way_avgbn"
        third_net = _blend_avgbn_soup(
            [(swa_pure, 0.45, 0.35), (anchor_base, 0.35, 0.35), (grand_net, 0.20, 0.30)],
            template_pt=pure_pt,
            device=device,
        )
        del grand_net
    else:
        third_tag = "wise_soup_35_65_avgbn"
        third_net = _blend_avgbn_soup(
            [(swa_pure, 0.35, 0.30), (anchor_base, 0.65, 0.70)],
            template_pt=pure_pt,
            device=device,
        )
    calibrate_value_bypass_only(third_net, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    third_pt = os.path.join(args.work_dir, f"_cand_{third_tag}.pt")
    third_net.save(third_pt)

    cands = [
        ("swa_pure_avgbn", pure_pt, swa_pure),
        ("wise_soup_55_45_avgbn", wise55_pt, wise55),
        (third_tag, third_pt, third_net),
    ]

    print(f"[{args.tag}-RL] 内部三候选联合选拔（val Value 健康 + gumbel48 v2.1/v3 + 12 局全盘复式）...", flush=True)
    p1_va = load_p1_arrays("datasets/p1_v7_74ch", "val")
    p2a = build_jbs_v2_1_audited_puzzles()
    o2a = compute_jbs_v2_oracle_scores(p2a, oracle_depth=6, oracle_ms=250)
    p3 = build_jbs_v3_clinical_puzzles()
    o3 = compute_jbs_v3_oracle_scores(p3, oracle_depth=5, oracle_ms=550)

    cand_metrics: Dict[str, Dict[str, Any]] = {}
    for c_tag, c_pt, c_net in cands:
        vh_va = evaluate_value_health(c_net, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
        ok_va, _ = value_acceptance(vh_va)
        ag_gm = make_jbs_agent("gumbel_mcts_48", model_path=c_pt, device=device)
        gm_v2a = evaluate_jbs_v2_1_audited(ag_gm, p2a, o2a)["overall_score_100"]
        gm_v3 = evaluate_jbs_v3_clinical(ag_gm, p3, o3)["overall_score_100"]
        comp = round(0.65 * gm_v2a + 0.35 * gm_v3, 3)
        cand_metrics[c_tag] = {
            "val_ok": bool(ok_va),
            "val_bal_acc": round(float(vh_va["balanced_acc"]), 4),
            "val_mae": round(float(vh_va["mae"]), 4),
            "val_auc": round(float(vh_va["auc"]), 4),
            "gumbel48_v2_1": round(float(gm_v2a), 2),
            "gumbel48_v3": round(float(gm_v3), 2),
            "gumbel48_composite": comp,
        }
        print(
            f"  [{c_tag}] val_ok={ok_va} (BalAcc={vh_va['balanced_acc']:.4f} MAE={vh_va['mae']:.4f} AUC={vh_va['auc']:.4f}) | "
            f"gumbel48: v2.1={gm_v2a:.2f}, v3={gm_v3:.2f}, comp={comp:.2f}",
            flush=True,
        )

    # 选出 gumbel48 综合前两名（优先 val_ok=True），做独立 12 局全盘复式决胜
    ranked = sorted(
        cands,
        key=lambda item: (
            1 if cand_metrics[item[0]]["val_ok"] else 0,
            cand_metrics[item[0]]["gumbel48_composite"],
        ),
        reverse=True,
    )
    top1_tag, top1_pt, top1_net = ranked[0]
    top2_tag, top2_pt, top2_net = ranked[1]
    sc_1_vs_2 = _mini_fullboard_select(top1_pt, top2_pt, device=device, seed=args.seed + 505)
    print(
        f"  内部 12 局全盘决胜: {top1_tag} vs {top2_tag} = {sc_1_vs_2:.4f} "
        f"(comp: {cand_metrics[top1_tag]['gumbel48_composite']:.2f} vs {cand_metrics[top2_tag]['gumbel48_composite']:.2f})",
        flush=True,
    )
    if (
        sc_1_vs_2 < 0.458
        and cand_metrics[top2_tag]["val_ok"]
        and cand_metrics[top2_tag]["gumbel48_v2_1"] >= cand_metrics[top1_tag]["gumbel48_v2_1"] - 1.2
    ):
        chosen_tag, final_net = top2_tag, top2_net
    else:
        chosen_tag, final_net = top1_tag, top1_net

    final_net.save(args.out)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 离线冻结终验
    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh = evaluate_value_health(final_net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    ok_vh, msg_vh = value_acceptance(vh)
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=args.seed + 99)
    mv = evaluate_macro_val_suite(final_net, va_macro, device=device)
    bv = evaluate_hard_npz(final_net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    elapsed = time.perf_counter() - t0

    rep = {
        "stage": f"Batch 76 — P3 {args.tag} Overnight Spiral True-PCR + Antithetic + Branching + Multi-Contempt RL",
        "tag": args.tag,
        "base_model": args.base,
        "grand_anchor": args.grand_anchor or None,
        "out_model": args.out,
        "chosen_variant": chosen_tag,
        "internal_selection": {
            "candidates": cand_metrics,
            "finalist_1": top1_tag,
            "finalist_2": top2_tag,
            "finalist_1_vs_2_12g_score": round(float(sc_1_vs_2), 4),
        },
        "epochs": int(args.epochs),
        "games_per_epoch": int(args.games),
        "total_selfplay_games": int(args.epochs * args.games),
        "antithetic_pairs": int(args.epochs * args.games // 2),
        "fast_sims": int(args.fast_sims),
        "focal_sims": int(args.focal_sims),
        "focal_prob": float(args.focal_prob),
        "explore_branch_prob": float(args.branch_prob),
        "multi_contempt_levels": list(mc_levels),
        "speed_tiebreak": float(args.speed_tiebreak),
        "lr": float(args.lr),
        "policy_kl_weight": float(args.kl_weight),
        "snapshots_averaged": use_snaps,
        "anchor_pool": anc_stats,
        "elapsed_sec": round(elapsed, 2),
        "p1_v7_test_value_health": vh,
        "value_accepted": bool(ok_vh),
        "value_detail": msg_vh,
        "macro_val": mv,
        "blunder_val": bv,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    print(
        f"[{args.tag}-RL] 完成 ({elapsed/60:.1f}min) -> {args.out} ({chosen_tag}) | "
        f"p1_test: BalAcc={vh['balanced_acc']:.4f} MAE={vh['mae']:.4f} AUC={vh['auc']:.4f} ({ok_vh}) | "
        f"macro={mv['macro_good_rate']:.4f} | blunder_top1={bv['top1_near_opt_rate']:.4f} regret={bv['mean_regret']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
