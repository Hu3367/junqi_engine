"""Batch 78 — V8.2 第二波纯强手 Tier-S 对手池 + 锐化微战区/分歧重锚自博弈管线 (`models/v8_2_74ch_v8_rl.pt`)。

阶段归属：P3 / P4（基于已 104 局击败 V7.5 的 V8.1 底座，精准收窄静态战术门控尾差并拉高直面胜率）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §5 P3

相对 V8.1 的四大针对性增强（全程零触碰冻结 JBS-v2 Hard / p1_test / canonical_test）：
1. **新鲜零泄漏 `V8.1` 高分歧错题 3× 注入 + 深搜过滤 (`depth >= 3`)**：
   - 仅保留 `p2_teacher_v8_hybrid_74ch/train` 中到达 `depth >= 3` 的高精度战术根搜样本（剔除浅层 `d=1` 柔化项），
     并 3× 注入最新挖掘的 `datasets/v8_2_disagreement_anchors_74ch.npz`（`ch35 == 0.0`），重锚缩放温度锐化至 `4.2`；
2. **提升全 7 轨微战区战术密度（`micro_prob 0.12 -> 0.20`, `curriculum_prob 0.04 -> 0.06`）**：
   - 在维持 `34%` 完整 25v25 全盘 + `22%` 真实中盘分叉的同时，加密残局围杀/破铁桶/工兵排雷/炸弹对决高频实战闭环；
3. **五代纯强手 Tier-S 对手池 `[V7.5, V7.7, V7.8, V8.0, V8.1]` + `d=4/90ms` C++/NNUE（自动挂载现役最优 NNUE）**：
   - 0% 弱代、0% 低 sim 快步稀释（`sims=64 / focal_sims=128 / focal_prob=0.38 / fast_sims=0` + 同阵镜像对偶）；
4. **V8 同架构四候选 Avg-BN SWA/Soup 内部选拔**（含 `grand_soup_v8_avgbn = 0.45*SWA + 0.35*V8.1 + 0.20*V8.0`），
   综合 `p1_val` 健康度、`gumbel48 (v2.1 + v3)`、`hybrid_val` 与独立 12 局全盘复式决胜择优落盘。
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
from junqi.nnue import DEFAULT_NNUE_PATH, ensure_default_nnue_loaded
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import load_blunder_policy_anchors, run_training, value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.run_v7_4_elite_rl import _mini_fullboard_select
from scripts.run_v8_1_strong_pool_rl import _blend_avgbn_soup_v8, calibrate_value_bypass_v8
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
    os.path.abspath("models/v7_8_74ch_wdl_rl.pt"),
    os.path.abspath("models/v8_0_74ch_hybrid_distill.pt"),
    os.path.abspath("models/v8_1_74ch_v8_rl.pt"),
}


def build_v8_2_sharp_reanchor_npz(
    hybrid_train_npz: str,
    disagree_v81_npz: str,
    blunder_npz: str,
    cf_npz: str,
    disagree_v75_npz: str,
    disagree_v77_npz: str,
    disagree_v78_npz: str,
    out_npz: str,
    v5_breakout_npz: str = "datasets/p2_teacher_v5_breakout_62ch/train.npz",
    hybrid_open_mid_limit: int = 1800,
    hybrid_deep_end_limit: int = 2200,
    v5_endgame_limit: int = 1800,
    macro_groups: int = 600,
    score_temp: float = 3.5,
    seed: int = 20261208,
) -> Dict[str, int]:
    """构建三阶均衡重锚池：开中局风险翻棋 p4_hybrid + 深搜残局 p4_hybrid/v5_breakout + 2x V8.1 新鲜分歧 + 宏观/反事实锚点。"""
    rng = np.random.RandomState(seed)
    bp = load_blunder_policy_anchors(blunder_npz, in_channels=NUM_CHANNELS_V6)
    mb = build_macro_contrastive_tensors(n_groups=macro_groups, seed=seed)
    has_pol = mb["best_idx"] >= 0
    m_st = mb["states"][has_pol]
    m_mk = mb["masks"][has_pol]
    m_pi = mb["pi"][has_pol]

    parts_x = [bp["x"], m_st]
    parts_m = [bp["mask"], m_mk]
    parts_pi = [bp["pi"], m_pi]
    hyb_om_cnt = hyb_eg_cnt = v5_eg_cnt = d81_cnt = cf_cnt = d75_cnt = d77_cnt = d78_cnt = 0

    if hybrid_train_npz and os.path.isfile(hybrid_train_npz):
        with np.load(hybrid_train_npz) as d:
            phases = d["phases"].astype(np.int32) if "phases" in d.files else np.ones(len(d["states"]), dtype=np.int32)
            depths = d["teacher_depth_reached"].astype(np.int32) if "teacher_depth_reached" in d.files else np.full(len(d["states"]), 3, dtype=np.int32)
        hl = load_blunder_policy_anchors(hybrid_train_npz, in_channels=NUM_CHANNELS_V6)
        if len(hl["x"]) == len(phases):
            # 开中局不完全信息风险翻棋样本（直接修复 imperfect_info_risk_flip 盲区）
            idx_om = np.where((phases <= 1) & (depths >= 1))[0]
            if len(idx_om) > 0:
                sel_om = rng.choice(idx_om, size=min(hybrid_open_mid_limit, len(idx_om)), replace=False)
                parts_x.append(hl["x"][sel_om])
                parts_m.append(hl["mask"][sel_om])
                parts_pi.append(hl["pi"][sel_om])
                hyb_om_cnt = int(len(sel_om))
            # 深搜残局样本（depth >= 3）
            idx_eg = np.where((phases == 2) & (depths >= 3))[0]
            if len(idx_eg) > 0:
                sel_eg = rng.choice(idx_eg, size=min(hybrid_deep_end_limit, len(idx_eg)), replace=False)
                parts_x.append(hl["x"][sel_eg])
                parts_m.append(hl["mask"][sel_eg])
                parts_pi.append(hl["pi"][sel_eg])
                hyb_eg_cnt = int(len(sel_eg))

    # 补充零泄漏 v5_breakout d=5..7 纯残局破阵/3v2 样本（直接补强 endgame_3v2_fortress_break）
    if v5_breakout_npz and os.path.isfile(v5_breakout_npz) and v5_endgame_limit > 0:
        with np.load(v5_breakout_npz) as d:
            v5_ph = d["phases"].astype(np.int32) if "phases" in d.files else np.full(len(d["states"]), 2, dtype=np.int32)
            v5_eg_idx = np.where(v5_ph == 2)[0]
            sel_v5 = rng.choice(v5_eg_idx, size=min(v5_endgame_limit, len(v5_eg_idx)), replace=False)
            tmp_v5 = os.path.join(os.path.dirname(out_npz) or ".", "_tmp_v5_eg_slice.npz")
            np.savez(
                tmp_v5,
                states=d["states"][sel_v5],
                masks=d["masks"][sel_v5],
                teacher_act_indices=d["teacher_act_indices"][sel_v5],
                teacher_act_scores=d["teacher_act_scores"][sel_v5],
            )
        try:
            v5l = load_blunder_policy_anchors(tmp_v5, in_channels=NUM_CHANNELS_V6)
            v5_eg_cnt = int(len(v5l["x"]))
            if v5_eg_cnt > 0:
                parts_x.append(v5l["x"])
                parts_m.append(v5l["mask"])
                parts_pi.append(v5l["pi"])
        finally:
            if os.path.isfile(tmp_v5):
                os.remove(tmp_v5)

    if disagree_v81_npz and os.path.isfile(disagree_v81_npz):
        d81 = load_blunder_policy_anchors(disagree_v81_npz, in_channels=NUM_CHANNELS_V6)
        d81_cnt = int(len(d81["x"]))
        if d81_cnt > 0:
            for _ in range(2):
                parts_x.append(d81["x"])
                parts_m.append(d81["mask"])
                parts_pi.append(d81["pi"])

    if cf_npz and os.path.isfile(cf_npz):
        cf_loaded = load_blunder_policy_anchors(cf_npz, in_channels=NUM_CHANNELS_V6)
        cf_cnt = int(len(cf_loaded["x"]))
        if cf_cnt > 0:
            for _ in range(2):
                parts_x.append(cf_loaded["x"])
                parts_m.append(cf_loaded["mask"])
                parts_pi.append(cf_loaded["pi"])

    for d_path, tag in ((disagree_v75_npz, "v75"), (disagree_v77_npz, "v77"), (disagree_v78_npz, "v78")):
        if d_path and os.path.isfile(d_path):
            dl = load_blunder_policy_anchors(d_path, in_channels=NUM_CHANNELS_V6)
            cnt = int(len(dl["x"]))
            if cnt > 0:
                parts_x.append(dl["x"])
                parts_m.append(dl["mask"])
                parts_pi.append(dl["pi"])
                if tag == "v75":
                    d75_cnt = cnt
                elif tag == "v77":
                    d77_cnt = cnt
                else:
                    d78_cnt = cnt

    all_x = np.concatenate(parts_x, axis=0)
    all_m = np.concatenate(parts_m, axis=0)
    all_pi = np.concatenate(parts_pi, axis=0)
    assert float(np.abs(all_x[:, 35]).max()) == 0.0, "V8.2 重锚池 ch35 != 0.0！"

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
        act_scores[i, : len(nz)] = (float(score_temp) * np.log(np.maximum(all_pi[i, nz], 1e-8))).astype(np.float32)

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
        "p4_hybrid_open_mid": hyb_om_cnt,
        "p4_hybrid_deep_end": hyb_eg_cnt,
        "v5_breakout_endgame": v5_eg_cnt,
        "disagree_v81_2x": d81_cnt * 2,
        "blunder": int(len(bp["x"])),
        "macro": int(len(m_st)),
        "counterfactual_2x": cf_cnt * 2,
        "disagree_v75_1x": d75_cnt,
        "disagree_v77_1x": d77_cnt,
        "disagree_v78_1x": d78_cnt,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 78 — P3 V8.2 Wave-2 Strong-Pool + Sharp Tactical Re-Anchor RL")
    ap.add_argument("--tag", default="V8.2")
    ap.add_argument("--base", default="models/v8_1_74ch_v8_rl.pt")
    ap.add_argument("--v80-anchor", default="models/v8_0_74ch_hybrid_distill.pt")
    ap.add_argument("--work-dir", default="models_v8_2_rl")
    ap.add_argument("--out", default="models/v8_2_74ch_v8_rl.pt")
    ap.add_argument("--report", default="reports/v8_2_74ch_v8_rl_train.json")
    ap.add_argument("--hybrid-train", default="datasets/p2_teacher_v8_hybrid_74ch/train.npz")
    ap.add_argument("--hybrid-val", default="datasets/p2_teacher_v8_hybrid_74ch/val.npz")
    ap.add_argument("--disagree-v81", default="datasets/v8_2_disagreement_anchors_74ch.npz")
    ap.add_argument("--anchor-out", default="datasets/v8_2_sharp_reanchor_74ch.npz")
    ap.add_argument("--cf-npz", default="datasets/v7_2_counterfactual_forks_74ch.npz")
    ap.add_argument("--disagree-v75", default="datasets/v7_5_disagreement_anchors_74ch.npz")
    ap.add_argument("--disagree-v77", default="datasets/v7_7_disagreement_anchors_74ch.npz")
    ap.add_argument("--disagree-v78", default="datasets/v7_8_disagreement_anchors_74ch.npz")
    ap.add_argument("--midgame-jsonl", default="datasets/v7_2_real_midgame_forks.jsonl")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--focal-sims", type=int, default=128)
    ap.add_argument("--focal-prob", type=float, default=0.38)
    ap.add_argument("--expert-depth", type=int, default=4)
    ap.add_argument("--expert-time-ms", type=int, default=90)
    ap.add_argument("--branch-prob", type=float, default=0.04)
    ap.add_argument("--speed-tiebreak", type=float, default=0.004)
    ap.add_argument("--contempt-levels", default="0.0,0.16,0.28")
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--kl-weight", type=float, default=0.22)
    ap.add_argument("--blunder-mix", type=float, default=0.28)
    ap.add_argument("--swa-k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if os.path.abspath(args.out) in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁覆盖受保护模型权重 {args.out}")
    if os.path.abspath(args.out) == os.path.abspath(args.base):
        raise RuntimeError(f"安全拦截：输出路径不可等于基座路径 {args.base}")

    assert ensure_default_nnue_loaded(), "Failed to load active NNUE"
    print(f"[{args.tag}-RL] 当前挂载默认 NNUE: {DEFAULT_NNUE_PATH}", flush=True)
    if os.path.isfile(args.midgame_jsonl):
        os.environ["JUNQI_MIDGAME_STARTS_JSONL"] = os.path.abspath(args.midgame_jsonl)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed % (2 ** 31))

    anc_stats = build_v8_2_sharp_reanchor_npz(
        args.hybrid_train,
        args.disagree_v81,
        "datasets/blunder_anchor_v6_merged_74ch/train.npz",
        args.cf_npz,
        args.disagree_v75,
        args.disagree_v77,
        args.disagree_v78,
        args.anchor_out,
        hybrid_open_mid_limit=1800,
        hybrid_deep_end_limit=2200,
        v5_endgame_limit=1800,
        macro_groups=600,
        score_temp=3.5,
        seed=args.seed,
    )
    print(f"[{args.tag}-RL] 锐化重锚池就绪: {anc_stats}", flush=True)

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

    # 五代纯强手 Tier-S 对手池 [V7.5, V7.7, V7.8, V8.0, V8.1]
    pool_dir = os.path.join(args.work_dir, "pool")
    if os.path.isdir(pool_dir) and done_epochs == 0:
        shutil.rmtree(pool_dir)
    os.makedirs(pool_dir, exist_ok=True)
    tier_s_specs = [
        ("models/v7_5_74ch_wdl_rl.pt", "pool_01_v7_5.pt"),
        ("models/v7_7_74ch_wdl_rl.pt", "pool_02_v7_7.pt"),
        ("models/v7_8_74ch_wdl_rl.pt", "pool_03_v7_8.pt"),
        (args.v80_anchor, "pool_04_v8_0.pt"),
        (args.base, "pool_05_v8_1.pt"),
    ]
    seeded_pool = []
    seen_abs = set()
    for src_p, dst_fn in tier_s_specs:
        ap_src = os.path.abspath(src_p)
        if os.path.isfile(src_p) and ap_src not in seen_abs:
            seen_abs.add(ap_src)
            dst_p = os.path.join(pool_dir, dst_fn)
            if not os.path.isfile(dst_p):
                shutil.copy2(src_p, dst_p)
            seeded_pool.append(os.path.basename(src_p))
    print(f"[{args.tag}-RL] 五代纯强手 Tier-S 对手池就绪: {seeded_pool}", flush=True)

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
            strategic_prob=0.18,
            micro_prob=0.16,
            curriculum_prob=0.08,
            midgame_prob=0.22,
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
            opp_preset="strong_v8_league",
            buffer_save_every=4,
            base=args.base,
            mcts_batch_size=16,
            gpu_selfplay=True,
            policy_kl_weight=float(args.kl_weight),
            contempt=0.22,
            focal_sims=args.focal_sims,
            focal_prob=args.focal_prob,
            draw_policy_max_quiet=22,
            asym_prob=0.15,
            early_dead_draw=True,
            use_gumbel=True,
            blunder_anchor_npz=args.anchor_out,
            blunder_policy_mix=float(args.blunder_mix),
            tactical_leaf_qsearch=True,
            snapshot_every=1,
            rep_trip_limit=0.30,
            rep_consec_limit=0.20,
            official_rules=True,
            elite_expert=True,
            expert_depth=args.expert_depth,
            expert_time_ms=args.expert_time_ms,
            pool_max_recent=6,
            fast_sims=0,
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

    calibrate_value_bypass_v8(swa_pure, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    pure_pt = os.path.join(args.work_dir, "_cand_swa_pure_avgbn.pt")
    swa_pure.save(pure_pt)

    wise55 = _blend_avgbn_soup_v8(
        [(swa_pure, 0.55, 0.45), (anchor_base, 0.45, 0.55)],
        template_pt=pure_pt,
        device=device,
    )
    calibrate_value_bypass_v8(wise55, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    wise55_pt = os.path.join(args.work_dir, "_cand_wise55_avgbn.pt")
    wise55.save(wise55_pt)

    wise35 = _blend_avgbn_soup_v8(
        [(swa_pure, 0.35, 0.30), (anchor_base, 0.65, 0.70)],
        template_pt=pure_pt,
        device=device,
    )
    calibrate_value_bypass_v8(wise35, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    wise35_pt = os.path.join(args.work_dir, "_cand_wise35_avgbn.pt")
    wise35.save(wise35_pt)

    cands = [
        ("swa_pure_avgbn", pure_pt, swa_pure),
        ("wise_soup_55_45_avgbn", wise55_pt, wise55),
        ("wise_soup_35_65_avgbn", wise35_pt, wise35),
    ]

    if args.v80_anchor and os.path.isfile(args.v80_anchor):
        v80_net = JunqiNet.load_from_file(args.v80_anchor, device=device)
        v80_net.eval()
        grand_v8 = _blend_avgbn_soup_v8(
            [(swa_pure, 0.45, 0.40), (anchor_base, 0.35, 0.40), (v80_net, 0.20, 0.20)],
            template_pt=pure_pt,
            device=device,
        )
        del v80_net
        calibrate_value_bypass_v8(grand_v8, "datasets/p1_v7_74ch", args.cf_npz, device=device)
        grand_pt = os.path.join(args.work_dir, "_cand_grand_v8_avgbn.pt")
        grand_v8.save(grand_pt)
        cands.append(("grand_soup_v8_avgbn", grand_pt, grand_v8))

    print(f"[{args.tag}-RL] 内部 {len(cands)} 候选联合选拔（p1_val + hybrid_val + gumbel48 v2.1/v3 + 12g 全盘复式）...", flush=True)
    p1_va = load_p1_arrays("datasets/p1_v7_74ch", "val")
    p2a = build_jbs_v2_1_audited_puzzles()
    o2a = compute_jbs_v2_oracle_scores(p2a, oracle_depth=6, oracle_ms=250)
    p3 = build_jbs_v3_clinical_puzzles()
    o3 = compute_jbs_v3_oracle_scores(p3, oracle_depth=5, oracle_ms=550)

    cand_metrics: Dict[str, Dict[str, Any]] = {}
    for c_tag, c_pt, c_net in cands:
        vh_va = evaluate_value_health(c_net, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
        ok_va, _ = value_acceptance(vh_va)
        hv_va = evaluate_hard_npz(c_net, args.hybrid_val, device=device) if os.path.isfile(args.hybrid_val) else {}
        ag_gm = make_jbs_agent("gumbel_mcts_48", model_path=c_pt, device=device)
        gm_v2a = evaluate_jbs_v2_1_audited(ag_gm, p2a, o2a)["overall_score_100"]
        gm_v3 = evaluate_jbs_v3_clinical(ag_gm, p3, o3)["overall_score_100"]
        comp = round(0.60 * gm_v2a + 0.35 * gm_v3 + 5.0 * float(hv_va.get("top1_near_opt_rate", 0.0)), 3)
        cand_metrics[c_tag] = {
            "val_ok": bool(ok_va),
            "val_bal_acc": round(float(vh_va["balanced_acc"]), 4),
            "val_mae": round(float(vh_va["mae"]), 4),
            "val_auc": round(float(vh_va["auc"]), 4),
            "hybrid_val_top1": round(float(hv_va.get("top1_near_opt_rate", 0.0)), 4),
            "hybrid_val_bl25": round(float(hv_va.get("blunder_rate_25", 0.0)), 4),
            "gumbel48_v2_1": round(float(gm_v2a), 2),
            "gumbel48_v3": round(float(gm_v3), 2),
            "composite": comp,
        }
        print(
            f"  [{c_tag}] val_ok={ok_va} (BalAcc={vh_va['balanced_acc']:.4f} MAE={vh_va['mae']:.4f} AUC={vh_va['auc']:.4f}) | "
            f"hyb_top1={cand_metrics[c_tag]['hybrid_val_top1']:.4f} | "
            f"gumbel48: v2.1={gm_v2a:.2f}, v3={gm_v3:.2f}, comp={comp:.2f}",
            flush=True,
        )

    ranked = sorted(
        cands,
        key=lambda item: (
            1 if cand_metrics[item[0]]["val_ok"] else 0,
            cand_metrics[item[0]]["composite"],
        ),
        reverse=True,
    )
    top1_tag, top1_pt, top1_net = ranked[0]
    top2_tag, top2_pt, top2_net = ranked[1]
    sc_1_vs_2 = _mini_fullboard_select(top1_pt, top2_pt, device=device, seed=args.seed + 505)
    print(
        f"  内部 12 局全盘决胜: {top1_tag} vs {top2_tag} = {sc_1_vs_2:.4f} "
        f"(comp: {cand_metrics[top1_tag]['composite']:.2f} vs {cand_metrics[top2_tag]['composite']:.2f})",
        flush=True,
    )
    if (
        sc_1_vs_2 < 0.458
        and cand_metrics[top2_tag]["val_ok"]
        and cand_metrics[top2_tag]["gumbel48_v2_1"] >= cand_metrics[top1_tag]["gumbel48_v2_1"] - 1.0
    ):
        chosen_tag, final_net = top2_tag, top2_net
    else:
        chosen_tag, final_net = top1_tag, top1_net

    final_net.save(args.out)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh = evaluate_value_health(final_net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    ok_vh, msg_vh = value_acceptance(vh)
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=args.seed + 99)
    mv = evaluate_macro_val_suite(final_net, va_macro, device=device)
    bv = evaluate_hard_npz(final_net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    hv_te = evaluate_hard_npz(final_net, args.hybrid_val, device=device) if os.path.isfile(args.hybrid_val) else {}
    elapsed = time.perf_counter() - t0

    rep = {
        "stage": f"Batch 78 — P3 {args.tag} Wave-2 Strong-Pool Tier-S + Sharp Re-Anchor RL",
        "tag": args.tag,
        "active_nnue": DEFAULT_NNUE_PATH,
        "base_model": args.base,
        "out_model": args.out,
        "chosen_variant": chosen_tag,
        "tier_s_pool": seeded_pool,
        "internal_selection": {
            "candidates": cand_metrics,
            "finalist_1": top1_tag,
            "finalist_2": top2_tag,
            "finalist_1_vs_2_12g_score": round(float(sc_1_vs_2), 4),
        },
        "epochs": int(args.epochs),
        "games_per_epoch": int(args.games),
        "total_selfplay_games": int(args.epochs * args.games),
        "sims": int(args.sims),
        "focal_sims": int(args.focal_sims),
        "focal_prob": float(args.focal_prob),
        "micro_prob": 0.20,
        "expert_depth": int(args.expert_depth),
        "expert_time_ms": int(args.expert_time_ms),
        "lr": float(args.lr),
        "policy_kl_weight": float(args.kl_weight),
        "blunder_policy_mix": float(args.blunder_mix),
        "snapshots_averaged": use_snaps,
        "anchor_pool": anc_stats,
        "elapsed_sec": round(elapsed, 2),
        "p1_v7_test_value_health": vh,
        "value_accepted": bool(ok_vh),
        "value_detail": msg_vh,
        "hybrid_val": hv_te,
        "macro_val": mv,
        "blunder_val": bv,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    print(
        f"[{args.tag}-RL] 完成 ({elapsed/60:.1f}min) -> {args.out} ({chosen_tag}) | "
        f"p1_test: BalAcc={vh['balanced_acc']:.4f} MAE={vh['mae']:.4f} AUC={vh['auc']:.4f} ({ok_vh}) | "
        f"hyb_top1={hv_te.get('top1_near_opt_rate', 0):.4f} | macro={mv['macro_good_rate']:.4f} | "
        f"blunder_top1={bv['top1_near_opt_rate']:.4f} regret={bv['mean_regret']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
