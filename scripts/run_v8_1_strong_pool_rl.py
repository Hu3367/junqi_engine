"""Batch 77 — V8.1 强手陪练池 + d=4 C++/NNUE 陪练 + p4_hybrid 教师协同重锚自博弈管线 (`models/v8_1_74ch_v8_rl.pt`)。

阶段归属：P3 / P4（剪裁弱代旧池 + 强手对抗自博弈 + V8 动态边图架构在线进化）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §5 P3

直击 Batch 76 V7.7/V7.8 平台期的五大结构性突破：
1. **剪裁弱代陪练池**：彻底剔除 `V5.1 .. V7.4` 弱代噪声模型，仅保留 Tier-S 强手 `[V7.5, V7.7, V7.8, V8.0]` (`pool_max_recent=5`)，
   配合 `opp_preset="strong_v8_league"`（35% 镜像 + 35% 强手历史池 + 30% C++/NNUE 专家，0% 贪心/随机）；
2. **专家陪练提深**：将自博弈中的 C++/NNUE 陪练从旧 `d=3 / 45ms` 升级至 **`d=4 / 90ms`**（搭载当前最优 NNUE）；
3. **关闭低 sim 噪声明暗稀释**：`sims=64 / focal_sims=128 / focal_prob=0.36 / fast_sims=0` + `paired_antithetic=True`，
   每一手训练策略标签都来自高质量 Gumbel-MCTS + 战术 QSearch，彻底消除 24-sim 浅搜误导；
4. **`p4_hybrid` 根搜教师在线协同重锚**：在 RL 重锚池中融合 `p2_teacher_v8_hybrid_74ch/train` + `v7_7/v7_8` 高分歧错题 + 反事实分叉 + 宏观母题（`blunder_policy_mix=0.25`）；
5. **V8 感知同盆地 Avg-BN SWA & Soup 选拔**：严禁重刷 `p1_train` BN，且价值旁路微调显式携带 `dyn_edges` 与 `v8_value_attn_pool`。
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
import torch.nn.functional as F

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
from junqi.net import JunqiNet, card_counting_scalars, macro_wdl_scalars, state_scalars
from junqi.nnue import ensure_default_nnue_loaded
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import load_blunder_policy_anchors, run_training, value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from junqi.v6_tactical_planes import compute_v8_dynamic_edges_torch
from scripts.run_v7_4_elite_rl import _mini_fullboard_select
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
}


def build_v8_hybrid_reanchor_npz(
    hybrid_train_npz: str,
    blunder_npz: str,
    cf_npz: str,
    disagree_v77_npz: str,
    disagree_v78_npz: str,
    out_npz: str,
    hybrid_sample_limit: int = 5000,
    macro_groups: int = 600,
    seed: int = 20261205,
) -> Dict[str, int]:
    """构建融合 `p4_hybrid` 根搜教师 + 高分歧错题 + 反事实分叉 + 宏观母题的 V8.1 在线重锚池。"""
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
    hyb_cnt = cf_cnt = d77_cnt = d78_cnt = 0

    if hybrid_train_npz and os.path.isfile(hybrid_train_npz):
        hl = load_blunder_policy_anchors(hybrid_train_npz, in_channels=NUM_CHANNELS_V6)
        n_h = len(hl["x"])
        if n_h > 0:
            if n_h > hybrid_sample_limit:
                sel = rng.choice(n_h, size=hybrid_sample_limit, replace=False)
                parts_x.append(hl["x"][sel])
                parts_m.append(hl["mask"][sel])
                parts_pi.append(hl["pi"][sel])
                hyb_cnt = int(len(sel))
            else:
                parts_x.append(hl["x"])
                parts_m.append(hl["mask"])
                parts_pi.append(hl["pi"])
                hyb_cnt = int(n_h)

    if cf_npz and os.path.isfile(cf_npz):
        cf_loaded = load_blunder_policy_anchors(cf_npz, in_channels=NUM_CHANNELS_V6)
        cf_cnt = int(len(cf_loaded["x"]))
        if cf_cnt > 0:
            for _ in range(2):
                parts_x.append(cf_loaded["x"])
                parts_m.append(cf_loaded["mask"])
                parts_pi.append(cf_loaded["pi"])

    for d_path, tag in ((disagree_v77_npz, "v77"), (disagree_v78_npz, "v78")):
        if d_path and os.path.isfile(d_path):
            dl = load_blunder_policy_anchors(d_path, in_channels=NUM_CHANNELS_V6)
            cnt = int(len(dl["x"]))
            if cnt > 0:
                for _ in range(2):
                    parts_x.append(dl["x"])
                    parts_m.append(dl["mask"])
                    parts_pi.append(dl["pi"])
                if tag == "v77":
                    d77_cnt = cnt
                else:
                    d78_cnt = cnt

    all_x = np.concatenate(parts_x, axis=0)
    all_m = np.concatenate(parts_m, axis=0)
    all_pi = np.concatenate(parts_pi, axis=0)
    assert float(np.abs(all_x[:, 35]).max()) == 0.0, "V8.1 重锚池 ch35 != 0.0！"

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
        act_scores[i, : len(nz)] = (3.6 * np.log(np.maximum(all_pi[i, nz], 1e-8))).astype(np.float32)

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
        "p4_hybrid_teacher": hyb_cnt,
        "blunder": int(len(bp["x"])),
        "macro": int(len(m_st)),
        "counterfactual_2x": cf_cnt * 2,
        "disagree_v77_2x": d77_cnt * 2,
        "disagree_v78_2x": d78_cnt * 2,
    }


def _blend_avgbn_soup_v8(
    models_and_weights: List[tuple[JunqiNet, float, float]],
    template_pt: str,
    device: str,
) -> JunqiNet:
    """V8 感知同盆地 Avg-BN 模型汤（显式归类 `v8_value_attn_pool` 至价值头权重组）。"""
    out_net = JunqiNet.load_from_file(template_pt, device=device)
    sd_out = copy.deepcopy(out_net.state_dict())
    for k in sd_out:
        if sd_out[k].is_floating_point():
            sd_out[k].zero_()
    val_prefixes = ("value_", "card_value_", "macro_value_", "v8_value_attn_pool")
    for net_i, w_body, w_val in models_and_weights:
        sd_i = net_i.state_dict()
        for k in sd_out:
            if k in sd_i and sd_out[k].is_floating_point() and sd_out[k].shape == sd_i[k].shape:
                w = w_val if any(k.startswith(pfx) for pfx in val_prefixes) else w_body
                sd_out[k].add_(sd_i[k].to(sd_out[k].device) * float(w))
    out_net.load_state_dict(sd_out)
    out_net.eval()
    return out_net


def calibrate_value_bypass_v8(
    model: JunqiNet,
    p1_74_dir: str,
    cf_npz: str,
    device: str,
) -> None:
    """V8 感知价值旁路单调精校（冻结主干与全部策略头，完整携带动态边图与 v8_value_attn_pool）。"""
    tr_sb = build_macro_contrastive_tensors(n_groups=520, seed=202681)
    p1_tr = load_p1_arrays(p1_74_dir, "train")
    p1_va = load_p1_arrays(p1_74_dir, "val")

    base_vh = evaluate_value_health(model, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
    best_sc = float(base_vh.get("auc") or 0.0) * 1.6 + float(base_vh["balanced_acc"]) * 0.8 - float(base_vh["mae"])
    best_sd = copy.deepcopy(model.state_dict())

    val_tunable = ("macro_value_head", "card_value_head", "v8_value_attn_pool")
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(val_tunable)
    opt_v = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.6e-4, weight_decay=2e-3)

    p1_hw = np.zeros((len(p1_tr["y"]), 3), dtype=np.float32)
    p1_hw[np.arange(len(p1_tr["y"])), p1_tr["y"].astype(np.int64)] = 1.0
    v_parts_x = [p1_tr["x"][:36000], tr_sb["states"]]
    v_parts_w = [p1_hw[:36000], tr_sb["soft_wdl"]]
    if cf_npz and os.path.isfile(cf_npz):
        with np.load(cf_npz) as d:
            if "empirical_wdl" in d:
                cf_vx = d["states"].astype(np.float32)
                cf_vw = d["empirical_wdl"].astype(np.float32)
                for _ in range(3):
                    v_parts_x.append(cf_vx)
                    v_parts_w.append(cf_vw)

    vx = np.concatenate(v_parts_x, axis=0)
    vw = np.concatenate(v_parts_w, axis=0)
    is_v8 = bool(getattr(model, "use_v8_arch", False))
    model.eval()
    perm_v = np.random.permutation(len(vx))
    for s in range(0, min(len(vx), 36000), 256):
        iv = perm_v[s : s + 256]
        if len(iv) < 64:
            break
        xb_v = torch.from_numpy(vx[iv]).float().to(device)
        wb_v = torch.from_numpy(vw[iv]).float().to(device)
        opt_v.zero_grad(set_to_none=True)
        with torch.no_grad():
            dyn_v = compute_v8_dynamic_edges_torch(xb_v) if is_v8 else None
            feat_v = model._extract_features(xb_v, dyn_edges=dyn_v)
            bsc = model.value_scalar(state_scalars(xb_v)) if model.scalar_skip else 0.0
            sp_v = model.value_head(feat_v)
        vl = (
            sp_v
            + bsc
            + model.card_value_head(card_counting_scalars(xb_v))
            + model.macro_value_head(macro_wdl_scalars(xb_v))
            + model.value_logit_adj
        )
        if is_v8:
            vl = vl + model.v8_value_attn_pool(feat_v)
        lpr = F.log_softmax(vl, dim=-1)
        sm_w = 0.95 * wb_v + 0.05 / 3.0
        lv = -(sm_w * lpr).sum(dim=-1).mean()
        lv.backward()
        opt_v.step()

    model.eval()
    post_vh = evaluate_value_health(model, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
    post_sc = float(post_vh.get("auc") or 0.0) * 1.6 + float(post_vh["balanced_acc"]) * 0.8 - float(post_vh["mae"])
    if post_vh["collapse_warning"] or post_sc < best_sc:
        model.load_state_dict(best_sd)
    model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 77 — P3 V8.1 Strong-Pool + d=4 Expert + p4_hybrid Re-Anchor RL")
    ap.add_argument("--tag", default="V8.1")
    ap.add_argument("--base", default="models/v8_0_74ch_hybrid_distill.pt")
    ap.add_argument("--work-dir", default="models_v8_1_rl")
    ap.add_argument("--out", default="models/v8_1_74ch_v8_rl.pt")
    ap.add_argument("--report", default="reports/v8_1_74ch_v8_rl_train.json")
    ap.add_argument("--hybrid-train", default="datasets/p2_teacher_v8_hybrid_74ch/train.npz")
    ap.add_argument("--hybrid-val", default="datasets/p2_teacher_v8_hybrid_74ch/val.npz")
    ap.add_argument("--anchor-out", default="datasets/v8_1_hybrid_reanchor_74ch.npz")
    ap.add_argument("--cf-npz", default="datasets/v7_2_counterfactual_forks_74ch.npz")
    ap.add_argument("--disagree-v77", default="datasets/v7_7_disagreement_anchors_74ch.npz")
    ap.add_argument("--disagree-v78", default="datasets/v7_8_disagreement_anchors_74ch.npz")
    ap.add_argument("--midgame-jsonl", default="datasets/v7_2_real_midgame_forks.jsonl")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--games", type=int, default=36)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--focal-sims", type=int, default=128)
    ap.add_argument("--focal-prob", type=float, default=0.36)
    ap.add_argument("--expert-depth", type=int, default=4)
    ap.add_argument("--expert-time-ms", type=int, default=90)
    ap.add_argument("--branch-prob", type=float, default=0.05)
    ap.add_argument("--speed-tiebreak", type=float, default=0.004)
    ap.add_argument("--contempt-levels", default="0.0,0.16,0.28")
    ap.add_argument("--lr", type=float, default=2.2e-5)
    ap.add_argument("--kl-weight", type=float, default=0.30)
    ap.add_argument("--swa-k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if os.path.abspath(args.out) in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁覆盖受保护模型权重 {args.out}")
    if os.path.abspath(args.out) == os.path.abspath(args.base):
        raise RuntimeError(f"安全拦截：输出路径不可等于基座路径 {args.base}")

    assert ensure_default_nnue_loaded(), "Failed to load active NNUE"
    if os.path.isfile(args.midgame_jsonl):
        os.environ["JUNQI_MIDGAME_STARTS_JSONL"] = os.path.abspath(args.midgame_jsonl)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed % (2 ** 31))

    anc_stats = build_v8_hybrid_reanchor_npz(
        args.hybrid_train,
        "datasets/blunder_anchor_v6_merged_74ch/train.npz",
        args.cf_npz,
        args.disagree_v77,
        args.disagree_v78,
        args.anchor_out,
        hybrid_sample_limit=5000,
        macro_groups=600,
        seed=args.seed,
    )
    print(f"[{args.tag}-RL] p4_hybrid 协同重锚池就绪: {anc_stats}", flush=True)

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

    # 纯强手 Tier-S 对手池（彻底剪除 V5.1..V7.4 弱代）
    pool_dir = os.path.join(args.work_dir, "pool")
    if os.path.isdir(pool_dir) and done_epochs == 0:
        shutil.rmtree(pool_dir)
    os.makedirs(pool_dir, exist_ok=True)
    tier_s_specs = [
        ("models/v7_5_74ch_wdl_rl.pt", "pool_01_v7_5.pt"),
        ("models/v7_7_74ch_wdl_rl.pt", "pool_02_v7_7.pt"),
        ("models/v7_8_74ch_wdl_rl.pt", "pool_03_v7_8.pt"),
        (args.base, "pool_04_v8_0.pt"),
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
    print(f"[{args.tag}-RL] 纯强手 Tier-S 对手池已就绪 (零 V5.1..V7.4 弱代): {seeded_pool}", flush=True)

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
            micro_prob=0.12,
            curriculum_prob=0.04,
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
            blunder_policy_mix=0.25,
            tactical_leaf_qsearch=True,
            snapshot_every=1,
            rep_trip_limit=0.30,
            rep_consec_limit=0.20,
            official_rules=True,
            elite_expert=True,
            expert_depth=args.expert_depth,
            expert_time_ms=args.expert_time_ms,
            pool_max_recent=5,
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

    calibrate_value_bypass_v8(swa_pure, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    pure_pt = os.path.join(args.work_dir, "_cand_swa_pure_avgbn.pt")
    swa_pure.save(pure_pt)

    # 2. 55/45 同盆地轨迹汤（与 V8.0 基座同架构同盆地融合）
    wise55 = _blend_avgbn_soup_v8(
        [(swa_pure, 0.55, 0.45), (anchor_base, 0.45, 0.55)],
        template_pt=pure_pt,
        device=device,
    )
    calibrate_value_bypass_v8(wise55, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    wise55_pt = os.path.join(args.work_dir, "_cand_wise55_avgbn.pt")
    wise55.save(wise55_pt)

    # 3. 35/65 稳健轨迹汤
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

    print(f"[{args.tag}-RL] 内部三候选联合选拔（p1_val + hybrid_val + gumbel48 v2.1/v3 + 12g 全盘复式）...", flush=True)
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
        comp = round(0.55 * gm_v2a + 0.35 * gm_v3 + 10.0 * float(hv_va.get("top1_near_opt_rate", 0.0)), 3)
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
        and cand_metrics[top2_tag]["gumbel48_v2_1"] >= cand_metrics[top1_tag]["gumbel48_v2_1"] - 1.2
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
        "stage": f"Batch 77 — P3 {args.tag} Strong-Pool Tier-S + d={args.expert_depth}/{args.expert_time_ms}ms Expert + p4_hybrid Re-Anchor RL",
        "tag": args.tag,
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
        "expert_depth": int(args.expert_depth),
        "expert_time_ms": int(args.expert_time_ms),
        "lr": float(args.lr),
        "policy_kl_weight": float(args.kl_weight),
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
