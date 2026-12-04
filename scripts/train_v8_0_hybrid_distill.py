"""Batch 77 — V8.0 动态盘面边图架构换代 + `p4_hybrid` C++ 根搜策略协同蒸馏管线 (`models/v8_0_74ch_hybrid_distill.pt`)。

阶段归属：P2 / P4（V8 架构升维 + p4_hybrid 根搜教师协同蒸馏 + 4 头注意力价值池化精校）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §5 P2

核心升级：
1. Step-0 严格零扰动热启动 `JunqiNet(..., use_v8_arch=True)` 自现役霸主 `models/v7_5_74ch_wdl_rl.pt`：
   - 激活实时纯公共动态边图 `[B, 60, 60, 4]`（无阻断直线铁道、工兵拐弯铁道、1 步交战收益、入营/邻营辐射）；
   - 注入原有 3 层注意力动态边偏置 + 2 层 8 头全盘动态边图交互块 (`v8_global_attn`)；
   - 启用动态边图条件策略精修头 (`v8_edge_policy_head`) 与 4 头注意力全局价值池化 (`v8_value_attn_pool`)；
   - 启动时断言 `max_policy_diff == 0.0` 且 `max_value_diff == 0.0`（零退化起点）。
2. 三源协同蒸馏（全部严格 `world=None` / `ch35 == 0.0` / 冻结 `canonical_test` 零触碰）：
   - 源 A：`datasets/p2_teacher_v8_hybrid_74ch/train.npz`（`p4_hybrid(V7.5 + NNUE_BEST, d=4..5)` 走廊精确 Top-7 + Bottom-3 根搜教师，2x 权重）；
   - 源 B：`datasets/p1_v7_74ch/train.npz` 人类高手胜方与劣势守和方优势流；
   - 源 C：`blunder_anchor_v6_merged_74ch` (2x) + `v7_2_counterfactual_forks` (3x) + `v7_7/v7_8` 新鲜高分歧错题 (2x) + `strategic_sandbox` 四大宏观母题 (3x)。
3. 三阶段冻结 BN 差异化调度：
   - Stage 1（新 V8 模块暖身）：冻结 V7.5 主干与全部旧 BN，仅训练新增 `v8_*` 与 `macro_policy_ctx`；
   - Stage 2（主干上层 + V8 全模块联合余弦蒸馏）：冻结旧 BN 统计量防分布漂移，施加对 V7.5 信任域 KL 与 Listwise Margin DPO；
   - Stage 3（V8 四头注意力价值池 + 宏观/记牌 WDL 联合精校）：冻结主干与策略头，严守 `p1_val` 单调健康门控，单次盲测冻结 `p1_test`。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.blunder_attribution import _comparable_score
from junqi.encoder import NUM_CHANNELS_V6
from junqi.net import JunqiNet, card_counting_scalars, macro_wdl_scalars, state_scalars
from junqi.state import WIN_SCORE
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays, value_health_metrics
from junqi.v6_tactical_planes import compute_v8_dynamic_edges_torch, upgrade_62ch_to_74ch_np
from scripts.train_v7_0_wdl_macro import (
    _compute_listwise_dpo_loss,
    _freeze_bn_stats,
    _prepare_teacher_or_blunder_74ch,
    build_human_advantage_macro_stream,
    evaluate_hard_npz,
    evaluate_macro_val_suite,
)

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
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed % (2 ** 31))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed % (2 ** 31))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_hybrid_teacher_stream(
    npz_path: str,
    *,
    device: str,
    tau_normal: float = 9.5,
    blunder_ev_gap: float = 28.0,
    human_macro_gap: float = 32.0,
    human_blend: float = 0.28,
) -> Dict[str, np.ndarray]:
    """解析 `p2_teacher_v8_hybrid_74ch`（p4_hybrid Top-7 + Bottom-3 软策略与校准 WDL）。"""
    with np.load(npz_path) as d:
        raw_states = d["states"].astype(np.float32)
        assert float(np.abs(raw_states[:, 35]).max()) == 0.0, f"致命违规：{npz_path} ch35 != 0.0！"
        masks = d["masks"].astype(bool)
        h_acts = d["human_actions"].astype(np.int64) if "human_actions" in d.files else np.full(len(raw_states), -1, dtype=np.int64)
        val_cls = d["val_classes"].astype(np.int64) if "val_classes" in d.files else np.full(len(raw_states), -1, dtype=np.int64)
        has_val = d["has_values"].astype(bool) if "has_values" in d.files else np.zeros(len(raw_states), dtype=bool)
        t_idx = d["teacher_act_indices"].astype(np.int64)
        t_sc = d["teacher_act_scores"].astype(np.float64)
        t_best_raw = d["teacher_best_score"].astype(np.float64)
        t_wdl = d["teacher_root_wdl"].astype(np.float32) if "teacher_root_wdl" in d.files else None
        t_depth = d["teacher_depth_reached"].astype(np.int32) if "teacher_depth_reached" in d.files else np.full(len(raw_states), 2, dtype=np.int32)

    states_74 = (
        raw_states
        if raw_states.shape[1] == NUM_CHANNELS_V6
        else upgrade_62ch_to_74ch_np(raw_states, device=device)
    )
    n = len(states_74)
    pi_arr = np.zeros((n, 3650), dtype=np.float32)
    blunder_mask = np.zeros((n, 3650), dtype=bool)
    best_idx = np.zeros(n, dtype=np.int64)
    dpo_margin = np.zeros(n, dtype=np.float32)
    has_dpo = np.zeros(n, dtype=bool)
    soft_wdl = np.zeros((n, 3), dtype=np.float32)
    keep: List[int] = []

    for i in range(n):
        if int(t_depth[i]) <= 0:
            continue
        valid = t_idx[i] >= 0
        ia = t_idx[i, valid]
        sa = t_sc[i, valid]
        if len(ia) == 0:
            continue
        masks[i, ia] = True

        comp_scores = np.array([_comparable_score(float(x)) for x in sa], dtype=np.float64)
        top_pos = int(np.argmax(comp_scores))
        top_act = int(ia[top_pos])
        top_comp = float(comp_scores[top_pos])
        best_idx[i] = top_act

        is_mate_band = abs(float(sa[top_pos])) >= WIN_SCORE * 0.5
        tau = 1.2 if is_mate_band else (11.5 if int(t_depth[i]) == 1 else max(7.5, tau_normal - 1.0))
        shifted = np.clip((comp_scores - top_comp) / tau, -50.0, 0.0)
        exps = np.exp(shifted)
        probs = (exps / max(1e-12, float(exps.sum()))).astype(np.float32)
        pi_arr[i, ia] = probs

        # 若有胜/和方人类着法且与 p4_hybrid 顶级解分差在宏观容差内，轻度融合保留棋感多样性
        ha = int(h_acts[i])
        vc_i = int(val_cls[i]) if has_val[i] else -1
        if (not is_mate_band) and ha >= 0 and masks[i, ha] and vc_i in (0, 1):
            match_pos = np.where(ia == ha)[0]
            if len(match_pos) > 0 and (top_comp - float(comp_scores[match_pos[0]])) <= human_macro_gap:
                pi_arr[i] *= (1.0 - human_blend)
                pi_arr[i, ha] += human_blend

        gaps = top_comp - comp_scores
        bad_locs = np.where(gaps >= blunder_ev_gap)[0]
        if len(bad_locs) > 0:
            bad_acts = ia[bad_locs]
            blunder_mask[i, bad_acts] = True
            has_dpo[i] = True
            min_gap = float(np.min(gaps[bad_locs]))
            dpo_margin[i] = min(3.40, max(0.95, min_gap / 22.0))

        # 构造校准软 WDL：若同时有真实终局真值与 p4_hybrid 根搜分，融合两者
        if float(t_best_raw[i]) >= WIN_SCORE * 0.5:
            search_wdl = np.array([0.96, 0.03, 0.01], dtype=np.float32)
        elif float(t_best_raw[i]) <= -WIN_SCORE * 0.5:
            search_wdl = np.array([0.01, 0.03, 0.96], dtype=np.float32)
        else:
            t_ev = math.tanh(float(np.clip(t_best_raw[i], -800.0, 800.0)) / 185.0)
            p_d = 0.45 * (1.0 - 0.85 * abs(t_ev))
            p_w = max(0.0, 0.5 * (1.0 - p_d + t_ev))
            p_l = max(0.0, 1.0 - p_d - p_w)
            search_wdl = np.array([p_w, p_d, p_l], dtype=np.float32)

        if t_wdl is not None:
            rw = np.clip(t_wdl[i], 0.0, 1.0)
            rw_s = float(rw.sum())
            rw = rw / rw_s if rw_s > 1e-6 else search_wdl
            base_w = 0.55 * search_wdl + 0.45 * rw
        else:
            base_w = search_wdl

        if has_val[i] and val_cls[i] in (0, 1, 2):
            hard_w = np.zeros(3, dtype=np.float32)
            hard_w[int(val_cls[i])] = 1.0
            soft_wdl[i] = 0.65 * hard_w + 0.35 * base_w
        else:
            soft_wdl[i] = base_w

        keep.append(i)

    ka = np.array(keep, dtype=np.int64)
    return {
        "states": states_74[ka],
        "masks": masks[ka],
        "pi": pi_arr[ka],
        "best_idx": best_idx[ka],
        "blunder_mask": blunder_mask[ka],
        "dpo_margin": dpo_margin[ka],
        "has_dpo": has_dpo[ka],
        "soft_wdl": soft_wdl[ka],
        "is_blunder": np.zeros(len(ka), dtype=bool),
    }


def _load_optional_anchor_stream(npz_path: str, device: str, blunder_ev_gap: float = 18.0) -> Dict[str, np.ndarray] | None:
    if not npz_path or not os.path.isfile(npz_path):
        return None
    return _prepare_teacher_or_blunder_74ch(
        npz_path, device=device, blunder_ev_gap=blunder_ev_gap, is_hard_bank=True
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 77 — V8.0 Dynamic-Edge Arch + p4_hybrid Root-Search Co-Distill")
    ap.add_argument("--base", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--p1-74-dir", default="datasets/p1_v7_74ch")
    ap.add_argument("--hybrid-teacher-dir", default="datasets/p2_teacher_v8_hybrid_74ch")
    ap.add_argument("--blunder-anchor", default="datasets/blunder_anchor_v6_merged_74ch/train.npz")
    ap.add_argument("--cf-npz", default="datasets/v7_2_counterfactual_forks_74ch.npz")
    ap.add_argument("--disagree-v77", default="datasets/v7_7_disagreement_anchors_74ch.npz")
    ap.add_argument("--disagree-v78", default="datasets/v7_8_disagreement_anchors_74ch.npz")
    ap.add_argument("--blunder-val", default="datasets/blunder_bank_w3_apk_clock_62ch/val.npz")
    ap.add_argument("--out", default="models/v8_0_74ch_hybrid_distill.pt")
    ap.add_argument("--report", default="reports/v8_0_74ch_hybrid_distill_train.json")
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--joint-epochs", type=int, default=5)
    ap.add_argument("--value-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--dpo-weight", type=float, default=0.55)
    ap.add_argument("--anchor-kl-weight", type=float, default=0.14)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    if os.path.abspath(args.out) in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁覆盖受保护基线模型 {args.out}")

    _set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    hybrid_tr_npz = os.path.join(args.hybrid_teacher_dir, "train.npz")
    hybrid_va_npz = os.path.join(args.hybrid_teacher_dir, "val.npz")
    assert os.path.isfile(hybrid_tr_npz) and os.path.isfile(hybrid_va_npz), f"缺少 p4_hybrid 教师集: {args.hybrid_teacher_dir}"

    # 1. Step-0 零扰动热启动 V8.0 (use_v8_arch=True)
    print(f"[V8.0-Distill] 加载现役霸主基座: {args.base} (device={device}) ...", flush=True)
    anchor_net = JunqiNet.load_from_file(args.base, device=device)
    anchor_net.eval()
    for p in anchor_net.parameters():
        p.requires_grad = False

    v8_net = JunqiNet(
        in_channels=NUM_CHANNELS_V6,
        num_blocks=len(anchor_net.blocks),
        channels=anchor_net.in_conv[0].out_channels,
        scalar_skip=anchor_net.scalar_skip,
        attn_blocks=anchor_net.attn_blocks,
        attn_heads=anchor_net.attn_heads,
        use_pointer_policy=True,
        use_card_scalars=True,
        ptr_dim=anchor_net.ptr_dim,
        use_macro_wdl=True,
        use_v8_arch=True,
    ).to(device)
    JunqiNet.load_state_dict_into(v8_net, anchor_net.state_dict())

    n_params_base = sum(p.numel() for p in anchor_net.parameters())
    n_params_v8 = sum(p.numel() for p in v8_net.parameters())
    print(
        f"[V8.0-Distill] 参数量升级: V7.5={n_params_base:,} -> V8.0={n_params_v8:,} "
        f"(+{n_params_v8 - n_params_base:,} 动态边图交互与价值池化参数)",
        flush=True,
    )

    # 2. 构建多源零泄漏协同蒸馏池
    p1_train_74 = load_p1_arrays(args.p1_74_dir, "train")
    p1_val_74 = load_p1_arrays(args.p1_74_dir, "val")
    assert float(np.abs(p1_train_74["x"][:, 35]).max()) == 0.0

    tr_hybrid = _prepare_hybrid_teacher_stream(hybrid_tr_npz, device=device)
    tr_human_macro = build_human_advantage_macro_stream(
        os.path.join(args.p1_74_dir, "train.npz"), anchor_net, device=device, max_samples=22000, seed=args.seed
    )
    tr_blunder = _prepare_teacher_or_blunder_74ch(
        args.blunder_anchor, device=device, blunder_ev_gap=18.0, is_hard_bank=True
    )
    tr_cf = _load_optional_anchor_stream(args.cf_npz, device=device, blunder_ev_gap=16.0)
    tr_d77 = _load_optional_anchor_stream(args.disagree_v77, device=device, blunder_ev_gap=18.0)
    tr_d78 = _load_optional_anchor_stream(args.disagree_v78, device=device, blunder_ev_gap=18.0)
    tr_macro_sb = build_macro_contrastive_tensors(n_groups=900, seed=args.seed + 101)
    va_macro_sb = build_macro_contrastive_tensors(n_groups=260, seed=args.seed + 909)

    # 严格校验 Step-0 零扰动等价
    v8_net.eval()
    with torch.no_grad():
        xb0 = torch.from_numpy(va_macro_sb["states"][:32]).to(device)
        mb0 = torch.from_numpy(va_macro_sb["masks"][:32]).to(device)
        p_a, v_a = anchor_net(xb0, legal_mask=mb0)
        p_8, v_8 = v8_net(xb0, legal_mask=mb0)
        dp = float((p_a - p_8).abs().max().item())
        dv = float((v_a - v_8).abs().max().item())
    print(f"[V8.0-Distill] Step-0 零扰动校验: max_policy_diff={dp:.2e}, max_value_diff={dv:.2e}", flush=True)
    assert dp == 0.0 and dv == 0.0, f"V8.0 Step-0 零扰动校验失败: dp={dp}, dv={dv}"

    base_hyb_val = evaluate_hard_npz(anchor_net, hybrid_va_npz, device=device)
    base_macro_val = evaluate_macro_val_suite(anchor_net, va_macro_sb, device=device)
    base_blunder_val = evaluate_hard_npz(anchor_net, args.blunder_val, device=device)
    print(
        f"[V8.0-Distill] V7.5 起点基准:\n"
        f"  hybrid_val : {base_hyb_val}\n"
        f"  blunder_val: {base_blunder_val}\n"
        f"  macro_val  : {base_macro_val}",
        flush=True,
    )

    common_keys = ("states", "masks", "pi", "best_idx", "blunder_mask", "dpo_margin", "has_dpo", "soft_wdl", "is_blunder")
    streams = [
        ("hybrid_2x", tr_hybrid, 2),
        ("human_adv", tr_human_macro, 1),
        ("blunder_3x", tr_blunder, 3),
        ("macro_3x", tr_macro_sb, 3),
    ]
    if tr_cf is not None:
        streams.append(("cf_3x", tr_cf, 3))
    if tr_d77 is not None:
        streams.append(("disagree_v77_2x", tr_d77, 2))
    if tr_d78 is not None:
        streams.append(("disagree_v78_2x", tr_d78, 2))

    merged: Dict[str, np.ndarray] = {}
    stream_summary: Dict[str, int] = {}
    for k in common_keys:
        parts = []
        for s_tag, s_dict, mult in streams:
            for _ in range(mult):
                parts.append(s_dict[k])
            if k == "states":
                stream_summary[s_tag] = int(len(s_dict["states"]) * mult)
        merged[k] = np.concatenate(parts, axis=0)

    n_total = len(merged["states"])
    assert float(np.abs(merged["states"][:, 35]).max()) == 0.0, "合并策略池检测到暗子泄漏！"
    print(f"[V8.0-Distill] 多源协同蒸馏池就绪: N={n_total:,} | 明细={stream_summary}", flush=True)

    history: List[Dict[str, Any]] = []

    def _score_val_metrics(h_ev: Dict[str, float], b_ev: Dict[str, float], m_ev: Dict[str, float]) -> float:
        return (
            h_ev["top1_near_opt_rate"] * 100.0
            + (1.0 - h_ev["blunder_rate_25"]) * 80.0
            - h_ev["mean_regret"] * 0.45
            + b_ev["top1_near_opt_rate"] * 40.0
            + (1.0 - b_ev["blunder_rate_25"]) * 65.0
            - b_ev["mean_regret"] * 0.25
            + m_ev["macro_good_rate"] * 50.0
            + (1.0 - m_ev["macro_bad_rate"]) * 35.0
        )

    def _run_policy_epoch(opt: torch.optim.Optimizer, stage_tag: str) -> Dict[str, Any]:
        v8_net.train()
        _freeze_bn_stats(v8_net)
        perm = np.random.permutation(n_total)
        bs = int(args.batch_size)
        steps = 0
        ce_sum = dpo_sum = kl_sum = v_sum = 0.0

        for s in range(0, n_total, bs):
            idx = perm[s : s + bs]
            if len(idx) < 32:
                continue
            xb = torch.from_numpy(merged["states"][idx]).to(device)
            mb = torch.from_numpy(merged["masks"][idx]).to(device)
            pib = torch.from_numpy(merged["pi"][idx]).to(device)
            bib = torch.from_numpy(merged["best_idx"][idx]).to(device)
            bmb = torch.from_numpy(merged["blunder_mask"][idx]).to(device)
            dmb = torch.from_numpy(merged["dpo_margin"][idx]).to(device)
            hdb = torch.from_numpy(merged["has_dpo"][idx]).to(device)
            swb = torch.from_numpy(merged["soft_wdl"][idx]).to(device)
            ibb = torch.from_numpy(merged["is_blunder"][idx]).to(device)

            opt.zero_grad(set_to_none=True)
            logits, vlg = v8_net(xb, legal_mask=mb)
            log_p = F.log_softmax(logits, dim=-1)
            ce_per = -(pib * log_p).sum(dim=-1)
            row_w = torch.where(ibb, torch.full_like(ce_per, 1.20), torch.ones_like(ce_per))
            p_ce = (ce_per * row_w).mean()

            dpo_l = _compute_listwise_dpo_loss(logits, bib, bmb, dmb, hdb, beta=1.45)

            with torch.no_grad():
                anc_lg, _ = anchor_net(xb, legal_mask=mb)
                anc_p = F.softmax(anc_lg, dim=-1)
            kl_anc = F.kl_div(log_p, anc_p, reduction="batchmean")

            # 策略阶段严格解耦价值头（v_ce=0），杜绝合成搜索分污染 V7.5 真实人类复盘 WDL 校准！
            loss = p_ce + float(args.dpo_weight) * dpo_l + float(args.anchor_kl_weight) * kl_anc
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in v8_net.parameters() if p.requires_grad], max_norm=2.0)
            opt.step()

            ce_sum += float(p_ce.item())
            dpo_sum += float(dpo_l.item())
            kl_sum += float(kl_anc.item())
            v_sum += 0.0
            steps += 1

        v8_net.eval()
        h_ev = evaluate_hard_npz(v8_net, hybrid_va_npz, device=device)
        b_ev = evaluate_hard_npz(v8_net, args.blunder_val, device=device)
        m_ev = evaluate_macro_val_suite(v8_net, va_macro_sb, device=device)
        sel = _score_val_metrics(h_ev, b_ev, m_ev)
        rec = {
            "stage": stage_tag,
            "ce": round(ce_sum / max(1, steps), 4),
            "dpo": round(dpo_sum / max(1, steps), 4),
            "kl_v7_5": round(kl_sum / max(1, steps), 4),
            "v_ce": round(v_sum / max(1, steps), 4),
            "val_hybrid": h_ev,
            "val_blunder": b_ev,
            "val_macro": m_ev,
            "sel_score": round(sel, 3),
        }
        print(
            f"[{stage_tag}] ce={rec['ce']:.4f} dpo={rec['dpo']:.4f} kl={rec['kl_v7_5']:.4f} | "
            f"hyb_top1={h_ev['top1_near_opt_rate']:.4f} hyb_bl25={h_ev['blunder_rate_25']:.4f} reg={h_ev['mean_regret']:.2f} | "
            f"bl25={b_ev['blunder_rate_25']:.4f} | macro={m_ev['macro_good_rate']:.4f}/{m_ev['macro_bad_rate']:.4f} | sel={sel:.2f}",
            flush=True,
        )
        history.append(rec)
        return rec

    # ---------------- Stage 1: 冻结 V7.5 主干与全部价值头，预热全新 V8 动态边图策略/交互模块 ----------------
    v8_new_pol_prefixes = ("v8_dyn_attn_biases", "v8_global_attn", "v8_edge_policy_head", "macro_policy_ctx")
    for name, p in v8_net.named_parameters():
        p.requires_grad = name.startswith(v8_new_pol_prefixes)
    opt_warm = torch.optim.AdamW(
        [p for p in v8_net.parameters() if p.requires_grad], lr=2.8e-4, weight_decay=3.0e-4
    )
    sched_warm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_warm, T_max=max(1, args.warmup_epochs), eta_min=8.0e-5)

    best_pol_score = _score_val_metrics(base_hyb_val, base_blunder_val, base_macro_val)
    best_pol_sd = copy.deepcopy(v8_net.state_dict())
    best_pol_stage = "base_v7_5"
    for ep in range(1, args.warmup_epochs + 1):
        rec = _run_policy_epoch(opt_warm, f"WarmupV8-{ep}/{args.warmup_epochs}")
        sched_warm.step()
        if rec["sel_score"] > best_pol_score:
            best_pol_score = rec["sel_score"]
            best_pol_sd = copy.deepcopy(v8_net.state_dict())
            best_pol_stage = rec["stage"]

    # ---------------- Stage 2: 温和差异化联合微调（冻结全部价值头与旧 BN，仅精修 V8 交互 + 策略头 + 上层主干） ----------------
    v8_net.load_state_dict(best_pol_sd)
    n_blocks = len(v8_net.blocks)
    mid_split = n_blocks // 2
    v8_params, mid_head_params, trunk_params = [], [], []
    val_frozen_prefixes = ("value_", "card_value_", "macro_value_", "v8_value_attn_pool", "aux_head")
    for name, p in v8_net.named_parameters():
        if name.startswith(("in_conv",)) or name.startswith(val_frozen_prefixes):
            p.requires_grad = False
            continue
        if name.startswith("blocks."):
            b_idx = int(name.split(".")[1])
            if b_idx < mid_split:
                p.requires_grad = False
                continue
            p.requires_grad = True
            trunk_params.append(p)
        elif name.startswith(("v8_dyn_attn_biases", "v8_global_attn", "v8_edge_policy_head")):
            p.requires_grad = True
            v8_params.append(p)
        else:
            p.requires_grad = True
            mid_head_params.append(p)

    opt_joint = torch.optim.AdamW(
        [
            {"params": v8_params, "lr": 6.0e-5, "weight_decay": 4.0e-4},
            {"params": mid_head_params, "lr": 2.2e-5, "weight_decay": 3.0e-4},
            {"params": trunk_params, "lr": 1.0e-5, "weight_decay": 4.0e-4},
        ]
    )
    sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=max(1, args.joint_epochs), eta_min=5.0e-6)

    for ep in range(1, args.joint_epochs + 1):
        rec = _run_policy_epoch(opt_joint, f"JointV8-{ep}/{args.joint_epochs}")
        sched_joint.step()
        if rec["sel_score"] > best_pol_score:
            best_pol_score = rec["sel_score"]
            best_pol_sd = copy.deepcopy(v8_net.state_dict())
            best_pol_stage = rec["stage"]

    v8_net.load_state_dict(best_pol_sd)
    print(f"[V8.0-Distill] 策略阶段选型完成: {best_pol_stage} (sel={best_pol_score:.2f})", flush=True)

    # ---------------- Stage 3: 代数解耦 V8 价值精校（严格恢复 V7.5 价值起点 + 强正则防 760 局过拟合） ----------------
    with torch.no_grad():
        v8_net.value_head.load_state_dict(anchor_net.value_head.state_dict())
        v8_net.card_value_head.load_state_dict(anchor_net.card_value_head.state_dict())
        v8_net.macro_value_head.load_state_dict(anchor_net.macro_value_head.state_dict())
        v8_net.value_logit_adj.copy_(anchor_net.value_logit_adj)
        nn.init.zeros_(v8_net.v8_value_attn_pool.proj[-1].weight)
        nn.init.zeros_(v8_net.v8_value_attn_pool.proj[-1].bias)

    for name, p in v8_net.named_parameters():
        p.requires_grad = name.startswith(("v8_value_attn_pool", "macro_value_head", "card_value_head"))

    opt_val = torch.optim.AdamW(
        [
            {"params": list(v8_net.v8_value_attn_pool.parameters()), "lr": 1.5e-4, "weight_decay": 2.0e-2},
            {"params": list(v8_net.macro_value_head.parameters()), "lr": 8.0e-5, "weight_decay": 5.0e-3},
            {"params": list(v8_net.card_value_head.parameters()), "lr": 8.0e-5, "weight_decay": 5.0e-3},
        ]
    )
    sched_val = torch.optim.lr_scheduler.CosineAnnealingLR(opt_val, T_max=max(1, args.value_epochs), eta_min=1.0e-5)

    p1_hard_wdl = np.zeros((len(p1_train_74["y"]), 3), dtype=np.float32)
    p1_hard_wdl[np.arange(len(p1_train_74["y"])), p1_train_74["y"].astype(np.int64)] = 1.0
    sb_x, sb_w = tr_macro_sb["states"], tr_macro_sb["soft_wdl"]
    sb_v = sb_w[:, 0] - sb_w[:, 2]

    # 仅使用真实官方 list.cfg 人类终局 + 2x 宏观相变母题（杜绝合成搜索分冲淡真实人类 WDL 泛化）
    all_vx = np.concatenate([p1_train_74["x"]] + [sb_x] * 2, axis=0)
    all_vw = np.concatenate([p1_hard_wdl] + [sb_w] * 2, axis=0)
    all_vn = np.concatenate([p1_train_74["v"].astype(np.float32)] + [sb_v] * 2, axis=0)
    all_is_sb = np.concatenate(
        [np.zeros(len(p1_train_74["x"]), dtype=bool)] + [np.ones(len(sb_x), dtype=bool)] * 2,
        axis=0,
    )
    n_vx = len(all_vx)
    steps_v = max(160, n_vx // 256)

    v8_net.eval()
    init_vh = evaluate_value_health(v8_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
    init_m_va = evaluate_macro_val_suite(v8_net, va_macro_sb, device=device)
    best_val_sc = (
        float(init_vh.get("auc") or 0.0) * 1.8
        + float(init_vh["balanced_acc"]) * 0.75
        - float(init_vh["mae"]) * 1.15
        - float(init_m_va["macro_wdl_kl"]) * 0.12
        - (2.0 if init_vh["collapse_warning"] else 0.0)
    )
    best_val_sd = copy.deepcopy(v8_net.state_dict())
    print(
        f"[V8.0-ValueCal] Ep 00 (精确恢复 V7.5 价值头) | p1_val: BalAcc={init_vh['balanced_acc']:.4f} AUC={init_vh['auc']:.4f} "
        f"MAE={init_vh['mae']:.4f} | macro_wdl_kl={init_m_va['macro_wdl_kl']:.4f}",
        flush=True,
    )

    for v_ep in range(1, args.value_epochs + 1):
        v8_net.eval()
        v8_net.v8_value_attn_pool.train()
        v8_net.macro_value_head.train()
        v8_net.card_value_head.train()

        perm_v = np.random.permutation(n_vx)
        v_loss_sum = 0.0
        for s_v in range(0, steps_v * 256, 256):
            idx_v = perm_v[s_v : s_v + 256]
            if len(idx_v) < 64:
                break
            xb_v = torch.from_numpy(all_vx[idx_v]).to(device)
            wb_v = torch.from_numpy(all_vw[idx_v]).to(device)
            vnb_v = torch.from_numpy(all_vn[idx_v]).to(device)
            is_sb_b = torch.from_numpy(all_is_sb[idx_v]).to(device)

            opt_val.zero_grad(set_to_none=True)
            with torch.no_grad():
                dyn_v = compute_v8_dynamic_edges_torch(xb_v)
                feat_v = v8_net._extract_features(xb_v, dyn_edges=dyn_v)
                base_sc = v8_net.value_scalar(state_scalars(xb_v)) if v8_net.scalar_skip else 0.0
                sp_v = v8_net.value_head(feat_v)
                _, anc_vl = anchor_net(xb_v)
                anc_p = F.softmax(anc_vl, dim=-1)

            card_v = v8_net.card_value_head(F.dropout(card_counting_scalars(xb_v), p=0.08, training=True))
            macro_v = v8_net.macro_value_head(F.dropout(macro_wdl_scalars(xb_v), p=0.08, training=True))
            v8_pool_v = v8_net.v8_value_attn_pool(F.dropout(feat_v, p=0.22, training=True))
            vl_v = sp_v + base_sc + card_v + macro_v + v8_pool_v + v8_net.value_logit_adj

            log_pr = F.log_softmax(vl_v, dim=-1)
            pr_v = F.softmax(vl_v, dim=-1)
            smooth_w = 0.95 * wb_v + 0.05 / 3.0
            ce_v = -(smooth_w * log_pr).sum(dim=-1).mean()
            mse_v = F.mse_loss(pr_v[:, 0] - pr_v[:, 2], vnb_v)
            non_sb = ~is_sb_b
            trust_kl = (
                F.kl_div(log_pr[non_sb], anc_p[non_sb], reduction="batchmean")
                if bool(non_sb.any())
                else vl_v.new_zeros(())
            )
            pool_l2 = (v8_pool_v ** 2).mean()

            loss_v = 0.60 * ce_v + 0.25 * mse_v + 0.35 * trust_kl + 0.80 * pool_l2
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in v8_net.parameters() if p.requires_grad],
                max_norm=1.2,
            )
            opt_val.step()
            v_loss_sum += float(loss_v.item())

        sched_val.step()
        v8_net.eval()
        vh = evaluate_value_health(v8_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
        m_va = evaluate_macro_val_suite(v8_net, va_macro_sb, device=device)
        sc_v = (
            float(vh.get("auc") or 0.0) * 1.8
            + float(vh["balanced_acc"]) * 0.75
            - float(vh["mae"]) * 1.15
            - float(m_va["macro_wdl_kl"]) * 0.12
            - (2.0 if vh["collapse_warning"] else 0.0)
        )
        print(
            f"[V8.0-ValueCal-{v_ep}/{args.value_epochs}] loss={v_loss_sum/max(1, steps_v):.4f} | "
            f"p1_val: BalAcc={vh['balanced_acc']:.4f} AUC={vh['auc']:.4f} MAE={vh['mae']:.4f} | "
            f"macro_wdl_kl={m_va['macro_wdl_kl']:.4f}",
            flush=True,
        )
        if sc_v > best_val_sc:
            best_val_sc = sc_v
            best_val_sd = copy.deepcopy(v8_net.state_dict())

    v8_net.load_state_dict(best_val_sd)
    v8_net.eval()

    # Stage 3.5: 仅在 p1_val_74 上做 1D 和棋偏置微调（严禁触碰 p1_test）
    with torch.no_grad():
        v8_net.value_logit_adj.zero_()
        raw_vlg = []
        for b in range(0, len(p1_val_74["y"]), 512):
            xs = torch.from_numpy(p1_val_74["x"][b : b + 512]).float().to(device)
            _, vlg = v8_net(xs)
            raw_vlg.append(vlg.cpu().numpy())
        raw_val_logits = np.concatenate(raw_vlg, axis=0)

    base_vh = evaluate_value_health(v8_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
    base_mae = float(base_vh["mae"])
    best_adj = 0.0
    best_cal_sc = -1e9
    for delta_d in np.linspace(-0.08, 0.10, 37):
        shifted = raw_val_logits + np.array([0.0, -float(delta_d), 0.0], dtype=np.float32)
        shifted -= shifted.max(axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / exps.sum(axis=-1, keepdims=True)
        vh = value_health_metrics(probs.argmax(axis=-1), probs[:, 0] - probs[:, 2], p1_val_74["y"], p1_val_74["v"])
        if vh["collapse_warning"] or float(vh["mae"]) > base_mae + 0.002:
            continue
        sc = float(vh["balanced_acc"]) * 0.85 + float(vh.get("auc") or 0.0) * 1.4 - float(vh["mae"]) * 1.0
        if sc > best_cal_sc:
            best_cal_sc = sc
            best_adj = float(delta_d)

    with torch.no_grad():
        v8_net.value_logit_adj.copy_(torch.tensor([0.0, -best_adj, 0.0], device=device))

    # 单次冻结盲测终验
    p1_test_74 = load_p1_arrays(args.p1_74_dir, "test")
    base_test_h = evaluate_value_health(anchor_net, p1_test_74["x"], p1_test_74["y"], p1_test_74["v"], device=device)
    final_test_h = evaluate_value_health(v8_net, p1_test_74["x"], p1_test_74["y"], p1_test_74["v"], device=device)
    ok_test, msg_test = value_acceptance(final_test_h)
    final_hyb_val = evaluate_hard_npz(v8_net, hybrid_va_npz, device=device)
    final_macro_val = evaluate_macro_val_suite(v8_net, va_macro_sb, device=device)
    final_blunder_val = evaluate_hard_npz(v8_net, args.blunder_val, device=device)

    v8_net.save(args.out)
    sha256 = _sha256_file(args.out)
    elapsed = time.perf_counter() - t0

    print(
        f"\n[V8.0-Distill] 完成 (耗时 {elapsed/60:.1f}min) -> {args.out}\n"
        f"  hybrid_val : top1 {base_hyb_val['top1_near_opt_rate']:.4f}->{final_hyb_val['top1_near_opt_rate']:.4f} | "
        f"bl25 {base_hyb_val['blunder_rate_25']:.4f}->{final_hyb_val['blunder_rate_25']:.4f} | "
        f"reg {base_hyb_val['mean_regret']:.2f}->{final_hyb_val['mean_regret']:.2f}\n"
        f"  blunder_val: top1 {base_blunder_val['top1_near_opt_rate']:.4f}->{final_blunder_val['top1_near_opt_rate']:.4f} | "
        f"bl25 {base_blunder_val['blunder_rate_25']:.4f}->{final_blunder_val['blunder_rate_25']:.4f} | "
        f"reg {base_blunder_val['mean_regret']:.2f}->{final_blunder_val['mean_regret']:.2f}\n"
        f"  macro_val  : good {base_macro_val['macro_good_rate']:.4f}->{final_macro_val['macro_good_rate']:.4f} | "
        f"bad {base_macro_val['macro_bad_rate']:.4f}->{final_macro_val['macro_bad_rate']:.4f}\n"
        f"  p1_test    : V7.5(BalAcc={base_test_h['balanced_acc']:.4f} AUC={base_test_h['auc']:.4f} MAE={base_test_h['mae']:.4f}) -> "
        f"V8.0(BalAcc={final_test_h['balanced_acc']:.4f} AUC={final_test_h['auc']:.4f} MAE={final_test_h['mae']:.4f}, accepted={ok_test})",
        flush=True,
    )

    summary = {
        "stage": "Batch 77 — P2/P4 V8.0 Dynamic-Edge Architecture + p4_hybrid Root-Search Co-Distillation",
        "model_out": args.out,
        "sha256": sha256,
        "base_model": args.base,
        "params_base": n_params_base,
        "params_v8": n_params_v8,
        "use_v8_arch": True,
        "stream_counts": stream_summary,
        "selected_policy_stage": best_pol_stage,
        "draw_logit_adj": round(best_adj, 4),
        "elapsed_sec": round(elapsed, 2),
        "base_v7_5_hybrid_val": base_hyb_val,
        "final_v8_0_hybrid_val": final_hyb_val,
        "base_v7_5_blunder_val": base_blunder_val,
        "final_v8_0_blunder_val": final_blunder_val,
        "base_v7_5_macro_val": base_macro_val,
        "final_v8_0_macro_val": final_macro_val,
        "base_v7_5_p1_test_health": base_test_h,
        "final_v8_0_p1_test_health": final_test_h,
        "p1_test_value_accepted": bool(ok_test),
        "p1_test_value_detail": msg_test,
        "history": history,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
