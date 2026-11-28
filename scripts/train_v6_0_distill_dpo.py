"""阶段 C（P2 / P3）V6.0 训练主管线：
74ch 显式纯公共铁道攻防射线平面 Step-0 无损热启动 + 异构分歧难例列表式边距 DPO 蒸馏 + 记牌旁路信任域价值精校。

遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P2

核心技术设计：
1. Step-0 严格零扰动热启动：从现役 RL 冠军 `models/v5_1_62ch_rl.pt` 完整继承 12×128 ResNet +
   3×RailGlobalAttention + BilinearPointerPolicyHead + CardCountingValueBypass，首层卷积新增 12 通道
   `in_conv.0.weight[:, 62:74]` 全零初始化，确保 Step-0 Policy/Value 误差严格为 `0.0`；
2. 三阶段渐进解冻与 BN 锁定 (`_freeze_bn_stats`)：
   - Stage 1（新通道适配器预热）：利用梯度掩码锁死 `in_conv[:, :62]` 与残差主干，仅高学习率预热 `in_conv[:, 62:74]`
     与策略/注意力读出层，让 12 个显式铁道射线/送子禁区/受困告警平面平滑投影入既有特征流形；
   - Stage 2（全主干列表式边距 DPO 协同蒸馏）：融合 `p2_teacher_v6` (44k) + `blunder_bank_w3` (2x) +
     新挖掘 `disagreement_v6_74ch` (3x)，在独立 `teacher_val + blunder907_val + disagree_val` 三重验证集择优；
   - Stage 3（代数解耦记牌旁路价值精校）：锁死主干与 Policy，按 Batch-56 精确代数解耦空间 L2 正则与 `V5.1` 信任域 KL
     在 `p1_train (74ch)` 上精校价值头，仅在 `p1_val` 标定和棋偏置，严禁触碰冻结 `p1_test` 盲测集！
"""
from __future__ import annotations

import argparse
import copy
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
from junqi.net import JunqiNet, card_counting_scalars, state_scalars
from junqi.state import WIN_SCORE
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays, value_health_metrics
from junqi.v6_tactical_planes import upgrade_62ch_to_74ch_np


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed % (2 ** 31))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed % (2 ** 31))


def _freeze_bn_stats(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def _prepare_policy_dataset_74ch(
    npz_path: str,
    *,
    device: str,
    blunder_ev_gap: float = 20.0,
    human_blend: float = 0.10,
    is_hard_bank: bool = False,
) -> Dict[str, np.ndarray]:
    with np.load(npz_path) as d:
        raw_states = d["states"].astype(np.float32)
        assert float(np.abs(raw_states[:, 35]).max()) == 0.0, f"致命违规：{npz_path} ch35 != 0.0！"
        masks = d["masks"].astype(bool)
        h_acts = d["human_actions"].astype(np.int64)
        val_cls = d["val_classes"].astype(np.int64)
        has_val = d["has_values"].astype(bool)
        t_idx = d["teacher_act_indices"].astype(np.int64)
        t_sc = d["teacher_act_scores"].astype(np.float64)
        t_best_raw = d["teacher_best_score"].astype(np.float64)

    states_74 = upgrade_62ch_to_74ch_np(raw_states, device=device)
    assert states_74.shape[1] == NUM_CHANNELS_V6

    n = len(states_74)
    pi_arr = np.zeros((n, 3650), dtype=np.float32)
    blunder_mask = np.zeros((n, 3650), dtype=bool)
    best_idx = np.zeros(n, dtype=np.int64)
    dpo_margin = np.zeros(n, dtype=np.float32)
    has_dpo = np.zeros(n, dtype=bool)
    soft_wdl = np.zeros((n, 3), dtype=np.float32)
    keep: List[int] = []

    for i in range(n):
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
        if is_mate_band:
            tau = 1.2
        elif is_hard_bank:
            tau = 5.0
        else:
            tau = 12.5

        shifted = np.clip((comp_scores - top_comp) / tau, -50.0, 0.0)
        exps = np.exp(shifted)
        probs = (exps / max(1e-12, float(exps.sum()))).astype(np.float32)
        pi_arr[i, ia] = probs

        ha = int(h_acts[i])
        if (not is_hard_bank) and ha >= 0 and masks[i, ha]:
            match_pos = np.where(ia == ha)[0]
            if len(match_pos) > 0 and (top_comp - float(comp_scores[match_pos[0]])) <= 10.0:
                pi_arr[i] *= (1.0 - human_blend)
                pi_arr[i, ha] += human_blend

        gaps = top_comp - comp_scores
        bad_locs = np.where(gaps >= blunder_ev_gap)[0]
        if len(bad_locs) > 0:
            bad_acts = ia[bad_locs]
            blunder_mask[i, bad_acts] = True
            has_dpo[i] = True
            min_gap = float(np.min(gaps[bad_locs]))
            base_m = min(3.25, max(0.85, min_gap / 23.0))
            if is_hard_bank:
                base_m = min(3.50, base_m + 0.35)
            dpo_margin[i] = base_m

        if has_val[i] and val_cls[i] in (0, 1, 2):
            hard_w = np.zeros(3, dtype=np.float32)
            hard_w[int(val_cls[i])] = 1.0
            t_ev = math.tanh(float(np.clip(t_best_raw[i], -800.0, 800.0)) / 185.0)
            p_d = 0.42 * (1.0 - abs(t_ev))
            p_w = max(0.0, 0.5 * (1.0 - p_d + t_ev))
            p_l = max(0.0, 1.0 - p_d - p_w)
            t_wdl = np.array([p_w, p_d, p_l], dtype=np.float32)
            soft_wdl[i] = 0.65 * hard_w + 0.35 * t_wdl
        else:
            if float(t_best_raw[i]) >= WIN_SCORE * 0.5:
                soft_wdl[i] = np.array([0.96, 0.03, 0.01], dtype=np.float32)
            elif float(t_best_raw[i]) <= -WIN_SCORE * 0.5:
                soft_wdl[i] = np.array([0.01, 0.03, 0.96], dtype=np.float32)
            else:
                t_ev = math.tanh(float(np.clip(t_best_raw[i], -800.0, 800.0)) / 185.0)
                p_d = 0.48 * (1.0 - 0.85 * abs(t_ev))
                p_w = max(0.0, 0.5 * (1.0 - p_d + t_ev))
                p_l = max(0.0, 1.0 - p_d - p_w)
                soft_wdl[i] = np.array([p_w, p_d, p_l], dtype=np.float32)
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
        "is_blunder": np.full(len(ka), is_hard_bank, dtype=bool),
    }


@torch.no_grad()
def evaluate_hard_npz(net: JunqiNet, npz_path: str, device: str) -> Dict[str, float]:
    net.eval()
    with np.load(npz_path) as d:
        states = d["states"].astype(np.float32)
        masks = d["masks"].astype(bool)
        t_idx = d["teacher_act_indices"].astype(np.int64)
        t_sc = d["teacher_act_scores"].astype(np.float64)

    n = len(states)
    bs = 256
    chosen = np.zeros(n, dtype=np.int64)
    for s in range(0, n, bs):
        xb = torch.from_numpy(states[s:s + bs]).to(device)
        mb = torch.from_numpy(masks[s:s + bs]).to(device)
        logits, _ = net(xb, legal_mask=mb)
        chosen[s:s + bs] = logits.argmax(dim=-1).cpu().numpy()

    top1_hits = 0
    blunders = 0
    regrets: List[float] = []
    for i in range(n):
        valid = t_idx[i] >= 0
        ia = t_idx[i, valid]
        sa = t_sc[i, valid]
        if len(ia) == 0:
            continue
        comp = np.array([_comparable_score(float(x)) for x in sa], dtype=np.float64)
        best_c = float(comp.max())
        pred = int(chosen[i])
        loc = np.where(ia == pred)[0]
        pred_c = float(comp[loc[0]]) if len(loc) > 0 else float(comp.min())
        reg = min(500.0, max(0.0, best_c - pred_c))
        regrets.append(reg)
        if reg <= 1.5:
            top1_hits += 1
        if reg >= 20.0:
            blunders += 1

    m = max(1, len(regrets))
    return {
        "samples": len(regrets),
        "top1_near_opt_rate": round(top1_hits / m, 4),
        "blunder_rate_20": round(blunders / m, 4),
        "mean_regret": round(float(np.mean(regrets)), 2),
    }


def _compute_listwise_dpo_loss(
    logits: torch.Tensor,
    best_idx: torch.Tensor,
    blunder_mask: torch.Tensor,
    dpo_margin: torch.Tensor,
    has_dpo: torch.Tensor,
    beta: float = 1.4,
) -> torch.Tensor:
    if not bool(has_dpo.any()):
        return logits.new_zeros(())
    sub_logits = logits[has_dpo]
    sub_best = best_idx[has_dpo]
    sub_bmask = blunder_mask[has_dpo]
    sub_margin = dpo_margin[has_dpo]

    l_pos = sub_logits.gather(1, sub_best.unsqueeze(1)).squeeze(1)
    neg_logits = sub_logits.clamp(min=-50.0, max=50.0).masked_fill(~sub_bmask, -1e4)
    l_neg_pool = torch.logsumexp(beta * neg_logits, dim=-1) / beta
    gap = l_pos - l_neg_pool
    return F.softplus(beta * (sub_margin - gap)).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="models/v5_1_62ch_rl.pt")
    parser.add_argument("--teacher-dir", default="datasets/p2_teacher_v6_62ch")
    parser.add_argument("--blunder-dir", default="datasets/blunder_bank_w3_apk_clock_62ch")
    parser.add_argument("--disagree-dir", default="datasets/disagreement_v6_74ch")
    parser.add_argument("--p1-dir", default="datasets/p1_v6_62ch")
    parser.add_argument("--out", default="models/v6_0_distill.pt")
    parser.add_argument("--report", default="reports/v6_0_distill_dpo_train.json")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--joint-epochs", type=int, default=9)
    parser.add_argument("--value-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dpo-weight", type=float, default=0.60)
    parser.add_argument("--dpo-beta", type=float, default=1.45)
    parser.add_argument("--anchor-kl-weight", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    protected = {
        os.path.abspath("models/best.pt"),
        os.path.abspath("models/v3_2_62ch_breakout_best.pt"),
        os.path.abspath("models/v4_0_62ch_rail_attn.pt"),
        os.path.abspath("models/v4_2_62ch_rail_attn.pt"),
        os.path.abspath("models/v5_0_distill.pt"),
        os.path.abspath("models/v5_1_62ch_rl.pt"),
    }
    if os.path.abspath(args.out) in protected:
        raise ValueError(f"严禁覆盖受保护或历史基线模型: {args.out}")

    _set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    print(f"[V6-Train] 加载 V5.1 基座: {args.base} (device={device}) ...", flush=True)
    anchor_net = JunqiNet.load_from_file(args.base, device=device)
    anchor_net.eval()
    for p in anchor_net.parameters():
        p.requires_grad = False

    v6_net = JunqiNet(
        in_channels=NUM_CHANNELS_V6,
        num_blocks=len(anchor_net.blocks),
        channels=anchor_net.in_conv[0].out_channels,
        scalar_skip=anchor_net.scalar_skip,
        attn_blocks=anchor_net.attn_blocks,
        attn_heads=anchor_net.attn_heads,
        use_pointer_policy=True,
        use_card_scalars=True,
        ptr_dim=anchor_net.ptr_dim,
    ).to(device)
    JunqiNet.load_state_dict_into(v6_net, anchor_net.state_dict())

    print("[V6-Train] 正在向量化构建 74ch 强教师池 + 反事实错题库 + 异构分歧难例库 ...", flush=True)
    tr_teacher = _prepare_policy_dataset_74ch(
        os.path.join(args.teacher_dir, "train.npz"), device=device, blunder_ev_gap=22.0, is_hard_bank=False
    )
    va_teacher = _prepare_policy_dataset_74ch(
        os.path.join(args.teacher_dir, "val.npz"), device=device, blunder_ev_gap=22.0, is_hard_bank=False
    )
    tr_blunder = _prepare_policy_dataset_74ch(
        os.path.join(args.blunder_dir, "train.npz"), device=device, blunder_ev_gap=18.0, is_hard_bank=True
    )
    val_blunder_npz = os.path.join(args.blunder_dir, "val.npz")

    disagree_tr_npz = os.path.join(args.disagree_dir, "train.npz")
    disagree_va_npz = os.path.join(args.disagree_dir, "val.npz")
    has_disagree = os.path.isfile(disagree_tr_npz) and os.path.isfile(disagree_va_npz)
    tr_disagree = (
        _prepare_policy_dataset_74ch(disagree_tr_npz, device=device, blunder_ev_gap=16.0, is_hard_bank=True)
        if has_disagree
        else None
    )

    # Step-0 严格零扰动验证
    v6_net.eval()
    with torch.no_grad():
        xb0 = torch.from_numpy(va_teacher["states"][:32]).to(device)
        mb0 = torch.from_numpy(va_teacher["masks"][:32]).to(device)
        p_anc, v_anc = anchor_net(xb0[:, :62], legal_mask=mb0)
        p_v60, v_v60 = v6_net(xb0, legal_mask=mb0)
        diff_p = float((p_anc - p_v60).abs().max().item())
        diff_v = float((v_anc - v_v60).abs().max().item())
    print(f"[V6-Train] Step-0 74ch 热启动零扰动校验: max_policy_diff={diff_p:.2e}, max_value_diff={diff_v:.2e}", flush=True)
    assert diff_p == 0.0 and diff_v == 0.0, "V6 Step-0 热启动未严格归零！"

    base_blunder_eval = evaluate_hard_npz(anchor_net, val_blunder_npz, device)
    base_disagree_eval = evaluate_hard_npz(anchor_net, disagree_va_npz, device) if has_disagree else None
    print(f"[V6-Train] V5.1 基座基准 | blunder907={base_blunder_eval} | disagree_val={base_disagree_eval}", flush=True)

    # 加载 p1_v6_62ch train 与 val 并无损升维至 74ch（严禁在训练或选型期触碰 test！）
    p1_train_raw = load_p1_arrays(args.p1_dir, "train")
    p1_val_raw = load_p1_arrays(args.p1_dir, "val")
    assert float(np.abs(p1_train_raw["x"][:, 35]).max()) == 0.0
    assert float(np.abs(p1_val_raw["x"][:, 35]).max()) == 0.0
    p1_train_74 = {
        "x": upgrade_62ch_to_74ch_np(p1_train_raw["x"], device=device),
        "y": p1_train_raw["y"],
        "v": p1_train_raw["v"],
    }
    p1_val_74 = {
        "x": upgrade_62ch_to_74ch_np(p1_val_raw["x"], device=device),
        "y": p1_val_raw["y"],
        "v": p1_val_raw["v"],
    }

    # 组装融合策略池：44k 强教师 + 2x 历史错题库 + 3x 新挖 V5.1 异构分歧难例库
    merged: Dict[str, np.ndarray] = {}
    for k in tr_teacher:
        parts = [tr_teacher[k], tr_blunder[k], tr_blunder[k]]
        if tr_disagree is not None and len(tr_disagree["states"]) > 0:
            parts.extend([tr_disagree[k], tr_disagree[k], tr_disagree[k]])
        merged[k] = np.concatenate(parts, axis=0)
    n_total = len(merged["states"])
    n_dis = len(tr_disagree["states"]) if tr_disagree is not None else 0
    print(
        f"[V6-Train] 74ch 融合策略池就绪: N={n_total:,} "
        f"(teacher={len(tr_teacher['states']):,}, blunder_2x={2*len(tr_blunder['states']):,}, disagree_3x={3*n_dis:,})",
        flush=True,
    )

    history: List[Dict[str, Any]] = []

    def _run_policy_joint_epoch(
        opt: torch.optim.Optimizer,
        ep_tag: str,
        mask_old_62ch_grad: bool = False,
    ) -> Dict[str, Any]:
        v6_net.train()
        _freeze_bn_stats(v6_net)
        if v6_net.scalar_skip:
            v6_net.value_scalar.eval()

        perm = np.random.permutation(n_total)
        bs = args.batch_size
        sft_sum, dpo_sum, kl_sum, v_sum, steps = 0.0, 0.0, 0.0, 0.0, 0

        for s in range(0, n_total, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            xb = torch.from_numpy(merged["states"][idx]).to(device, non_blocking=True)
            mb = torch.from_numpy(merged["masks"][idx]).to(device, non_blocking=True)
            pib = torch.from_numpy(merged["pi"][idx]).to(device, non_blocking=True)
            best_b = torch.from_numpy(merged["best_idx"][idx]).to(device, non_blocking=True)
            bmask_b = torch.from_numpy(merged["blunder_mask"][idx]).to(device, non_blocking=True)
            dmargin_b = torch.from_numpy(merged["dpo_margin"][idx]).to(device, non_blocking=True)
            hdpo_b = torch.from_numpy(merged["has_dpo"][idx]).to(device, non_blocking=True)
            is_blun_b = torch.from_numpy(merged["is_blunder"][idx]).to(device, non_blocking=True)
            v_wdl_b = torch.from_numpy(merged["soft_wdl"][idx]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits, v_logits, aux_pred = v6_net.forward_with_aux(xb, legal_mask=mb)

            log_p = F.log_softmax(logits, dim=-1).clamp(min=-40.0)
            loss_sft = -(pib * log_p).sum(dim=-1).mean()
            loss_dpo = _compute_listwise_dpo_loss(
                logits, best_b, bmask_b, dmargin_b, hdpo_b, beta=args.dpo_beta
            )

            normal_mask = ~is_blun_b
            if args.anchor_kl_weight > 0.0 and bool(normal_mask.any()):
                with torch.no_grad():
                    anc_logits, _ = anchor_net(xb[normal_mask, :62], legal_mask=mb[normal_mask])
                    anc_p = F.softmax(anc_logits, dim=-1)
                loss_kl = F.kl_div(log_p[normal_mask], anc_p, reduction="batchmean")
            else:
                loss_kl = logits.new_zeros(())

            log_vp = F.log_softmax(v_logits, dim=-1)
            loss_val = -(v_wdl_b * log_vp).sum(dim=-1).mean()
            loss_aux = F.mse_loss(aux_pred, xb[:, 25, 0, 0])

            loss = (
                loss_sft
                + args.dpo_weight * loss_dpo
                + args.anchor_kl_weight * loss_kl
                + 0.30 * loss_val
                + 0.08 * loss_aux
            )
            loss.backward()
            if mask_old_62ch_grad and v6_net.in_conv[0].weight.grad is not None:
                v6_net.in_conv[0].weight.grad[:, :62].zero_()

            torch.nn.utils.clip_grad_norm_(
                [p for p in v6_net.parameters() if p.requires_grad], max_norm=2.5
            )
            opt.step()

            sft_sum += float(loss_sft.item())
            dpo_sum += float(loss_dpo.item())
            kl_sum += float(loss_kl.item())
            v_sum += float(loss_val.item())
            steps += 1

        v6_net.eval()
        with torch.no_grad():
            v_n = len(va_teacher["states"])
            v_hits = 0
            for s in range(0, v_n, 256):
                xvb = torch.from_numpy(va_teacher["states"][s:s + 256]).to(device)
                mvb = torch.from_numpy(va_teacher["masks"][s:s + 256]).to(device)
                lg, _ = v6_net(xvb, legal_mask=mvb)
                preds = lg.argmax(dim=-1).cpu().numpy()
                v_hits += int((preds == va_teacher["best_idx"][s:s + 256]).sum())
            val_teacher_top1 = round(v_hits / max(1, v_n), 4)

        b_eval = evaluate_hard_npz(v6_net, val_blunder_npz, device)
        d_eval = evaluate_hard_npz(v6_net, disagree_va_npz, device) if has_disagree else None
        new_w_norm = round(float(v6_net.in_conv[0].weight[:, 62:74].norm().item()), 4)
        ptr_g = round(float(v6_net.pointer_policy_head.ptr_gate.item()), 4)

        rec: Dict[str, Any] = {
            "stage": ep_tag,
            "sft_loss": round(sft_sum / max(1, steps), 4),
            "dpo_loss": round(dpo_sum / max(1, steps), 4),
            "kl_loss": round(kl_sum / max(1, steps), 4),
            "new_12ch_weight_norm": new_w_norm,
            "ptr_gate": ptr_g,
            "val_teacher_top1": val_teacher_top1,
            "val_blunder": b_eval,
            "val_disagree": d_eval,
        }
        d_str = (
            f" | disagree: top1={d_eval['top1_near_opt_rate']*100:.1f}% blun={d_eval['blunder_rate_20']*100:.1f}%"
            if d_eval is not None
            else ""
        )
        print(
            f"[{ep_tag}] sft={rec['sft_loss']:.4f} dpo={rec['dpo_loss']:.4f} w74_norm={new_w_norm:.3f} | "
            f"teacher_top1={val_teacher_top1*100:.2f}% | "
            f"blun907: top1={b_eval['top1_near_opt_rate']*100:.1f}% blun={b_eval['blunder_rate_20']*100:.1f}% reg={b_eval['mean_regret']:.2f}"
            f"{d_str}",
            flush=True,
        )
        history.append(rec)
        return rec

    # ---------------- Stage 1: 锁死 0..61 既有卷积核与残差块，预热 62..73 新增攻防通道与头部 ----------------
    for name, p in v6_net.named_parameters():
        if name.startswith("value_scalar"):
            p.requires_grad = False
        elif name == "in_conv.0.weight" or name.startswith(
            ("pointer_policy_head", "card_value_head", "attn_layers", "policy_head", "value_head")
        ):
            p.requires_grad = True
        else:
            p.requires_grad = False

    opt_warm = torch.optim.AdamW(
        [
            {"params": [v6_net.in_conv[0].weight], "lr": 1.2e-3, "weight_decay": 1e-4},
            {
                "params": [
                    p for n, p in v6_net.named_parameters()
                    if p.requires_grad and n != "in_conv.0.weight"
                ],
                "lr": 3.5e-4,
                "weight_decay": 1e-4,
            },
        ]
    )
    for ep in range(1, args.warmup_epochs + 1):
        _run_policy_joint_epoch(opt_warm, f"Warmup74ch-{ep}/{args.warmup_epochs}", mask_old_62ch_grad=True)

    # ---------------- Stage 2: 解冻全主干协同精调（in_conv 与浅层温和学习率，注意力与策略头高学习率） ----------------
    for name, p in v6_net.named_parameters():
        p.requires_grad = not name.startswith("value_scalar")

    in_conv_params, early_blk_params, late_blk_params, head_params = [], [], [], []
    n_blocks = len(v6_net.blocks)
    mid_split = n_blocks // 2
    for name, p in v6_net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("in_conv"):
            in_conv_params.append(p)
        elif name.startswith("blocks."):
            b_idx = int(name.split(".")[1])
            if b_idx < mid_split:
                early_blk_params.append(p)
            else:
                late_blk_params.append(p)
        elif name.startswith(("pointer_policy_head", "card_value_head", "attn_layers", "policy_head")):
            head_params.append(p)
        else:
            late_blk_params.append(p)

    opt_joint = torch.optim.AdamW(
        [
            {"params": in_conv_params, "lr": 1.8e-4, "weight_decay": 2e-4},
            {"params": early_blk_params, "lr": 5.0e-5, "weight_decay": 2e-4},
            {"params": late_blk_params, "lr": 9.5e-5, "weight_decay": 2e-4},
            {"params": head_params, "lr": 2.6e-4, "weight_decay": 1.5e-4},
        ]
    )
    sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_joint, T_max=max(1, args.joint_epochs), eta_min=2.0e-5
    )

    best_policy_score = -1e9
    best_policy_sd = copy.deepcopy(v6_net.state_dict())

    for ep in range(1, args.joint_epochs + 1):
        rec = _run_policy_joint_epoch(opt_joint, f"JointDPO-{ep}/{args.joint_epochs}", mask_old_62ch_grad=False)
        sched_joint.step()
        dis_bonus = (
            (1.0 - rec["val_disagree"]["blunder_rate_20"]) * 45.0
            if rec["val_disagree"] is not None
            else 0.0
        )
        comp_metric = (
            rec["val_teacher_top1"] * 100.0
            + (1.0 - rec["val_blunder"]["blunder_rate_20"]) * 55.0
            - rec["val_blunder"]["mean_regret"] * 0.22
            + dis_bonus
        )
        if comp_metric > best_policy_score:
            best_policy_score = comp_metric
            best_policy_sd = copy.deepcopy(v6_net.state_dict())

    v6_net.load_state_dict(best_policy_sd)
    # 恢复 V5.1 自博弈校准过的价值头起点，进入 Stage 3 代数解耦信任域精校
    v6_net.value_head.load_state_dict(anchor_net.value_head.state_dict())
    v6_net.card_value_head.load_state_dict(anchor_net.card_value_head.state_dict())
    v6_net.value_logit_adj.copy_(anchor_net.value_logit_adj)
    print(f"[V6-Train] 已锁定最优 74ch 策略检查点 (comp_score={best_policy_score:.2f})，启动 Stage 3 信任域价值精校 ...", flush=True)

    # ---------------- Stage 3: 锁死 74ch 主干与 Policy 头，代数解耦精校 Value 头 ----------------
    for name, p in v6_net.named_parameters():
        p.requires_grad = name.startswith(("card_value_head", "value_head"))

    opt_val = torch.optim.AdamW(
        [
            {"params": list(v6_net.card_value_head.parameters()), "lr": 8.0e-4, "weight_decay": 3e-3},
            {"params": list(v6_net.value_head.parameters()), "lr": 6.5e-5, "weight_decay": 4e-3},
        ]
    )
    sched_val = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_val, T_max=max(1, args.value_epochs), eta_min=1e-5
    )

    with np.load(os.path.join(args.teacher_dir, "train.npz")) as dt_v:
        hv_t = dt_v["has_values"].astype(bool)
        tc_val_x = upgrade_62ch_to_74ch_np(dt_v["states"][hv_t].astype(np.float32), device=device)
        tc_val_y = dt_v["val_classes"][hv_t].astype(np.int64)
        tc_val_v = dt_v["values"][hv_t].astype(np.float32)

    all_val_x = np.concatenate([p1_train_74["x"], tc_val_x], axis=0)
    all_val_y = np.concatenate([p1_train_74["y"].astype(np.int64), tc_val_y], axis=0)
    all_val_v = np.concatenate([p1_train_74["v"].astype(np.float32), tc_val_v], axis=0)
    n_all_v = len(all_val_x)
    steps_val = max(160, n_all_v // 256)

    init_val_h = evaluate_value_health(v6_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
    print(
        f"[ValueCal-Init] p1_val: BalAcc={init_val_h['balanced_acc']:.4f} "
        f"AUC={init_val_h['auc']:.4f} MAE={init_val_h['mae']:.4f}",
        flush=True,
    )
    best_val_metric = (
        float(init_val_h.get("auc") or 0.0) * 1.8
        + float(init_val_h["balanced_acc"]) * 0.65
        - float(init_val_h["mae"]) * 1.15
        - (2.0 if init_val_h["collapse_warning"] else 0.0)
    )
    best_val_sd = copy.deepcopy(v6_net.state_dict())

    v6_net.value_logit_adj.zero_()
    for v_ep in range(1, args.value_epochs + 1):
        v6_net.eval()
        v6_net.card_value_head.train()
        v6_net.value_head.train()
        _freeze_bn_stats(v6_net.value_head)

        v_loss_sum = 0.0
        perm_v = np.random.permutation(n_all_v)
        for s_v in range(0, steps_val * 256, 256):
            idx_v = perm_v[s_v:s_v + 256]
            if len(idx_v) < 64:
                break
            xb_v = torch.from_numpy(all_val_x[idx_v]).to(device)
            yb_v = torch.from_numpy(all_val_y[idx_v]).to(device)
            vnb_v = torch.from_numpy(all_val_v[idx_v]).to(device)

            opt_val.zero_grad(set_to_none=True)
            with torch.no_grad():
                feat_v = v6_net._extract_features(xb_v)
                base_sc = v6_net.value_scalar(state_scalars(xb_v)) if v6_net.scalar_skip else 0.0
                _, anc_vl = anchor_net(xb_v[:, :62])
                anc_p = F.softmax(anc_vl, dim=-1)

            sp_v = v6_net.value_head(feat_v)
            card_feats = F.dropout(card_counting_scalars(xb_v), p=0.06, training=True)
            card_v = v6_net.card_value_head(card_feats)
            vl_v = sp_v + base_sc + card_v

            ce_v = F.cross_entropy(vl_v, yb_v, label_smoothing=0.05)
            pr_v = F.softmax(vl_v, dim=-1)
            pred_num = pr_v[:, 0] - pr_v[:, 2]
            mse_v = F.mse_loss(pred_num, vnb_v)
            trust_kl = F.kl_div(F.log_softmax(vl_v, dim=-1), anc_p, reduction="batchmean")
            # 纯空间头 L2 正则（代数解耦：绝不惩罚 card_v）
            sp_l2 = (sp_v ** 2).mean()

            v_loss = 0.65 * ce_v + 0.30 * mse_v + 0.22 * trust_kl + 0.48 * sp_l2
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(v6_net.card_value_head.parameters()) + list(v6_net.value_head.parameters()),
                max_norm=1.5,
            )
            opt_val.step()
            v_loss_sum += float(v_loss.item())

        sched_val.step()
        v6_net.eval()
        val_h = evaluate_value_health(v6_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
        score_v = (
            float(val_h.get("auc") or 0.0) * 1.8
            + float(val_h["balanced_acc"]) * 0.65
            - float(val_h["mae"]) * 1.15
            - (2.0 if val_h["collapse_warning"] else 0.0)
        )
        print(
            f"[ValueCal-{v_ep}/{args.value_epochs}] loss={v_loss_sum/max(1, steps_val):.4f} | "
            f"p1_val: BalAcc={val_h['balanced_acc']:.4f} AUC={val_h['auc']:.4f} "
            f"MAE={val_h['mae']:.4f} collapse={val_h['collapse_warning']}",
            flush=True,
        )
        history.append({"stage": f"ValueCal-{v_ep}", "p1_val_health": val_h})
        if score_v > best_val_metric:
            best_val_metric = score_v
            best_val_sd = copy.deepcopy(v6_net.state_dict())

    v6_net.load_state_dict(best_val_sd)
    v6_net.eval()

    # ---------------- Stage 3.5: 纯 p1_val 对称和棋偏置微调（严禁触碰 p1_test！） ----------------
    with torch.no_grad():
        v6_net.value_logit_adj.zero_()
        raw_v_logits_list = []
        for b in range(0, len(p1_val_74["y"]), 512):
            xs = torch.from_numpy(p1_val_74["x"][b:b + 512]).float().to(device)
            _, vlg = v6_net(xs)
            raw_v_logits_list.append(vlg.cpu().numpy())
        raw_val_logits = np.concatenate(raw_v_logits_list, axis=0)

    base_vh = evaluate_value_health(v6_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
    base_val_mae = float(base_vh["mae"])
    best_adj = 0.0
    best_cal_score = -1e9
    for delta_d in np.linspace(-0.08, 0.10, 37):
        shifted = raw_val_logits + np.array([0.0, -float(delta_d), 0.0], dtype=np.float32)
        shifted -= shifted.max(axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / exps.sum(axis=-1, keepdims=True)
        pred_cls = probs.argmax(axis=-1)
        pred_v = probs[:, 0] - probs[:, 2]
        vh = value_health_metrics(pred_cls, pred_v, p1_val_74["y"], p1_val_74["v"])
        if vh["collapse_warning"] or float(vh["mae"]) > base_val_mae + 0.0015:
            continue
        sc = float(vh["balanced_acc"]) * 0.85 + float(vh.get("auc") or 0.0) * 1.4 - float(vh["mae"]) * 1.0
        if sc > best_cal_score:
            best_cal_score = sc
            best_adj = float(delta_d)

    with torch.no_grad():
        v6_net.value_logit_adj.copy_(torch.tensor([0.0, -best_adj, 0.0], device=device))
    best_cal_health = evaluate_value_health(v6_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)

    # 最终仅执行一次冻结 p1_test 盲测健康度记录（通过 _align_channels 自动无损升维至 74ch 验证全链路一致性）
    p1_test = load_p1_arrays(args.p1_dir, "test")
    final_test_health = evaluate_value_health(v6_net, p1_test["x"], p1_test["y"], p1_test["v"], device=device)
    final_blunder_val = evaluate_hard_npz(v6_net, val_blunder_npz, device)
    final_disagree_val = evaluate_hard_npz(v6_net, disagree_va_npz, device) if has_disagree else None

    print(
        f"[V6-Train] 冻结盲测 p1_test: BalAcc={final_test_health['balanced_acc']:.4f} "
        f"AUC={final_test_health['auc']:.4f} MAE={final_test_health['mae']:.4f} "
        f"collapse={final_test_health['collapse_warning']}",
        flush=True,
    )
    print(f"[V6-Train] 终验 | blunder907={final_blunder_val} | disagree_val={final_disagree_val}", flush=True)

    v6_net.save(args.out)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    summary = {
        "stage": "V6-Roadmap Stage C (74ch Explicit Tactical Planes + Active Disagreement Listwise DPO)",
        "model_out": args.out,
        "base_model": args.base,
        "in_channels": NUM_CHANNELS_V6,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "new_12ch_weight_norm_final": round(float(v6_net.in_conv[0].weight[:, 62:74].norm().item()), 4),
        "ptr_gate_final": round(float(v6_net.pointer_policy_head.ptr_gate.item()), 4),
        "val_selected_draw_logit_shift": round(-best_adj, 4),
        "base_v5_1_blunder_val": base_blunder_eval,
        "final_v6_0_blunder_val": final_blunder_val,
        "base_v5_1_disagree_val": base_disagree_eval,
        "final_v6_0_disagree_val": final_disagree_val,
        "final_p1_val_health": best_cal_health,
        "final_p1_test_health": final_test_health,
        "history": history,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[V6-Train] 已保存 V6.0 (74ch) 模型至 {args.out} -> {args.report}", flush=True)


if __name__ == "__main__":
    main()
