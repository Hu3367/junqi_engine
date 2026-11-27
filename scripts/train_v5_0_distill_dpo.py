"""V5.0 训练主脚本：双线性指针策略头 + 28维精确记牌价值旁路 + 在线难例列表式 DPO 蒸馏与先验校准。

阶段归属：P2（第五代神经网络架构热启动、搜索蒸馏与反恶手偏好对齐）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P2

核心算法创新：
1. Step-0 严格零扰动热启动：从 `models/v4_2_62ch_rail_attn.pt` 完整继承 12×128 ResNet +
   3×RailGlobalAttention 权重，挂载零门控 `BilinearPointerPolicyHead` 与零末层 `CardCountingValueBypass`；
2. 冻结 BatchNorm2d 滑动统计量 (`_freeze_bn_stats`)：彻底消除微战区稀疏棋盘对全盘测试分布的 BN 均值漂移；
3. 在线难例列表式边距 DPO (`Listwise Action-Margin DPO`)：
   利用全合法动作精确 C++ 教师估值，动态挖掘每步对学生最具诱惑力的全部恶手集合 B_i (ΔEV >= 22)，
   最小化 `Softplus(beta * [margin_i + (1/beta)*logsumexp(beta * l_neg) - l_pos])`，
   从根源压制 1 步贪子毒饵、炸弹贱卖与 70 步限步乌龙；
4. 三阶段解耦校准 + 纯 `val` 对称和棋先验偏移寻优：
   仅在 `datasets/p1_v6_62ch/val` 上标定对称 `value_logit_adj = [0, -delta_draw, 0]`，
   严格保持 `datasets/p1_v6_62ch/test` 100% 盲测零触碰！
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.blunder_attribution import _comparable_score
from junqi.net import JunqiNet, state_scalars
from junqi.state import WIN_SCORE
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed % (2 ** 31))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed % (2 ** 31))


def _freeze_bn_stats(model: nn.Module) -> None:
    """将所有 BatchNorm2d 锁定为 eval 模式，阻止稀疏微战区样本污染全局 BN 统计量。"""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def _prepare_policy_dataset(
    npz_path: str,
    *,
    blunder_ev_gap: float = 22.0,
    human_blend: float = 0.12,
    is_blunder_bank: bool = False,
) -> Dict[str, np.ndarray]:
    """将 `.npz` 预编码为紧凑向量化训练数组（含软教师分布、Top-1 正解、全合法恶手掩码与动态边距）。"""
    with np.load(npz_path) as d:
        states = d["states"].astype(np.float32)
        assert float(np.abs(states[:, 35]).max()) == 0.0, f"致命违规：{npz_path} ch35 != 0.0！"
        masks = d["masks"].astype(bool)
        h_acts = d["human_actions"].astype(np.int64)
        val_cls = d["val_classes"].astype(np.int64)
        has_val = d["has_values"].astype(bool)
        t_idx = d["teacher_act_indices"].astype(np.int64)
        t_sc = d["teacher_act_scores"].astype(np.float64)
        t_best_raw = d["teacher_best_score"].astype(np.float64)

    n = len(states)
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

        # 确保合法掩码覆盖全部教师评估动作
        masks[i, ia] = True

        comp_scores = np.array([_comparable_score(float(x)) for x in sa], dtype=np.float64)
        top_pos = int(np.argmax(comp_scores))
        top_act = int(ia[top_pos])
        top_comp = float(comp_scores[top_pos])
        best_idx[i] = top_act

        # 自适应温度软目标：杀棋区间尖锐化，常规区间保留合理次优分布
        is_mate_band = abs(float(sa[top_pos])) >= WIN_SCORE * 0.5
        if is_mate_band:
            tau = 1.2
        elif is_blunder_bank:
            tau = 5.5
        else:
            tau = 13.0

        shifted = np.clip((comp_scores - top_comp) / tau, -50.0, 0.0)
        exps = np.exp(shifted)
        probs = (exps / max(1e-12, float(exps.sum()))).astype(np.float32)
        pi_arr[i, ia] = probs

        # 若人类复盘着法接近教师最优（差距 <= 10 分），温和混入保留人类开局多样性
        ha = int(h_acts[i])
        if (not is_blunder_bank) and ha >= 0 and masks[i, ha]:
            match_pos = np.where(ia == ha)[0]
            if len(match_pos) > 0 and (top_comp - float(comp_scores[match_pos[0]])) <= 10.0:
                pi_arr[i] *= (1.0 - human_blend)
                pi_arr[i, ha] += human_blend

        # 挖掘全部显著恶手集合 B_i (差距 >= blunder_ev_gap)
        gaps = top_comp - comp_scores
        bad_locs = np.where(gaps >= blunder_ev_gap)[0]
        if len(bad_locs) > 0:
            bad_acts = ia[bad_locs]
            blunder_mask[i, bad_acts] = True
            has_dpo[i] = True
            med_gap = float(np.min(gaps[bad_locs]))
            # 动态边距：差距越大，要求正例超出负例池的 Logit 边距越宽 [0.85, 3.20]
            base_m = min(3.20, max(0.85, med_gap / 24.0))
            if is_blunder_bank:
                base_m = min(3.40, base_m + 0.30)
            dpo_margin[i] = base_m

        # 构造校准后的教师软三分类价值目标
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
        "states": states[ka],
        "masks": masks[ka],
        "pi": pi_arr[ka],
        "best_idx": best_idx[ka],
        "blunder_mask": blunder_mask[ka],
        "dpo_margin": dpo_margin[ka],
        "has_dpo": has_dpo[ka],
        "soft_wdl": soft_wdl[ka],
        "is_blunder": np.full(len(ka), is_blunder_bank, dtype=bool),
    }


@torch.no_grad()
def evaluate_blunder_val(net: JunqiNet, val_blunder_npz: str, device: str) -> Dict[str, float]:
    """在独立 907 题错题验证集上量化 Top-1 命中率、平均后悔值与恶手率（后悔 >= 20）。"""
    net.eval()
    with np.load(val_blunder_npz) as d:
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
    # 夹紧正常区间防止非法掩码 -1e9 下溢扰乱梯度
    neg_logits = sub_logits.clamp(min=-50.0, max=50.0).masked_fill(~sub_bmask, -1e4)
    l_neg_pool = torch.logsumexp(beta * neg_logits, dim=-1) / beta
    gap = l_pos - l_neg_pool
    return F.softplus(beta * (sub_margin - gap)).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="models/v4_2_62ch_rail_attn.pt")
    parser.add_argument("--teacher-dir", default="datasets/p2_teacher_v6_62ch")
    parser.add_argument("--blunder-dir", default="datasets/blunder_bank_w3_apk_clock_62ch")
    parser.add_argument("--p1-dir", default="datasets/p1_v6_62ch")
    parser.add_argument("--out", default="models/v5_0_distill.pt")
    parser.add_argument("--report", default="reports/v5_0_distill_dpo_train.json")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--joint-epochs", type=int, default=9)
    parser.add_argument("--value-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dpo-weight", type=float, default=0.55)
    parser.add_argument("--dpo-beta", type=float, default=1.4)
    parser.add_argument("--anchor-kl-weight", type=float, default=0.08)
    parser.add_argument("--recalibrate-value-from", default="", help="若指定已有 V5 检查点，锁死其 Policy 仅在 15s 内重跑 Stage 3 信任域记牌价值校准")
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    _set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    print(f"[V5-Train] 加载 V4.2 基座: {args.base} (device={device}) ...", flush=True)
    anchor_net = JunqiNet.load_from_file(args.base, device=device)
    anchor_net.eval()
    for p in anchor_net.parameters():
        p.requires_grad = False

    v5_net = JunqiNet(
        in_channels=anchor_net.in_channels,
        num_blocks=len(anchor_net.blocks),
        channels=anchor_net.in_conv[0].out_channels,
        scalar_skip=anchor_net.scalar_skip,
        attn_blocks=anchor_net.attn_blocks,
        attn_heads=anchor_net.attn_heads,
        use_pointer_policy=True,
        use_card_scalars=True,
        ptr_dim=64,
    ).to(device)
    JunqiNet.load_state_dict_into(v5_net, anchor_net.state_dict())

    print("[V5-Train] 正在向量化预处理强教师锚定集与反事实错题库 ...", flush=True)
    tr_teacher = _prepare_policy_dataset(
        os.path.join(args.teacher_dir, "train.npz"), blunder_ev_gap=22.0, is_blunder_bank=False
    )
    va_teacher = _prepare_policy_dataset(
        os.path.join(args.teacher_dir, "val.npz"), blunder_ev_gap=22.0, is_blunder_bank=False
    )
    tr_blunder = _prepare_policy_dataset(
        os.path.join(args.blunder_dir, "train.npz"), blunder_ev_gap=18.0, is_blunder_bank=True
    )
    val_blunder_npz = os.path.join(args.blunder_dir, "val.npz")

    # Step-0 严格零扰动验证
    v5_net.eval()
    with torch.no_grad():
        xb0 = torch.from_numpy(va_teacher["states"][:32]).to(device)
        mb0 = torch.from_numpy(va_teacher["masks"][:32]).to(device)
        p_anc, v_anc = anchor_net(xb0, legal_mask=mb0)
        p_v50, v_v50 = v5_net(xb0, legal_mask=mb0)
        diff_p = float((p_anc - p_v50).abs().max().item())
        diff_v = float((v_anc - v_v50).abs().max().item())
    print(f"[V5-Train] Step-0 热启动零扰动校验: max_policy_diff={diff_p:.2e}, max_value_diff={diff_v:.2e}", flush=True)
    assert diff_p == 0.0 and diff_v == 0.0, "V5 Step-0 热启动未严格归零！"

    base_blunder_eval = evaluate_blunder_val(anchor_net, val_blunder_npz, device)
    print(f"[V5-Train] V4.2 基座独立 907 错题集基准: {base_blunder_eval}", flush=True)

    # 加载官方 p1_v6_62ch train 与 val（严禁加载 test！）
    p1_train = load_p1_arrays(args.p1_dir, "train")
    p1_val = load_p1_arrays(args.p1_dir, "val")
    assert float(np.abs(p1_train["x"][:, 35]).max()) == 0.0
    assert float(np.abs(p1_val["x"][:, 35]).max()) == 0.0

    # 融合策略训练池：44k 强教师 + 2x 错题集过采样 (~14.7% 错题聚焦占比，兼顾全谱系 Top-1 与错题清零)
    merged: Dict[str, np.ndarray] = {}
    for k in tr_teacher:
        merged[k] = np.concatenate(
            [tr_teacher[k], tr_blunder[k], tr_blunder[k]], axis=0
        )
    n_total = len(merged["states"])
    print(f"[V5-Train] 融合策略训练池就绪: N={n_total} (teacher={len(tr_teacher['states'])}, "
          f"blunder_2x={2 * len(tr_blunder['states'])})", flush=True)

    history: List[dict] = []

    def _run_policy_joint_epoch(opt: torch.optim.Optimizer, ep_tag: str) -> dict:
        v5_net.train()
        _freeze_bn_stats(v5_net)
        if v5_net.scalar_skip:
            v5_net.value_scalar.eval()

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
            logits, v_logits, aux_pred = v5_net.forward_with_aux(xb, legal_mask=mb)

            log_p = F.log_softmax(logits, dim=-1).clamp(min=-40.0)
            loss_sft = -(pib * log_p).sum(dim=-1).mean()

            loss_dpo = _compute_listwise_dpo_loss(
                logits, best_b, bmask_b, dmargin_b, hdpo_b, beta=args.dpo_beta
            )

            # 非错题常规盘面施加轻量 V4.2 信任域 KL，保留自博弈大局流派
            normal_mask = ~is_blun_b
            if args.anchor_kl_weight > 0.0 and bool(normal_mask.any()):
                with torch.no_grad():
                    anc_logits, _ = anchor_net(xb[normal_mask], legal_mask=mb[normal_mask])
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
                + 0.35 * loss_val
                + 0.08 * loss_aux
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in v5_net.parameters() if p.requires_grad], max_norm=2.5
            )
            opt.step()

            sft_sum += float(loss_sft.item())
            dpo_sum += float(loss_dpo.item())
            kl_sum += float(loss_kl.item())
            v_sum += float(loss_val.item())
            steps += 1

        # 独立验证集评估（强教师 val Top-1 + 907 错题库）
        v5_net.eval()
        with torch.no_grad():
            v_n = len(va_teacher["states"])
            v_hits = 0
            for s in range(0, v_n, 256):
                xvb = torch.from_numpy(va_teacher["states"][s:s + 256]).to(device)
                mvb = torch.from_numpy(va_teacher["masks"][s:s + 256]).to(device)
                lg, _ = v5_net(xvb, legal_mask=mvb)
                preds = lg.argmax(dim=-1).cpu().numpy()
                v_hits += int((preds == va_teacher["best_idx"][s:s + 256]).sum())
            val_teacher_top1 = round(v_hits / max(1, v_n), 4)

        b_eval = evaluate_blunder_val(v5_net, val_blunder_npz, device)
        ptr_g = round(float(v5_net.pointer_policy_head.ptr_gate.item()), 4)
        rec = {
            "stage": ep_tag,
            "sft_loss": round(sft_sum / max(1, steps), 4),
            "dpo_loss": round(dpo_sum / max(1, steps), 4),
            "kl_loss": round(kl_sum / max(1, steps), 4),
            "val_loss": round(v_sum / max(1, steps), 4),
            "ptr_gate": ptr_g,
            "val_teacher_top1": val_teacher_top1,
            "val_blunder": b_eval,
        }
        print(
            f"[{ep_tag}] sft={rec['sft_loss']:.4f} dpo={rec['dpo_loss']:.4f} "
            f"ptr_gate={ptr_g:+.4f} | teacher_top1={val_teacher_top1*100:.2f}% | "
            f"blunder907: top1={b_eval['top1_near_opt_rate']*100:.1f}% "
            f"blun={b_eval['blunder_rate_20']*100:.1f}% reg={b_eval['mean_regret']:.2f}",
            flush=True,
        )
        history.append(rec)
        return rec

    if args.recalibrate_value_from and os.path.isfile(args.recalibrate_value_from):
        print(f"[V5-Train] 从 {args.recalibrate_value_from} 载入已训好的 V5 策略主干，直接进入 Stage 3 信任域记牌价值精校 ...", flush=True)
        loaded_v5 = JunqiNet.load_from_file(args.recalibrate_value_from, device=device)
        v5_net.load_state_dict(loaded_v5.state_dict())
        # 将空间 value_head 重置回 V4.2 自博弈 RL 权重起点，消除 Stage 1/2 中合成软标签造成的坐标漂移
        v5_net.value_head.load_state_dict(anchor_net.value_head.state_dict())
        nn.init.zeros_(v5_net.card_value_head[-1].weight)
        nn.init.zeros_(v5_net.card_value_head[-1].bias)
        v5_net.value_logit_adj.zero_()
    else:
        # ---------------- Stage 1: 冻结卷积残差块，预热 V5 双线性指针头、注意力层与记牌头 ----------------
        for name, p in v5_net.named_parameters():
            if name.startswith("value_scalar"):
                p.requires_grad = False
            elif name.startswith(("pointer_policy_head", "card_value_head", "attn_layers", "policy_head", "value_head")):
                p.requires_grad = True
            else:
                p.requires_grad = False

        opt_warm = torch.optim.AdamW(
            [p for p in v5_net.parameters() if p.requires_grad], lr=8e-4, weight_decay=1e-4
        )
        for ep in range(1, args.warmup_epochs + 1):
            _run_policy_joint_epoch(opt_warm, f"Warmup-{ep}/{args.warmup_epochs}")

        # ---------------- Stage 2: 解冻后 6 个残差块与全局注意力温和协同精调，择优锁定最佳 Policy 权重 ----------------
        n_blocks = len(v5_net.blocks)
        unfreeze_from = max(0, n_blocks - 6)
        for name, p in v5_net.named_parameters():
            if name.startswith("value_scalar"):
                p.requires_grad = False
            elif name.startswith("blocks."):
                b_idx = int(name.split(".")[1])
                p.requires_grad = b_idx >= unfreeze_from
            elif name.startswith("in_conv"):
                p.requires_grad = False
            else:
                p.requires_grad = True

        trunk_params, head_params = [], []
        for name, p in v5_net.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(("pointer_policy_head", "card_value_head", "attn_layers", "policy_head")):
                head_params.append(p)
            else:
                trunk_params.append(p)

        opt_joint = torch.optim.AdamW(
            [
                {"params": trunk_params, "lr": 9e-5, "weight_decay": 2e-4},
                {"params": head_params, "lr": 3.2e-4, "weight_decay": 1.5e-4},
            ]
        )
        sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_joint, T_max=max(1, args.joint_epochs), eta_min=2.5e-5
        )

        best_policy_score = -1e9
        best_policy_sd = copy.deepcopy(v5_net.state_dict())

        for ep in range(1, args.joint_epochs + 1):
            rec = _run_policy_joint_epoch(opt_joint, f"JointDPO-{ep}/{args.joint_epochs}")
            sched_joint.step()
            # 综合强教师验证集 Top-1 与独立 907 错题集非恶手率择优
            comp_metric = (
                rec["val_teacher_top1"] * 100.0
                + (1.0 - rec["val_blunder"]["blunder_rate_20"]) * 60.0
                - rec["val_blunder"]["mean_regret"] * 0.25
            )
            if comp_metric > best_policy_score:
                best_policy_score = comp_metric
                best_policy_sd = copy.deepcopy(v5_net.state_dict())

        v5_net.load_state_dict(best_policy_sd)
        v5_net.value_head.load_state_dict(anchor_net.value_head.state_dict())
        nn.init.zeros_(v5_net.card_value_head[-1].weight)
        nn.init.zeros_(v5_net.card_value_head[-1].bias)
        v5_net.value_logit_adj.zero_()
        print(f"[V5-Train] 已锁定最优策略检查点 (comp_score={best_policy_score:.2f})，启动 Stage 3 信任域记牌价值校准 ...", flush=True)

    # ---------------- Stage 3: 完全锁死主干与 Policy 头，基于 V4.2 RL 信任域精校 CardCountingValueBypass ----------------
    for name, p in v5_net.named_parameters():
        p.requires_grad = name.startswith(("card_value_head", "value_head"))
    v5_net.value_logit_adj.zero_()

    p1_y = p1_train["y"].astype(np.int64)
    p1_v_num = p1_train["v"].astype(np.float32)

    # 物理机制对齐：对 123K 维坐标空间 value_head 施加 0.50 强 L2 抑制坐标过拟合 (sp std <= 0.22)，
    # 同时释放 28 维纯全局记牌旁路 card_value_head 学习无坐标噪声的存活兵种与限步真值信号！
    opt_val = torch.optim.AdamW(
        [
            {"params": list(v5_net.card_value_head.parameters()), "lr": 1.2e-3, "weight_decay": 3e-3},
            {"params": list(v5_net.value_head.parameters()), "lr": 8e-5, "weight_decay": 4e-3},
        ]
    )
    sched_val = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_val, T_max=max(1, args.value_epochs), eta_min=1e-5
    )

    # 额外从 p2_teacher_v6_62ch/train 中加载带真实对局终局标签 (has_values=True) 的样本共同锚定
    with np.load(os.path.join(args.teacher_dir, "train.npz")) as dt_v:
        hv_t = dt_v["has_values"].astype(bool)
        tc_val_x = dt_v["states"][hv_t].astype(np.float32)
        tc_val_y = dt_v["val_classes"][hv_t].astype(np.int64)
        tc_val_v = dt_v["values"][hv_t].astype(np.float32)

    all_val_x = np.concatenate([p1_train["x"], tc_val_x], axis=0)
    all_val_y = np.concatenate([p1_y, tc_val_y], axis=0)
    all_val_v = np.concatenate([p1_v_num, tc_val_v], axis=0)
    n_all_v = len(all_val_x)
    steps_val = max(160, n_all_v // 256)

    init_val_h = evaluate_value_health(v5_net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
    print(
        f"[ValueCal-Init] p1_val: BalAcc={init_val_h['balanced_acc']:.4f} "
        f"AUC={init_val_h['auc']:.4f} MAE={init_val_h['mae']:.4f}",
        flush=True,
    )
    best_val_metric = -1e9
    best_val_sd = copy.deepcopy(v5_net.state_dict())

    from junqi.net import card_counting_scalars
    for v_ep in range(1, args.value_epochs + 1):
        v5_net.eval()
        v5_net.card_value_head.train()
        v5_net.value_head.train()
        _freeze_bn_stats(v5_net.value_head)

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
                x_al = v5_net._align_channels(xb_v)
                feat_v = v5_net._extract_features(x_al)
                base_sc = v5_net.value_scalar(state_scalars(x_al)) if v5_net.scalar_skip else 0.0
                anc_feat = anchor_net._extract_features(anchor_net._align_channels(xb_v))
                anc_vl = anchor_net.value_head(anc_feat) + base_sc
                anc_p = F.softmax(anc_vl, dim=-1)

            sp_v = v5_net.value_head(feat_v)
            card_feats = F.dropout(card_counting_scalars(x_al), p=0.08, training=True)
            card_v = v5_net.card_value_head(card_feats)
            vl_v = sp_v + base_sc + card_v

            ce_v = F.cross_entropy(vl_v, yb_v, label_smoothing=0.06)
            pr_v = F.softmax(vl_v, dim=-1)
            pred_num = pr_v[:, 0] - pr_v[:, 2]
            mse_v = F.mse_loss(pred_num, vnb_v)
            trust_kl = F.kl_div(F.log_softmax(vl_v, dim=-1), anc_p, reduction="batchmean")

            # 核心防过拟合项：0.52 * (sp_v ** 2).mean() 严格压制坐标记忆，让 28d 记牌旁路主导跨局泛化
            sp_l2 = (sp_v ** 2).mean()

            v_loss = 0.65 * ce_v + 0.30 * mse_v + 0.18 * trust_kl + 0.52 * sp_l2
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(v5_net.card_value_head.parameters()) + list(v5_net.value_head.parameters()),
                max_norm=1.5,
            )
            opt_val.step()
            v_loss_sum += float(v_loss.item())

        sched_val.step()
        v5_net.eval()
        val_h = evaluate_value_health(v5_net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
        score_v = (
            float(val_h.get("auc") or 0.0) * 1.8
            + float(val_h["balanced_acc"]) * 0.6
            - float(val_h["mae"]) * 1.1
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
            best_val_sd = copy.deepcopy(v5_net.state_dict())

    v5_net.load_state_dict(best_val_sd)
    v5_net.eval()

    # ---------------- Stage 3.5: 纯 p1_val 严格非劣化微偏置校验 (要求 MAE 严禁上升，绝不碰 test！) ----------------
    from junqi.train_value_distill import value_health_metrics
    with torch.no_grad():
        v5_net.value_logit_adj.zero_()
        raw_v_logits_list = []
        for b in range(0, len(p1_val["y"]), 512):
            xs = torch.from_numpy(p1_val["x"][b:b + 512]).float().to(device)
            _, vlg = v5_net(xs)
            raw_v_logits_list.append(vlg.cpu().numpy())
        raw_val_logits = np.concatenate(raw_v_logits_list, axis=0)

    base_vh = evaluate_value_health(v5_net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
    base_val_mae = float(base_vh["mae"])
    best_adj = 0.0
    best_cal_score = -1e9
    for delta_d in np.linspace(-0.06, 0.08, 29):
        shifted = raw_val_logits + np.array([0.0, -float(delta_d), 0.0], dtype=np.float32)
        shifted -= shifted.max(axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / exps.sum(axis=-1, keepdims=True)
        pred_cls = probs.argmax(axis=-1)
        pred_v = probs[:, 0] - probs[:, 2]
        vh = value_health_metrics(pred_cls, pred_v, p1_val["y"], p1_val["v"])
        if vh["collapse_warning"] or float(vh["mae"]) > base_val_mae + 0.001:
            continue
        sc = float(vh["balanced_acc"]) * 0.8 + float(vh.get("auc") or 0.0) * 1.4 - float(vh["mae"]) * 1.0
        if sc > best_cal_score:
            best_cal_score = sc
            best_adj = float(delta_d)

    with torch.no_grad():
        v5_net.value_logit_adj.copy_(torch.tensor([0.0, -best_adj, 0.0], device=device))
    best_cal_health = evaluate_value_health(v5_net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
    print(f"[V5-Train] 纯 p1_val 对称先验校准选定: delta_draw={best_adj:+.3f} -> "
          f"BalAcc={best_cal_health['balanced_acc']:.4f} AUC={best_cal_health['auc']:.4f} "
          f"MAE={best_cal_health['mae']:.4f}", flush=True)

    # 最终仅作一次冻结 p1_test 盲测验收记录
    p1_test = load_p1_arrays(args.p1_dir, "test")
    final_test_health = evaluate_value_health(v5_net, p1_test["x"], p1_test["y"], p1_test["v"], device=device)
    final_blunder_val = evaluate_blunder_val(v5_net, val_blunder_npz, device)
    print(
        f"[V5-Train] 冻结盲测 p1_test: BalAcc={final_test_health['balanced_acc']:.4f} "
        f"AUC={final_test_health['auc']:.4f} MAE={final_test_health['mae']:.4f} "
        f"collapse={final_test_health['collapse_warning']}",
        flush=True,
    )
    print(f"[V5-Train] 独立 907 错题集终验: {final_blunder_val}", flush=True)

    v5_net.save(args.out)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    summary = {
        "model_out": args.out,
        "base_model": args.base,
        "teacher_dir": args.teacher_dir,
        "blunder_dir": args.blunder_dir,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ptr_gate_final": round(float(v5_net.pointer_policy_head.ptr_gate.item()), 4),
        "val_selected_draw_logit_shift": round(-best_adj, 4),
        "base_v4_2_blunder_val": base_blunder_eval,
        "final_v5_0_blunder_val": final_blunder_val,
        "final_p1_val_health": best_cal_health,
        "final_p1_test_health": final_test_health,
        "history": history,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[V5-Train] 已保存 V5.0 模型至 {args.out}，训练报告 -> {args.report}", flush=True)


if __name__ == "__main__":
    main()
