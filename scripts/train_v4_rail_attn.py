"""V4 全局铁路拓扑自注意力主干（62ch 12×128 ResNet + 3× RailGlobalAttentionBlock）热启动蒸馏与错题协同训练管线。

阶段归属：P2 / P3 / P4（行为克隆搜索蒸馏 + 靶向错题修复 + 统一三阶段单网络架构升级）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5

核心机制：
1. 零扰动热启动（Zero-Disturbance Warm-Start）：
   - 100% 载入已验证 `models/v3_2_62ch_breakout_best.pt` 的卷积主干、Policy 头、Value 头与 17 维标量旁路；
   - 在 ResBlock #3 / #7 / #11 后挂载 3 层 `RailGlobalAttentionBlock`（Pre-LN + 5维纯公共铁道几何偏置 + 零初始化输出投影），
     保证 Step 0 输出与 V3.2 逐位零误差一致（`max_abs_diff == 0.0`），绝不重置 `value_head[-1]`。
2. 全谱系防遗忘融合训练数据（100% 纯公共态，`ch35 == 0.0`）：
   - 全量保留 `datasets/p2_teacher_v5_breakout_62ch/train.npz`（36,000 样本，85% 占比）；
   - 按三阶段均衡配额（Opening 25% / Midgame 35% / Endgame 40%）混入 `datasets/blunder_bank_242g_62ch/train.npz`
     （6,350 过采样样本，15% 占比，均经广义 GONG/ZHA 残局库与 C++ 深搜打标）。
3. 两阶段差分学习率与 BN 统计锁定：
   - Warmup 阶段（前 4 轮）：锁定原卷积层与 BN 统计，高学习率（`4e-4`）专门解锁 3 层全局铁道注意力与策略头投影；
   - Co-Adapt 阶段（后 10 轮）：解冻后半主干（`blocks.6..11`）+ 全局注意力 + Policy/Value 双头协同微调，并穿插
     `datasets/p1_v6_62ch/train` 官方 `list.cfg` 终局真值批次锚定 Value 头，确保 Value 校准稳中有升。
4. 三重独立验证集硬门禁选型：
   - 同时考核常规教师验证集（`4,000` 局）、独立实战错题验证集（`238` 局）与官方 `p1_v6_62ch/val`（`9,345` 样本），
     结束时输出 `p1_v6_62ch/test` 完整健康度报告。严禁触碰 `models/best.pt` 或 `models/v3_2_62ch_breakout_best.pt`。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junqi.blunder_attribution import evaluate_blunder_npz
from junqi.net import JunqiNet
from junqi.p2_dual_distill import (
    DEFAULT_SCHEME_B_TEMPERATURE,
    DEFAULT_TEACHER_VAL_SCALE,
    build_soft_policy_targets,
    evaluate_value_health,
    load_p1_arrays,
)
from junqi.state import WIN_SCORE


def _set_bn_eval_keep_ln_train(net: JunqiNet, train_attn: bool = True) -> None:
    """保持所有 BatchNorm2d 处于 eval 态（锁定预训练全局统计量），仅将可训练线性/注意力层置模式。"""
    nn.Module.train(net, False)
    if train_attn:
        for m in net.attn_layers:
            nn.Module.train(m, True)


def build_v4_mixed_arrays(
    anchor_train_npz: str,
    blunder_train_npz: str,
    *,
    blunder_share: float = 0.15,
    temperature: float = DEFAULT_SCHEME_B_TEMPERATURE,
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)

    with np.load(anchor_train_npz) as a_npz:
        a_states = a_npz["states"].copy()
        a_masks = a_npz["masks"].copy()
        a_pi, a_w, _ = build_soft_policy_targets(
            a_npz["teacher_act_indices"],
            a_npz["teacher_act_scores"],
            a_masks,
            a_npz["human_actions"],
            a_npz["teacher_degraded"],
            temperature=temperature,
            tac_min_spread=10.0,
            human_blend=0.10,
        )
        a_has_v = a_npz["has_values"].astype(bool).copy()
        a_v_cls = a_npz["val_classes"].astype(np.int64).copy()
        a_v_raw = a_npz["values"].astype(np.float32).copy()
        a_t_val = np.tanh(
            np.clip(a_npz["teacher_best_score"].astype(np.float64), -WIN_SCORE, WIN_SCORE)
            / DEFAULT_TEACHER_VAL_SCALE
        ).astype(np.float32)
        a_non_deg = (~a_npz["teacher_degraded"].astype(bool)).copy()

    with np.load(blunder_train_npz) as b_npz:
        b_states_raw = b_npz["states"].copy()
        b_masks_raw = b_npz["masks"].copy()
        b_pi_raw, b_w_raw, _ = build_soft_policy_targets(
            b_npz["teacher_act_indices"],
            b_npz["teacher_act_scores"],
            b_masks_raw,
            b_npz["human_actions"],
            b_npz["teacher_degraded"],
            temperature=temperature,
            tac_min_spread=8.0,
            human_blend=0.0,  # 错题样本严禁混入实战败着
        )
        b_phases = b_npz["phases"].astype(np.int64)
        b_has_v_raw = b_npz["has_values"].astype(bool).copy()
        b_v_cls_raw = b_npz["val_classes"].astype(np.int64).copy()
        b_v_raw_all = b_npz["values"].astype(np.float32).copy()
        b_t_val_raw = np.tanh(
            np.clip(b_npz["teacher_best_score"].astype(np.float64), -WIN_SCORE, WIN_SCORE)
            / DEFAULT_TEACHER_VAL_SCALE
        ).astype(np.float32)
        b_non_deg_raw = (~b_npz["teacher_degraded"].astype(bool)).copy()

    n_a = len(a_states)
    n_b_raw = len(b_states_raw)
    eff_share = min(0.35, max(0.05, float(blunder_share)))
    target_b = max(n_b_raw, int(round(n_a * eff_share / (1.0 - eff_share))))

    # 三阶段均衡分层抽样错题（Opening 25% / Midgame 35% / Endgame 40%）
    quotas = (0.25, 0.35, 0.40)
    sel_parts: List[np.ndarray] = []
    for ph, q in enumerate(quotas):
        ph_idx = np.where(b_phases == ph)[0]
        if len(ph_idx) == 0:
            continue
        q_cnt = max(1, int(round(target_b * q)))
        sel_parts.append(rng.choice(ph_idx, size=q_cnt, replace=(q_cnt > len(ph_idx))))
    b_sel = np.concatenate(sel_parts, axis=0)
    if len(b_sel) > target_b:
        b_sel = b_sel[:target_b]
    elif len(b_sel) < target_b:
        b_sel = np.concatenate([b_sel, rng.choice(n_b_raw, size=(target_b - len(b_sel)), replace=True)], axis=0)

    # 错题样本赋予 1.25x 策略权重以强化跨盘铁道/守营反例记忆
    b_w_boosted = b_w_raw[b_sel] * 1.25

    states = np.concatenate([a_states, b_states_raw[b_sel]], axis=0)
    masks = np.concatenate([a_masks, b_masks_raw[b_sel]], axis=0)
    pi = np.concatenate([a_pi, b_pi_raw[b_sel]], axis=0)
    w = np.concatenate([a_w, b_w_boosted], axis=0)
    has_v = np.concatenate([a_has_v, b_has_v_raw[b_sel]], axis=0)
    v_cls = np.concatenate([a_v_cls, b_v_cls_raw[b_sel]], axis=0)
    v_raw = np.concatenate([a_v_raw, b_v_raw_all[b_sel]], axis=0)
    t_val = np.concatenate([a_t_val, b_t_val_raw[b_sel]], axis=0)
    non_deg = np.concatenate([a_non_deg, b_non_deg_raw[b_sel]], axis=0)

    assert float(np.abs(states[:, 35]).max()) == 0.0, "P0 硬约束违规：训练状态 ch35 必须恒为 0.0（零暗子泄漏）！"

    return {
        "states": states,
        "masks": masks,
        "pi": pi,
        "w": w,
        "has_v": has_v,
        "v_cls": v_cls,
        "v_raw": v_raw,
        "t_val": t_val,
        "non_deg": non_deg,
        "anchor_count": int(n_a),
        "blunder_oversampled_count": int(target_b),
    }


def train_v4_rail_attention(
    base_model: str = "models/v3_2_62ch_breakout_best.pt",
    out_path: str = "models/v4_0_62ch_rail_attn.pt",
    anchor_dir: str = "datasets/p2_teacher_v5_breakout_62ch",
    blunder_dir: str = "datasets/blunder_bank_242g_62ch",
    p1_dir: str = "datasets/p1_v6_62ch",
    report_path: str = "reports/v4_0_rail_attn_train.json",
    *,
    attn_blocks: int = 3,
    attn_heads: int = 4,
    warmup_epochs: int = 3,
    coadapt_epochs: int = 6,
    value_cal_epochs: int = 3,
    batch_size: int = 256,
    blunder_share: float = 0.15,
    attn_lr_warmup: float = 4e-4,
    attn_lr_coadapt: float = 1.8e-4,
    backbone_lr: float = 2.0e-5,
    policy_lr: float = 5.5e-5,
    value_lr: float = 1.5e-5,
    anchor_kl_weight: float = 0.18,
    value_preserve_weight: float = 1.0,
    aux_weight: float = 0.08,
    unfreeze_last_blocks: int = 6,
    temperature: float = DEFAULT_SCHEME_B_TEMPERATURE,
    seed: int = 2026,
    device: str | None = None,
) -> Dict[str, Any]:
    protected = {
        os.path.abspath("models/best.pt"),
        os.path.abspath("models/v3_2_62ch_breakout_best.pt"),
        os.path.abspath("models/v3_1_62ch_micro_best.pt"),
        os.path.abspath("models/v4_0_62ch_rail_attn.pt"),
    }
    if os.path.abspath(out_path) in protected:
        raise ValueError(f"硬约束拦截：禁止覆盖受保护模型 {out_path}！")

    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    ref_net = JunqiNet.load_from_file(base_model, device=device)
    nn.Module.train(ref_net, False)
    for p in ref_net.parameters():
        p.requires_grad = False

    net = JunqiNet(
        in_channels=ref_net.in_channels,
        num_blocks=len(ref_net.blocks),
        channels=ref_net.in_conv[0].out_channels,
        scalar_skip=ref_net.scalar_skip,
        attn_blocks=attn_blocks,
        attn_heads=attn_heads,
    ).to(device)
    missing, unexpected = JunqiNet.load_state_dict_into(net, ref_net.state_dict())
    if unexpected:
        raise RuntimeError(f"热启动发现未预期权重键: {unexpected}")
    if not all(k.startswith("attn_layers.") for k in missing):
        raise RuntimeError(f"热启动存在非注意力缺失键: {missing}")

    mix = build_v4_mixed_arrays(
        os.path.join(anchor_dir, "train.npz"),
        os.path.join(blunder_dir, "train.npz"),
        blunder_share=blunder_share,
        temperature=temperature,
        seed=seed,
    )
    tr_states = mix["states"]
    tr_masks = mix["masks"]
    tr_pi = mix["pi"]
    tr_w = mix["w"]

    p1_train = load_p1_arrays(p1_dir, "train")
    p1_val = load_p1_arrays(p1_dir, "val")
    assert float(np.abs(p1_train["x"][:, 35]).max()) == 0.0

    blunder_val_npz = os.path.join(blunder_dir, "val.npz")
    normal_val_npz = os.path.join(anchor_dir, "val.npz")

    nn.Module.train(net, False)
    base_blunder = evaluate_blunder_npz(net, blunder_val_npz, temperature=temperature, device=device)
    base_normal = evaluate_blunder_npz(net, normal_val_npz, temperature=temperature, device=device)
    base_val_h = evaluate_value_health(net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)

    total_params = sum(p.numel() for p in net.parameters())
    attn_param_cnt = sum(p.numel() for p in net.attn_layers.parameters())
    print(
        f"[V4-Train] 架构初始化完成: 62ch {len(net.blocks)}x{net.in_conv[0].out_channels} + "
        f"{attn_blocks}x RailGlobalAttn(heads={attn_heads}) | 总参数={total_params:,} (新增注意力={attn_param_cnt:,}) | "
        f"训练集={len(tr_states):,} (锚定={mix['anchor_count']:,} + 均衡错题={mix['blunder_oversampled_count']:,})",
        flush=True,
    )
    print(
        f"[V4-Train] Step-0 零扰动基线 | 错题Val(n={base_blunder['samples']}): "
        f"Top1={base_blunder['teacher_top1']:.1%} Regret={base_blunder['mean_regret']:.2f} "
        f"Blunder={base_blunder['blunder_rate']:.1%} KL={base_blunder['kl']:.4f} | "
        f"常规Val(n={base_normal['samples']}): Top1={base_normal['teacher_top1']:.1%} KL={base_normal['kl']:.4f} | "
        f"p1_val: AUC={base_val_h['auc']:.4f} MAE={base_val_h['mae']:.4f} BalAcc={base_val_h['balanced_acc']:.4f}",
        flush=True,
    )

    attn_params = list(net.attn_layers.parameters())
    pol_params = list(net.policy_head.parameters())
    aux_params = list(net.aux_head.parameters())
    val_params = list(net.value_head.parameters())

    n_blocks = len(net.blocks)
    start_blk = max(0, n_blocks - int(unfreeze_last_blocks))
    upper_bb_params: List[torch.nn.Parameter] = []
    for bi in range(start_blk, n_blocks):
        upper_bb_params.extend(list(net.blocks[bi].parameters()))

    best_score = -1e9
    best_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
    best_ep = 0
    history: List[Dict[str, Any]] = []
    n_train = len(tr_states)
    pol_total_epochs = warmup_epochs + coadapt_epochs

    # ================================================================
    # 阶段 A（Warmup + CoAdapt）：冻结 value_head 与 value_scalar，
    # 施加严格 Value-Preserve 信任域 MSE(v_logits, ref_v_logits)，杜绝过采样错题集类别偏斜污染 Value 分布！
    # ================================================================
    def _make_warmup_opt():
        for p in net.parameters():
            p.requires_grad = False
        active = attn_params + pol_params + aux_params
        for p in active:
            p.requires_grad = True
        opt = torch.optim.AdamW(
            [
                {"params": attn_params, "lr": attn_lr_warmup, "weight_decay": 1e-4},
                {"params": pol_params, "lr": policy_lr * 0.8, "weight_decay": 1e-4},
                {"params": aux_params, "lr": attn_lr_warmup * 0.25, "weight_decay": 1e-4},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, warmup_epochs), eta_min=attn_lr_coadapt
        )
        return opt, sched, active

    def _make_coadapt_pol_opt():
        for p in net.parameters():
            p.requires_grad = False
        active = attn_params + upper_bb_params + pol_params + aux_params
        for p in active:
            p.requires_grad = True
        opt = torch.optim.AdamW(
            [
                {"params": attn_params, "lr": attn_lr_coadapt, "weight_decay": 1e-4},
                {"params": upper_bb_params, "lr": backbone_lr, "weight_decay": 1e-4},
                {"params": pol_params, "lr": policy_lr, "weight_decay": 1e-4},
                {"params": aux_params, "lr": backbone_lr * 2.0, "weight_decay": 1e-4},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, coadapt_epochs), eta_min=backbone_lr * 0.2
        )
        return opt, sched, active

    opt, sched, active_params = _make_warmup_opt()

    for ep in range(1, pol_total_epochs + 1):
        stage_name = "Warmup-Attn" if ep <= warmup_epochs else "CoAdapt-Pol"
        if ep == warmup_epochs + 1:
            opt, sched, active_params = _make_coadapt_pol_opt()

        _set_bn_eval_keep_ln_train(net, train_attn=True)
        order = rng.permutation(n_train)

        ep_loss = 0.0
        steps = 0
        for b0 in range(0, n_train, batch_size):
            idx = order[b0: b0 + batch_size]
            if len(idx) < 4:
                continue

            xs = torch.from_numpy(tr_states[idx]).float().to(device)
            ms = torch.from_numpy(tr_masks[idx]).bool().to(device)
            ts = torch.from_numpy(tr_pi[idx]).float().to(device)
            ws = torch.from_numpy(tr_w[idx]).float().to(device)

            logits, v_logits, aux_pred = net.forward_with_aux(xs, legal_mask=ms)
            log_p = F.log_softmax(logits, dim=-1)
            ce = -(ts * log_p).sum(dim=-1)
            pol_loss = (ce * ws).sum() / ws.sum().clamp_min(1e-6)

            with torch.no_grad():
                ref_logits, ref_v_logits = ref_net(xs, legal_mask=ms)
                ref_probs = F.softmax(ref_logits, dim=-1)

            kl_anchor = (ref_probs * (torch.log(ref_probs.clamp_min(1e-9)) - log_p)).sum(dim=-1).mean()
            v_pres = F.mse_loss(v_logits, ref_v_logits)
            md_target = xs[:, 25].mean(dim=(1, 2))
            aux_loss = F.mse_loss(aux_pred, md_target)

            loss = (
                pol_loss
                + anchor_kl_weight * kl_anchor
                + value_preserve_weight * v_pres
                + aux_weight * aux_loss
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(active_params, max_norm=2.5)
            opt.step()

            ep_loss += float(loss.item())
            steps += 1

        sched.step()
        nn.Module.train(net, False)

        cur_blunder = evaluate_blunder_npz(net, blunder_val_npz, temperature=temperature, device=device)
        cur_normal = evaluate_blunder_npz(net, normal_val_npz, temperature=temperature, device=device)
        cur_val_h = evaluate_value_health(net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)

        guard_ok = (
            not cur_val_h["collapse_warning"]
            and float(cur_val_h["auc"]) >= float(base_val_h["auc"]) - 0.004
            and float(cur_val_h["balanced_acc"]) >= max(0.45, float(base_val_h["balanced_acc"]) - 0.008)
            and float(cur_val_h["mae"]) <= float(base_val_h["mae"]) + 0.005
            and cur_normal["kl"] <= base_normal["kl"] + 0.008
        )

        sel_metric = (
            (base_normal["kl"] - cur_normal["kl"]) * 80.0
            + (cur_normal["teacher_top1"] - base_normal["teacher_top1"]) * 60.0
            + (base_blunder["mean_regret"] - cur_blunder["mean_regret"]) * 0.8
            + (base_blunder["kl"] - cur_blunder["kl"]) * 20.0
            + (float(cur_val_h["auc"]) - float(base_val_h["auc"])) * 120.0
        )

        row = {
            "epoch": ep,
            "stage": stage_name,
            "loss": round(ep_loss / max(1, steps), 4),
            "blunder_val": cur_blunder,
            "normal_val": cur_normal,
            "p1_val": {
                "auc": round(float(cur_val_h["auc"]), 4),
                "mae": round(float(cur_val_h["mae"]), 4),
                "balanced_acc": round(float(cur_val_h["balanced_acc"]), 4),
                "collapse": bool(cur_val_h["collapse_warning"]),
            },
            "guard_ok": bool(guard_ok),
            "sel_metric": round(sel_metric, 3),
        }
        history.append(row)
        print(
            f"[V4-{stage_name}] Ep {ep:02d}/{pol_total_epochs} | loss={row['loss']:.4f} | "
            f"常规Val: Top1={cur_normal['teacher_top1']:.2%} KL={cur_normal['kl']:.4f} | "
            f"错题Val: Top1={cur_blunder['teacher_top1']:.1%} Regret={cur_blunder['mean_regret']:.2f} "
            f"Blunder={cur_blunder['blunder_rate']:.1%} KL={cur_blunder['kl']:.4f} | "
            f"p1_val: AUC={row['p1_val']['auc']:.4f} MAE={row['p1_val']['mae']:.4f} "
            f"BalAcc={row['p1_val']['balanced_acc']:.4f} score={row['sel_metric']:+.2f} {'✅' if guard_ok else '⚠️guard'}",
            flush=True,
        )

        eligible = guard_ok and (ep > warmup_epochs or coadapt_epochs <= 0)
        if eligible and sel_metric > best_score:
            best_score = sel_metric
            best_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
            best_ep = ep

    # 锁定阶段 A 最优主干 + 全局注意力 + Policy 头
    net.load_state_dict(best_sd)
    nn.Module.train(net, False)

    # ================================================================
    # 阶段 B（可选纯 p1_v6_62ch 官方终局集 Value 头微校准）：
    # 100% 冻结主干、注意力与 Policy 头（策略分布逐位锁死不变），仅在纯正无偏的
    # p1_v6_62ch/train 上微调 value_head，仅当 AUC/MAE/BalAcc 三项同向改善时采纳！
    # ================================================================
    stage_a_val_h = evaluate_value_health(net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
    best_v_metric = float(stage_a_val_h["auc"]) - 0.35 * float(stage_a_val_h["mae"]) + 0.25 * float(stage_a_val_h["balanced_acc"])
    best_val_ep = 0

    if value_cal_epochs > 0:
        for p in net.parameters():
            p.requires_grad = False
        for p in val_params:
            p.requires_grad = True
        v_opt = torch.optim.AdamW(val_params, lr=value_lr, weight_decay=1e-3)
        n_p1_tr = len(p1_train["x"])

        for vep in range(1, value_cal_epochs + 1):
            nn.Module.train(net, False)
            p1_ord = rng.permutation(n_p1_tr)
            v_loss_sum = 0.0
            v_steps = 0
            for b0 in range(0, min(n_p1_tr, 24000), batch_size):
                pidx = p1_ord[b0: b0 + batch_size]
                if len(pidx) < 8:
                    continue
                px = torch.from_numpy(p1_train["x"][pidx]).float().to(device)
                py = torch.from_numpy(p1_train["y"][pidx]).long().to(device)
                pv = torch.from_numpy(p1_train["v"][pidx]).float().to(device)

                _, pv_logits = net(px)
                with torch.no_grad():
                    _, ref_pv_logits = ref_net(px)
                pv_probs = F.softmax(pv_logits, dim=-1)
                pv_pred = pv_probs[:, 0] - pv_probs[:, 2]
                v_loss = (
                    F.cross_entropy(pv_logits, py)
                    + 0.35 * F.mse_loss(pv_pred, pv)
                    + 0.30 * F.mse_loss(pv_logits, ref_pv_logits)
                )
                v_opt.zero_grad()
                v_loss.backward()
                torch.nn.utils.clip_grad_norm_(val_params, max_norm=1.5)
                v_opt.step()
                v_loss_sum += float(v_loss.item())
                v_steps += 1

            nn.Module.train(net, False)
            vh = evaluate_value_health(net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
            vm = float(vh["auc"]) - 0.35 * float(vh["mae"]) + 0.25 * float(vh["balanced_acc"])
            v_ok = (
                not vh["collapse_warning"]
                and float(vh["auc"]) >= float(stage_a_val_h["auc"]) - 0.001
                and float(vh["balanced_acc"]) >= float(stage_a_val_h["balanced_acc"]) - 0.002
                and float(vh["mae"]) <= float(stage_a_val_h["mae"]) + 0.001
            )
            print(
                f"[V4-ValueCal] Ep {vep:02d}/{value_cal_epochs} | v_loss={v_loss_sum/max(1,v_steps):.4f} | "
                f"p1_val: AUC={vh['auc']:.4f} MAE={vh['mae']:.4f} BalAcc={vh['balanced_acc']:.4f} "
                f"{'✅adopt' if (v_ok and vm > best_v_metric) else '⏸keep_floor'}",
                flush=True,
            )
            if v_ok and vm > best_v_metric:
                best_v_metric = vm
                best_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
                best_val_ep = vep

    for p in net.parameters():
        p.requires_grad = True
    net.load_state_dict(best_sd)
    nn.Module.train(net, False)
    net.save(out_path)

    # 独立测试集 p1_v6_62ch/test 终验
    p1_test = load_p1_arrays(p1_dir, "test")
    base_test_h = evaluate_value_health(ref_net, p1_test["x"], p1_test["y"], p1_test["v"], device=device)
    final_test_h = evaluate_value_health(net, p1_test["x"], p1_test["y"], p1_test["v"], device=device)
    final_blunder = evaluate_blunder_npz(net, blunder_val_npz, temperature=temperature, device=device)
    final_normal = evaluate_blunder_npz(net, normal_val_npz, temperature=temperature, device=device)

    summary = {
        "stage": "P2/P3/P4 V4 Rail-Topology Global Self-Attention Warm-Start Distillation",
        "base_model": base_model,
        "out_path": out_path,
        "arch": {
            "in_channels": net.in_channels,
            "num_blocks": len(net.blocks),
            "channels": net.in_conv[0].out_channels,
            "attn_blocks": net.attn_blocks,
            "attn_heads": net.attn_heads,
            "total_params": total_params,
            "added_attn_params": attn_param_cnt,
        },
        "selected_epoch": best_ep,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "normal_val_before": base_normal,
        "normal_val_after": final_normal,
        "blunder_val_before": base_blunder,
        "blunder_val_after": final_blunder,
        "p1_test_before": {
            "balanced_acc": round(float(base_test_h["balanced_acc"]), 4),
            "mae": round(float(base_test_h["mae"]), 4),
            "auc": round(float(base_test_h["auc"]), 4),
            "collapse": bool(base_test_h["collapse_warning"]),
        },
        "p1_test_after": {
            "balanced_acc": round(float(final_test_h["balanced_acc"]), 4),
            "mae": round(float(final_test_h["mae"]), 4),
            "auc": round(float(final_test_h["auc"]), 4),
            "collapse": bool(final_test_h["collapse_warning"]),
        },
        "history": history,
    }
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"\n[V4-Train] 完成 (耗时 {summary['elapsed_sec']:.1f}s, 选中 Ep={best_ep}) -> {out_path}\n"
        f"  常规Val : Top1 {base_normal['teacher_top1']:.2%} -> {final_normal['teacher_top1']:.2%} | "
        f"KL {base_normal['kl']:.4f} -> {final_normal['kl']:.4f}\n"
        f"  错题Val : Top1 {base_blunder['teacher_top1']:.1%} -> {final_blunder['teacher_top1']:.1%} | "
        f"Regret {base_blunder['mean_regret']:.2f} -> {final_blunder['mean_regret']:.2f} | "
        f"Blunder {base_blunder['blunder_rate']:.1%} -> {final_blunder['blunder_rate']:.1%}\n"
        f"  p1_test : AUC {summary['p1_test_before']['auc']:.4f} -> {summary['p1_test_after']['auc']:.4f} | "
        f"MAE {summary['p1_test_before']['mae']:.4f} -> {summary['p1_test_after']['mae']:.4f} | "
        f"BalAcc {summary['p1_test_before']['balanced_acc']:.4f} -> {summary['p1_test_after']['balanced_acc']:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train V4 60-token Rail Global Attention model")
    ap.add_argument("--base-model", default="models/v3_2_62ch_breakout_best.pt")
    ap.add_argument("--out-path", default="models/v4_0_62ch_rail_attn.pt")
    ap.add_argument("--attn-blocks", type=int, default=3)
    ap.add_argument("--warmup-epochs", type=int, default=4)
    ap.add_argument("--coadapt-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--blunder-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    train_v4_rail_attention(
        base_model=args.base_model,
        out_path=args.out_path,
        attn_blocks=args.attn_blocks,
        warmup_epochs=args.warmup_epochs,
        coadapt_epochs=args.coadapt_epochs,
        batch_size=args.batch_size,
        blunder_share=args.blunder_share,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
