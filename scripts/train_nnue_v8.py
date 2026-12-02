"""Batch 72 零漂移嵌入式多桶 NNUE v8 蒸馏训练管线（models/nnue_v8_mb.jnnue）。

阶段归属：P1 / P2 / P4（基于零漂移 Batch 70/71 教师 + V7.4_Soup 宏观 WDL + 真正分桶先手去偏）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2

相对旧 train_nnue.py (nnue_v6/v7 败给 v5_mb 根因) 的四大修复：
1. 彻底清除旧版漂移教师源（p2_teacher_v3..v6 含旧版 eval_expert + nnue_v2(0.40) 混叠），
   仅采用 Batch 70/71 纯手工 `nnue_weight=0.0` 重标定的 `datasets/p2_teacher_v8_nnue_62ch/{train,val}.npz`；
2. 修复旧脚本仅打印未生效的分桶先手权偏置 bug：对 `pb0..pb4` 逐桶真实扣除 `pb_tempo_offsets[pb]`，
   并对 `V7.4_Soup` 宏观 WDL 同步分桶去偏；
3. 不再 2× 过采样合成 `strategic_sandbox` 以保护中盘/残局战术锐度，改用 `p1_v7_74ch/train.npz`
   官方 `list.cfg` 终局真值 + `V7.4_Soup` 平滑 WDL（0.25*Z + 0.75*V_v74）+ 零漂移深搜残差协同蒸馏；
4. 从现役霸主 `models/nnue_v5_mb.jnnue` 温和热启动（Klein 四元群增强 + QAT-STE + EMA + 验证集五分桶幅度校准），
   并输出与 `nnue_v5_mb`、`nnue_v4_v5co` 在 `teacher_v8_val` 及冻结 `p1_v7_74ch/test` 的同口径量化 INT16 对比。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junqi.net import JunqiNet
from junqi.nnue import (
    NNUE_NUM_BUCKETS,
    QuantizedNNUE,
    TorchDualPerspectiveNNUE,
    eval_expert_from_62ch_batch,
    extract_nnue_dense_from_62ch,
    load_global_nnue_dual,
)
from junqi.state import WIN_SCORE
from scripts.train_nnue import (
    _build_klein_perm_tables,
    _compute_quiet_damp,
    _eval_split_metrics,
)


@torch.no_grad()
def _batch_macro_wdl_values(
    net: JunqiNet, states_62ch: np.ndarray, device: str, batch_size: int = 1024
) -> np.ndarray:
    nn.Module.train(net, False)
    n = len(states_62ch)
    out = np.zeros(n, dtype=np.float32)
    for b0 in range(0, n, batch_size):
        xs = torch.from_numpy(states_62ch[b0 : b0 + batch_size]).float().to(device)
        _, v_logits = net(xs)
        probs = F.softmax(v_logits, dim=-1)
        out[b0 : b0 + batch_size] = (probs[:, 0] - probs[:, 2]).cpu().numpy()
    return out


def _phase_buckets_from_xu(xu: np.ndarray, num_buckets: int = NNUE_NUM_BUCKETS) -> np.ndarray:
    hb = xu[:, 1616:1625].argmax(axis=1)
    return np.clip((hb + 1) >> 1, 0, max(1, num_buckets) - 1)


def train_nnue_v8_pipeline(
    out_path: str = "models/nnue_v8_mb.jnnue",
    teacher_dir: str = "datasets/p2_teacher_v8_nnue_62ch",
    p1_dir: str = "datasets/p1_v7_74ch",
    wdl_teacher_path: str = "models/v7_4_soup_74ch_wdl_rl.pt",
    warmstart_nnue_path: str = "models/nnue_v5_mb.jnnue",
    report_path: str = "reports/nnue_v8_mb_train.json",
    *,
    num_buckets: int = NNUE_NUM_BUCKETS,
    epochs: int = 18,
    batch_size: int = 512,
    lr: float = 6.0e-4,
    dropout_p: float = 0.12,
    p1_sample_limit: int = 36000,
    val_scale: float = 150.0,
    seed: int = 20261203,
    device: str | None = None,
) -> Dict[str, Any]:
    protected_nnue = {
        os.path.abspath("models/nnue_v1.jnnue"),
        os.path.abspath("models/nnue_v2.jnnue"),
        os.path.abspath("models/nnue_v4_v5co.jnnue"),
        os.path.abspath("models/nnue_v5_mb.jnnue"),
        os.path.abspath("models/nnue_v6_mb.jnnue"),
        os.path.abspath("models/nnue_v7_mb.jnnue"),
    }
    if os.path.abspath(out_path) in protected_nnue:
        raise ValueError(f"硬约束拦截：禁止覆盖受保护或历史基线 NNUE 权重 {out_path}！")

    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    wdl_net = JunqiNet.load_from_file(wdl_teacher_path, device=device)
    print(
        f"[NNUE-v8] 加载宏观 WDL 教师: {wdl_teacher_path} "
        f"(in_ch={wdl_net.in_channels}, attn={wdl_net.attn_blocks}, macro_wdl={getattr(wdl_net, 'use_macro_wdl', False)})",
        flush=True,
    )

    # ---------------- 1. 组装严格零泄漏 + 零漂移训练集 ----------------
    tr_t_path = os.path.join(teacher_dir, "train.npz")
    va_t_path = os.path.join(teacher_dir, "val.npz")
    if not (os.path.isfile(tr_t_path) and os.path.isfile(va_t_path)):
        raise FileNotFoundError(f"缺少零漂移教师集：{tr_t_path} 或 {va_t_path}")

    states_parts: List[np.ndarray] = []
    has_v_parts: List[np.ndarray] = []
    val_z_parts: List[np.ndarray] = []
    has_s_parts: List[np.ndarray] = []
    search_s_parts: List[np.ndarray] = []

    with np.load(tr_t_path) as d:
        st_t = d["states"][:, :62].astype(np.float32).copy()
        assert float(np.abs(st_t[:, 35]).max()) == 0.0, "违规：teacher_v8 train ch35 != 0"
        hv_t = d["has_values"].astype(bool).copy()
        vz_t = d["values"].astype(np.float32).copy()
        deg_t = d["teacher_degraded"].astype(bool)
        tb_t = d["teacher_best_score"].astype(np.float32)
        hs_t = (~deg_t) & (np.abs(tb_t) < WIN_SCORE * 0.4)
        states_parts.append(st_t)
        has_v_parts.append(hv_t)
        val_z_parts.append(vz_t)
        has_s_parts.append(hs_t)
        search_s_parts.append(np.clip(tb_t, -400.0, 400.0))

    p1_tr_npz = os.path.join(p1_dir, "train.npz")
    with np.load(p1_tr_npz) as d:
        hv_all = np.where(d["has_values"].astype(bool))[0]
        sel = rng.choice(hv_all, size=min(p1_sample_limit, len(hv_all)), replace=False)
        st_p1 = d["states"][sel, :62].astype(np.float32).copy()
        assert float(np.abs(st_p1[:, 35]).max()) == 0.0, "违规：p1 train ch35 != 0"
        states_parts.append(st_p1)
        has_v_parts.append(np.ones(len(sel), dtype=bool))
        val_z_parts.append(d["values"][sel].astype(np.float32).copy())
        has_s_parts.append(np.zeros(len(sel), dtype=bool))
        search_s_parts.append(np.zeros(len(sel), dtype=np.float32))

    tr_states = np.concatenate(states_parts, axis=0)
    tr_has_v = np.concatenate(has_v_parts, axis=0)
    tr_val_z = np.concatenate(val_z_parts, axis=0)
    tr_has_s_raw = np.concatenate(has_s_parts, axis=0)
    tr_search_s = np.concatenate(search_s_parts, axis=0)

    valid_tr = tr_states[:, 0:24].sum(axis=(1, 2, 3)) > 0.5
    tr_states = tr_states[valid_tr]
    tr_has_v = tr_has_v[valid_tr]
    tr_val_z = tr_val_z[valid_tr]
    tr_has_s_raw = tr_has_s_raw[valid_tr]
    tr_search_s = tr_search_s[valid_tr]

    print(f"[NNUE-v8] 提取训练集稀疏特征 + Batch 70/71 C++ 基线分 + V7.4_Soup WDL (N={len(tr_states):,}) ...", flush=True)
    tr_xu, tr_xt = extract_nnue_dense_from_62ch(tr_states, is_seat_turn=True)
    tr_exp = eval_expert_from_62ch_batch(tr_states)
    tr_qdamp = _compute_quiet_damp(tr_states)
    tr_v74 = _batch_macro_wdl_values(wdl_net, tr_states, device=device)
    tr_pb = _phase_buckets_from_xu(tr_xu, num_buckets)

    # 过滤一步悬子跳变 > 85 分的极端战术噪声，专注静步前瞻/构型/攻防势能残差
    tr_has_s = tr_has_s_raw & (np.abs(tr_search_s - tr_exp) <= 85.0)
    global_tempo = float(np.median(tr_search_s[tr_has_s] - tr_exp[tr_has_s])) if tr_has_s.any() else 0.0
    pb_tempo_offsets = np.full(num_buckets, global_tempo, dtype=np.float32)
    pb_raw_mae = {}
    for pb in range(num_buckets):
        m_pb = tr_has_s & (tr_pb == pb)
        if m_pb.sum() >= 50:
            diff_pb = tr_search_s[m_pb] - tr_exp[m_pb]
            pb_tempo_offsets[pb] = float(np.median(diff_pb))
            pb_raw_mae[f"pb_{pb}"] = {
                "n": int(m_pb.sum()),
                "raw_median": round(float(np.median(diff_pb)), 2),
                "debiased_mae": round(float(np.abs(diff_pb - pb_tempo_offsets[pb]).mean()), 2),
            }
    # 真正逐桶扣除先手权偏置（彻底修复旧脚本只打印不生效的缺陷！）
    tr_search_s = (tr_search_s - pb_tempo_offsets[tr_pb]).astype(np.float32)
    print(
        f"[NNUE-v8] 零漂移分桶先手去偏完成: global={global_tempo:+.2f}, "
        f"pb_offsets={np.round(pb_tempo_offsets, 2).tolist()} | detail={pb_raw_mae}",
        flush=True,
    )

    # V7.4_Soup 宏观 WDL 同步分桶去偏，融合 25% 官方 list.cfg 终局真值 + 75% V7.4_Soup
    pb_wdl_offsets = np.zeros(num_buckets, dtype=np.float32)
    for pb in range(num_buckets):
        m_pb = tr_pb == pb
        if m_pb.sum() >= 50:
            pb_wdl_offsets[pb] = float(np.median(tr_v74[m_pb]))
    tr_v74_centered = np.clip(tr_v74 - pb_wdl_offsets[tr_pb], -0.96, 0.96).astype(np.float32)
    tr_target_u = np.where(tr_has_v, 0.25 * tr_val_z + 0.75 * tr_v74_centered, tr_v74_centered).astype(np.float32)

    del wdl_net
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ---------------- 2. 准备独立零漂移验证集 & 冻结终验测试集 ----------------
    def _prep_eval_set(npz_path: str, is_teacher_npz: bool) -> Dict[str, np.ndarray]:
        with np.load(npz_path) as d:
            st = d["states"][:, :62].astype(np.float32).copy()
            assert float(np.abs(st[:, 35]).max()) == 0.0, f"违规：{npz_path} ch35 != 0"
            vm = st[:, 0:24].sum(axis=(1, 2, 3)) > 0.5
            st = st[vm]
            hv = d["has_values"].astype(bool)[vm]
            vz = d["values"].astype(np.float32)[vm]
            xu, xt = extract_nnue_dense_from_62ch(st, is_seat_turn=True)
            exp = eval_expert_from_62ch_batch(st)
            qd = _compute_quiet_damp(st)
            pb = _phase_buckets_from_xu(xu, num_buckets)
            if is_teacher_npz:
                deg = d["teacher_degraded"].astype(bool)[vm]
                raw_tb = np.clip(d["teacher_best_score"].astype(np.float32)[vm], -400.0, 400.0)
                hs = (~deg) & (np.abs(raw_tb) < WIN_SCORE * 0.4) & (np.abs(raw_tb - exp) <= 85.0)
                tb = (raw_tb - pb_tempo_offsets[pb]).astype(np.float32)
            else:
                tb = np.zeros(len(st), dtype=np.float32)
                hs = np.zeros(len(st), dtype=bool)
        return {"xu": xu, "xt": xt, "exp": exp, "qd": qd, "pb": pb, "hv": hv, "vz": vz, "hs": hs, "tb": tb}

    va_t8 = _prep_eval_set(va_t_path, is_teacher_npz=True)
    va_p1 = _prep_eval_set(os.path.join(p1_dir, "val.npz"), is_teacher_npz=False)
    te_p1 = _prep_eval_set(os.path.join(p1_dir, "test.npz"), is_teacher_npz=False)

    # ---------------- 3. 热启动自现役 nnue_v5_mb + QAT-STE 训练 ----------------
    model = TorchDualPerspectiveNNUE(num_buckets=num_buckets).to(device)
    q_ws = QuantizedNNUE.load(warmstart_nnue_path)
    model.load_from_quantized(q_ws)
    print(f"[NNUE-v8] 从现役霸主无损反量化热启动: {warmstart_nnue_path} (buckets={q_ws.num_buckets})", flush=True)

    pb_scales_t = torch.tensor([150.0, 125.0, 92.0, 95.0, 112.0], dtype=torch.float32, device=device)
    head_params = [model.b1, model.w2, model.b2, model.w_out]
    param_groups = [
        {"params": [model.w1], "lr": lr * 0.25, "weight_decay": 4.0e-3},
        {"params": head_params, "lr": lr * 0.45, "weight_decay": 6.0e-4},
    ]
    if model.num_buckets > 1 and model.w2_delta is not None:
        param_groups.append({
            "params": [model.w2_delta, model.b2_delta, model.w_out_delta],
            "lr": lr * 0.65,
            "weight_decay": 6.0e-4,
        })
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    perms_gpu = [torch.from_numpy(p).long().to(device) for p in _build_klein_perm_tables()]
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.996

    @torch.no_grad()
    def _predict_deltas(xu_np: np.ndarray, xt_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = np.zeros(len(xu_np), dtype=np.float32)
        for b0 in range(0, len(xu_np), 2048):
            u_t = torch.from_numpy(xu_np[b0 : b0 + 2048]).float().to(device)
            t_t = torch.from_numpy(xt_np[b0 : b0 + 2048]).float().to(device)
            out[b0 : b0 + 2048] = model(u_t, t_t, qat=True).cpu().numpy()
        return out

    def _compute_val_sel(d_vt: np.ndarray, d_vp1: np.ndarray) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, float]]:
        m_vt_100 = _eval_split_metrics(
            va_t8["exp"], d_vt, va_t8["qd"],
            has_val=va_t8["hv"], val_z=va_t8["vz"], has_search=va_t8["hs"], search_sc=va_t8["tb"],
            scale=val_scale, blend=1.00,
        )
        m_vt_040 = _eval_split_metrics(
            va_t8["exp"], d_vt, va_t8["qd"],
            has_val=va_t8["hv"], val_z=va_t8["vz"], has_search=va_t8["hs"], search_sc=va_t8["tb"],
            scale=val_scale, blend=0.40,
        )
        m_vp1_100 = _eval_split_metrics(
            va_p1["exp"], d_vp1, va_p1["qd"],
            has_val=va_p1["hv"], val_z=va_p1["vz"], has_search=va_p1["hs"], search_sc=va_p1["tb"],
            scale=val_scale, blend=1.00,
        )
        m_vp1_040 = _eval_split_metrics(
            va_p1["exp"], d_vp1, va_p1["qd"],
            has_val=va_p1["hv"], val_z=va_p1["vz"], has_search=va_p1["hs"], search_sc=va_p1["tb"],
            scale=val_scale, blend=0.40,
        )
        # 重点兼顾实战融合档 blend=0.40 与满幅档 blend=1.00，防过度放大残差破坏专家先验
        sel = (
            (m_vt_040["search_mae_base"] - m_vt_040["search_mae_nnue"]) * 2.2
            + (m_vt_100["search_mae_base"] - m_vt_100["search_mae_nnue"]) * 1.2
            + (m_vp1_040["decisive_auc_nnue"] - m_vp1_040["decisive_auc_base"]) * 160.0
            + (m_vp1_100["decisive_auc_nnue"] - m_vp1_100["decisive_auc_base"]) * 140.0
            + (m_vp1_040["wdl_mae_base"] - m_vp1_040["wdl_mae_nnue"]) * 80.0
            + (m_vp1_100["wdl_mae_base"] - m_vp1_100["wdl_mae_nnue"]) * 60.0
        )
        return sel, m_vt_040, m_vt_100, m_vp1_100

    def _eval_calibrated(raw_vt: np.ndarray, raw_vp1: np.ndarray) -> Tuple[float, List[float], Dict[str, float], Dict[str, float], Dict[str, float]]:
        gammas = [1.0] * num_buckets
        cur_vt = raw_vt.copy()
        cur_vp1 = raw_vp1.copy()
        for pb in range(num_buckets):
            best_g = 1.0
            best_sc = _compute_val_sel(cur_vt, cur_vp1)[0]
            for g in np.linspace(0.60, 1.25, 27):
                c_vt = cur_vt.copy()
                c_vt[va_t8["pb"] == pb] = np.clip(raw_vt[va_t8["pb"] == pb] * g, -80.0, 80.0)
                c_vp1 = cur_vp1.copy()
                c_vp1[va_p1["pb"] == pb] = np.clip(raw_vp1[va_p1["pb"] == pb] * g, -80.0, 80.0)
                sc_g = _compute_val_sel(c_vt, c_vp1)[0]
                if sc_g > best_sc + 1e-4:
                    best_sc = sc_g
                    best_g = float(g)
            gammas[pb] = round(best_g, 3)
            cur_vt[va_t8["pb"] == pb] = np.clip(raw_vt[va_t8["pb"] == pb] * best_g, -80.0, 80.0)
            cur_vp1[va_p1["pb"] == pb] = np.clip(raw_vp1[va_p1["pb"] == pb] * best_g, -80.0, 80.0)
        sc_f, m40, m100, mp1 = _compute_val_sel(cur_vt, cur_vp1)
        return sc_f, gammas, m40, m100, mp1

    # 打印 Ep 00 热启动基线 (nnue_v5_mb)
    ws_vt = _predict_deltas(va_t8["xu"], va_t8["xt"])
    ws_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
    ws_sel_raw, ws_m40_raw, ws_m100_raw, ws_mp1_raw = _compute_val_sel(ws_vt, ws_vp1)
    ws_sel, ws_gammas, ws_m40, ws_m100, ws_mp1 = _eval_calibrated(ws_vt, ws_vp1)
    print(
        f"[NNUE-v8] Ep 00 (现役 v5_mb 原始) | V8-Val MAE@0.40: {ws_m40_raw['search_mae_base']:.2f}->{ws_m40_raw['search_mae_nnue']:.2f} "
        f"| MAE@1.00: {ws_m100_raw['search_mae_nnue']:.2f} | p1_val AUC={ws_mp1_raw['decisive_auc_nnue']:.4f} | sel_raw={ws_sel_raw:+.3f}",
        flush=True,
    )
    print(
        f"[NNUE-v8] Ep 00 (现役 v5_mb 校准) | V8-Val MAE@0.40: {ws_m40['search_mae_nnue']:.2f} "
        f"| MAE@1.00: {ws_m100['search_mae_nnue']:.2f} | sel_cal={ws_sel:+.3f} g={ws_gammas}",
        flush=True,
    )

    best_metric = ws_sel
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_ep = 0
    best_gammas = ws_gammas
    history: List[Dict[str, Any]] = []
    n_tr = len(tr_xu)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        ep_loss = 0.0
        steps = 0

        for b0 in range(0, n_tr, batch_size):
            idx = order[b0 : b0 + batch_size]
            if len(idx) < 8:
                continue
            xu_b = torch.from_numpy(tr_xu[idx]).float().to(device)
            xt_b = torch.from_numpy(tr_xt[idx]).float().to(device)
            exp_b = torch.from_numpy(tr_exp[idx]).float().to(device)
            qd_b = torch.from_numpy(tr_qdamp[idx]).float().to(device)
            tu_b = torch.from_numpy(tr_target_u[idx]).float().to(device)
            hs_b = torch.from_numpy(tr_has_s[idx]).bool().to(device)
            ts_b = torch.from_numpy(tr_search_s[idx]).float().to(device)

            perm = perms_gpu[int(rng.randint(0, 4))]
            xu_aug = xu_b[:, perm]
            xt_aug = xt_b[:, perm]

            delta = model(xu_aug, xt_aug, qat=True, dropout_p=dropout_p)
            tot_pred = exp_b + qd_b * delta

            hb_b = xu_aug[:, 1616:1625].argmax(dim=-1)
            pb_b = torch.clamp((hb_b + 1) >> 1, 0, num_buckets - 1)
            s_cal_b = pb_scales_t[pb_b]
            u_pred = torch.tanh(tot_pred / s_cal_b)

            wdl_loss = F.mse_loss(u_pred, tu_b)
            if hs_b.any():
                # 同时监督满幅残差与 0.40 融合档方向的 SmoothL1，确保 0.40 权重下零过冲
                s_loss = F.smooth_l1_loss(tot_pred[hs_b], ts_b[hs_b], beta=14.0) / 20.0
            else:
                s_loss = wdl_loss.new_tensor(0.0)

            reg_loss = (delta / 35.0).pow(2).mean() * 0.025
            if model.w2_delta is not None and model.w_out_delta is not None:
                reg_loss = reg_loss + (
                    model.w2_delta.pow(2).mean() * 0.012
                    + (model.w_out_delta / 20.0).pow(2).mean() * 0.012
                )
            loss = 2.1 * s_loss + 1.8 * wdl_loss + reg_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema_sd[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)

            ep_loss += float(loss.item())
            steps += 1

        sched.step()
        d_vt = _predict_deltas(va_t8["xu"], va_t8["xt"])
        d_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
        sel, ep_gammas, m40, m100, mp1 = _eval_calibrated(d_vt, d_vp1)
        row = {
            "epoch": ep,
            "loss": round(ep_loss / max(1, steps), 5),
            "teacher_v8_val_040": m40,
            "teacher_v8_val_100": m100,
            "p1_val_100": mp1,
            "pb_gammas": ep_gammas,
            "sel_score": round(sel, 3),
        }
        history.append(row)
        print(
            f"[NNUE-v8] Ep {ep:02d}/{epochs} | loss={row['loss']:.5f} | "
            f"V8-Val@0.40: {m40['search_mae_base']:.2f}->{m40['search_mae_nnue']:.2f} "
            f"| @1.00: {m100['search_mae_nnue']:.2f} (Corr {m100['search_corr_base']:.4f}->{m100['search_corr_nnue']:.4f}) | "
            f"p1_val AUC: {mp1['decisive_auc_base']:.4f}->{mp1['decisive_auc_nnue']:.4f} "
            f"MAE: {mp1['wdl_mae_base']:.4f}->{mp1['wdl_mae_nnue']:.4f} | sel_cal={sel:+.3f}",
            flush=True,
        )
        if sel > best_metric:
            best_metric = sel
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_ep = ep
            best_gammas = ep_gammas

    # 对比验证集最佳单轮 vs EMA 平滑快照
    model.load_state_dict(ema_sd)
    ema_vt = _predict_deltas(va_t8["xu"], va_t8["xt"])
    ema_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
    ema_sel, ema_gammas, _, _, _ = _eval_calibrated(ema_vt, ema_vp1)
    selected_tag = f"ep_{best_ep}"
    pb_gammas = best_gammas
    if ema_sel > best_metric:
        print(f"[NNUE-v8] EMA 胜出 ({ema_sel:+.3f} > {best_metric:+.3f})，采用 EMA 导出。", flush=True)
        best_metric = ema_sel
        selected_tag = f"ema_ep_{epochs}"
        pb_gammas = ema_gammas
    else:
        model.load_state_dict(best_sd)
        print(f"[NNUE-v8] 采用 Ep={best_ep} (sel_cal={best_metric:+.3f} >= EMA {ema_sel:+.3f})。", flush=True)

    # 应用验证集五分桶读出幅度校准系数（严禁触碰 te_p1）
    if model.num_buckets > 1 and model.w_out_delta is not None:
        with torch.no_grad():
            wo_eff = model.w_out.unsqueeze(0) + model.w_out_delta
            g_t = torch.tensor(pb_gammas, dtype=wo_eff.dtype, device=wo_eff.device).unsqueeze(-1)
            wo_cal = wo_eff * g_t
            wo_mean = wo_cal.mean(dim=0)
            model.w_out.copy_(wo_mean)
            model.w_out_delta.copy_(wo_cal - wo_mean.unsqueeze(0))
        print(f"[NNUE-v8] 应用验证集五分桶读出幅度校准: pb_gammas = {pb_gammas}", flush=True)

    q_nnue = model.export_quantized()
    q_nnue.save(out_path)
    load_global_nnue_dual(out_path)

    with open(out_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    # ---------------- 4. 真实 INT16 导出模型在零漂移 val 与冻结 p1_v7_74ch/test 上同口径横评 ----------------
    q_d_vt = q_nnue.eval_dense_batch(va_t8["xu"], va_t8["xt"])
    q_d_te = q_nnue.eval_dense_batch(te_p1["xu"], te_p1["xt"])

    blend_sweep: Dict[str, Any] = {}
    for bw in (0.25, 0.35, 0.40, 0.50, 1.00):
        blend_sweep[f"{bw:.2f}"] = {
            "teacher_v8_val": _eval_split_metrics(
                va_t8["exp"], q_d_vt, va_t8["qd"],
                has_val=va_t8["hv"], val_z=va_t8["vz"], has_search=va_t8["hs"], search_sc=va_t8["tb"],
                scale=val_scale, blend=bw,
            ),
            "p1_test": _eval_split_metrics(
                te_p1["exp"], q_d_te, te_p1["qd"],
                has_val=te_p1["hv"], val_z=te_p1["vz"], has_search=te_p1["hs"], search_sc=te_p1["tb"],
                scale=val_scale, blend=bw,
            ),
        }

    # 五分桶 MAE 增益明细（同时报 blend=0.40 与 1.00）
    bucket_breakdown: Dict[str, Any] = {}
    for pb in range(num_buckets):
        m_pb = (va_t8["pb"] == pb) & va_t8["hs"]
        if m_pb.any():
            b_base = float(np.abs(va_t8["exp"][m_pb] - va_t8["tb"][m_pb]).mean())
            b_040 = float(np.abs((va_t8["exp"][m_pb] + 0.40 * va_t8["qd"][m_pb] * q_d_vt[m_pb]) - va_t8["tb"][m_pb]).mean())
            b_100 = float(np.abs((va_t8["exp"][m_pb] + va_t8["qd"][m_pb] * q_d_vt[m_pb]) - va_t8["tb"][m_pb]).mean())
            bucket_breakdown[f"pb_{pb}"] = {
                "count": int(m_pb.sum()),
                "mae_base": round(b_base, 3),
                "mae_040": round(b_040, 3),
                "gain_040": round(b_base - b_040, 3),
                "mae_100": round(b_100, 3),
                "gain_100": round(b_base - b_100, 3),
            }

    # 同口径横评现役 nnue_v5_mb 与 nnue_v4_v5co
    baseline_cmp: Dict[str, Any] = {}
    for tag, ref_p in (("v5_mb", "models/nnue_v5_mb.jnnue"), ("v4_v5co", "models/nnue_v4_v5co.jnnue")):
        if os.path.isfile(ref_p):
            q_ref = QuantizedNNUE.load(ref_p)
            r_vt = q_ref.eval_dense_batch(va_t8["xu"], va_t8["xt"])
            r_te = q_ref.eval_dense_batch(te_p1["xu"], te_p1["xt"])
            baseline_cmp[tag] = {}
            for bw in (0.40, 1.00):
                baseline_cmp[tag][f"{bw:.2f}"] = {
                    "teacher_v8_val": _eval_split_metrics(
                        va_t8["exp"], r_vt, va_t8["qd"],
                        has_val=va_t8["hv"], val_z=va_t8["vz"], has_search=va_t8["hs"], search_sc=va_t8["tb"],
                        scale=val_scale, blend=bw,
                    ),
                    "p1_test": _eval_split_metrics(
                        te_p1["exp"], r_te, te_p1["qd"],
                        has_val=te_p1["hv"], val_z=te_p1["vz"], has_search=te_p1["hs"], search_sc=te_p1["tb"],
                        scale=val_scale, blend=bw,
                    ),
                }

    summary = {
        "stage": "P1/P2/P4 Zero-Drift Multi-Bucket INT16 NNUE Distillation (nnue_v8_mb)",
        "out_path": out_path,
        "sha256": sha256,
        "file_bytes": os.path.getsize(out_path),
        "warmstart_nnue": warmstart_nnue_path,
        "wdl_teacher_used": wdl_teacher_path,
        "teacher_dir": teacher_dir,
        "p1_dir": p1_dir,
        "num_buckets": int(num_buckets),
        "train_samples": int(n_tr),
        "selected_epoch": best_ep,
        "selected_checkpoint": selected_tag,
        "pb_tempo_offsets": [round(float(x), 3) for x in pb_tempo_offsets],
        "pb_wdl_offsets": [round(float(x), 4) for x in pb_wdl_offsets],
        "pb_val_gammas": pb_gammas,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "blend_sweep": blend_sweep,
        "bucket_val_breakdown": bucket_breakdown,
        "baseline_comparison": baseline_cmp,
        "history": history,
    }
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    m40_f = blend_sweep["0.40"]["teacher_v8_val"]
    m100_f = blend_sweep["1.00"]["teacher_v8_val"]
    t40_f = blend_sweep["0.40"]["p1_test"]
    t100_f = blend_sweep["1.00"]["p1_test"]
    v5_m40 = baseline_cmp.get("v5_mb", {}).get("0.40", {}).get("teacher_v8_val", {})
    v5_t100 = baseline_cmp.get("v5_mb", {}).get("1.00", {}).get("p1_test", {})
    print(
        f"\n[NNUE-v8] 完成 (耗时 {summary['elapsed_sec']:.1f}s, 选型={selected_tag}, 体积={summary['file_bytes']/1024:.1f} KB) -> {out_path}\n"
        f"  零漂移 V8-Val @0.40 : SearchMAE {m40_f['search_mae_base']:.2f} -> v8={m40_f['search_mae_nnue']:.2f} "
        f"(vs v5_mb={v5_m40.get('search_mae_nnue', 0):.2f}) | @1.00: v8={m100_f['search_mae_nnue']:.2f}\n"
        f"  冻结 p1_test  @0.40 : AUC {t40_f['decisive_auc_base']:.4f} -> v8={t40_f['decisive_auc_nnue']:.4f} "
        f"| @1.00: v8={t100_f['decisive_auc_nnue']:.4f} (vs v5_mb={v5_t100.get('decisive_auc_nnue', 0):.4f})\n"
        f"  五分桶明细: {bucket_breakdown}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Batch 72 zero-drift NNUE v8")
    ap.add_argument("--out-path", default="models/nnue_v8_mb.jnnue")
    ap.add_argument("--teacher-dir", default="datasets/p2_teacher_v8_nnue_62ch")
    ap.add_argument("--p1-dir", default="datasets/p1_v7_74ch")
    ap.add_argument("--wdl-teacher", default="models/v7_4_soup_74ch_wdl_rl.pt")
    ap.add_argument("--warmstart", default="models/nnue_v5_mb.jnnue")
    ap.add_argument("--report-path", default="reports/nnue_v8_mb_train.json")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--p1-limit", type=int, default=36000)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    train_nnue_v8_pipeline(
        out_path=args.out_path,
        teacher_dir=args.teacher_dir,
        p1_dir=args.p1_dir,
        wdl_teacher_path=args.wdl_teacher,
        warmstart_nnue_path=args.warmstart,
        report_path=args.report_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout_p=args.dropout,
        p1_sample_limit=args.p1_limit,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
