"""Batch 77 — NNUE v10 (v3 格式: 1728 -> 192x2 -> 32 -> 1, 5 阶段分桶) 零漂移蒸馏训练管线。

阶段归属：P1 / P2 / P4（NNUE v3 架构升维 + 80 维纯公共战术特征 + 双份零漂移教师联合蒸馏）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2

核心升级（直击 nnue_v9 同容积平手瓶颈）：
1. 特征与容量换代（v2 1648x128 -> v3 1728x192）：
   - 新增 80 维纯公共战术特征（行营军阶档位、行营敌军围攻计数、司令/军长在营与暴露、炸弹震慑、独苗工兵破雷、高营和棋护盾等）；
   - 隐层增宽至 H1=192（AVX2 12-YMM 零溢出寄存器累加，24.8KB 单桶权重严控在 32KB L1D 内）；
   - 从现役霸主 `models/nnue_v8_mb.jnnue` 逐位 0.0 零扰动升维热启动。
2. 联合双份零漂移深搜教师 + 严格去重零泄漏防护：
   - 合并 `datasets/p2_teacher_v9_nnue_62ch/train.npz` (44k) + `datasets/p2_teacher_v8_nnue_62ch/train.npz` (32k)
     （两者均为 Batch 70/71 纯手工 `nnue_weight=0.0` 零漂移深搜教师）+ `p1_v7_74ch/train.npz`；
   - 以 64-bit blake2b 状态字节签名严格去重，并物理剔除任何与 `teacher_v9_val`、`p1_val`、`p1_test` 重叠的样本。
3. 两阶段差异化梯度调度 + 精确 1728 维 Klein 四元群增强 + 0.40 实战融合档协同监督：
   - 前 4 轮（新特征/新神经元暖身）：旧 1648x128 核心低梯度保护（0.08x），让新增 80 维特征与 64 个神经元优先吸收纯战术残差；
   - 后 20 轮联合余弦退火（QAT-STE + EMA 0.996）；
   - 同步监督 `blend=1.00` 与实战融合档 `blend=0.40` WDL/Search 目标，验证集分桶 gamma 严控 `[0.75, 1.15]` 防残局过冲。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junqi.net import JunqiNet
from junqi.nnue import (
    NNUE_H1,
    NNUE_H1_V3,
    NNUE_INPUT_DIM,
    NNUE_INPUT_DIM_V3,
    NNUE_NUM_BUCKETS,
    QuantizedNNUE,
    TorchDualPerspectiveNNUE,
    eval_expert_from_62ch_batch,
    extract_nnue_dense_from_62ch,
    load_global_nnue_dual,
)
from junqi.state import WIN_SCORE
from scripts.train_nnue import _compute_quiet_damp, _eval_split_metrics


def _build_klein_perm_tables_v3() -> List[np.ndarray]:
    """预计算 Klein 四元群在 1,728 维 NNUE v3 稀疏特征空间上的精确列置换表。"""
    camp_list = [11, 13, 17, 21, 23, 36, 38, 42, 46, 48]
    camp_pos_to_ci = {pos: ci for ci, pos in enumerate(camp_list)}

    perms: List[np.ndarray] = []
    for mode in range(4):
        idx_map = np.arange(NNUE_INPUT_DIM_V3, dtype=np.int64)
        for pos in range(60):
            r, c = divmod(pos, 5)
            nr = (11 - r) if (mode in (1, 3)) else r
            nc = (4 - c) if (mode in (2, 3)) else c
            src_pos = nr * 5 + nc
            for k in range(12):
                idx_map[pos * 12 + k] = src_pos * 12 + k
                idx_map[720 + pos * 12 + k] = 720 + src_pos * 12 + k
            idx_map[1440 + pos] = 1440 + src_pos
        for ci, pos in enumerate(camp_list):
            r, c = divmod(pos, 5)
            nr = (11 - r) if (mode in (1, 3)) else r
            nc = (4 - c) if (mode in (2, 3)) else c
            src_ci = camp_pos_to_ci[nr * 5 + nc]
            # v2 camp occupancy & contested [1596..1615]
            idx_map[1596 + ci * 2] = 1596 + src_ci * 2
            idx_map[1596 + ci * 2 + 1] = 1596 + src_ci * 2 + 1
            # v3 camp rank tiers [1648..1687]
            for t in range(4):
                idx_map[1648 + ci * 4 + t] = 1648 + src_ci * 4 + t
            # v3 camp enemy siege [1688..1707]
            idx_map[1688 + ci * 2] = 1688 + src_ci * 2
            idx_map[1688 + ci * 2 + 1] = 1688 + src_ci * 2 + 1
        # [1708..1727] 全局战略/残局标志对 4 种 Klein 对称变换均严格不变
        perms.append(idx_map)
    return perms


def _state_sig_bytes(st_row: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(st_row, dtype=np.float32).tobytes(), digest_size=12).digest()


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


def train_nnue_v10_v3_pipeline(
    out_path: str = "models/nnue_v10_v3_mb.jnnue",
    teacher_primary_dir: str = "datasets/p2_teacher_v9_nnue_62ch",
    teacher_secondary_dir: str = "datasets/p2_teacher_v8_nnue_62ch",
    p1_dir: str = "datasets/p1_v7_74ch",
    wdl_teacher_path: str = "models/v7_5_74ch_wdl_rl.pt",
    warmstart_nnue_path: str = "models/nnue_v8_mb.jnnue",
    report_path: str = "reports/nnue_v10_v3_mb_train.json",
    *,
    num_buckets: int = NNUE_NUM_BUCKETS,
    epochs: int = 24,
    warmup_epochs: int = 4,
    batch_size: int = 512,
    lr: float = 6.5e-4,
    dropout_p: float = 0.14,
    p1_sample_limit: int = 44000,
    val_scale: float = 150.0,
    gamma_max: float = 1.15,
    endgame_gamma_max: float | None = None,
    old_w1_joint_scale: float = 0.30,
    old_w2_joint_scale: float = 0.70,
    endgame_delta_grad_scale: float = 1.0,
    ws_anchor_reg: float = 0.0,
    delta_reg: float = 0.028,
    seed: int = 20261205,
    device: str | None = None,
) -> Dict[str, Any]:
    protected_nnue = {
        os.path.abspath("models/nnue_v1.jnnue"),
        os.path.abspath("models/nnue_v2.jnnue"),
        os.path.abspath("models/nnue_v4_v5co.jnnue"),
        os.path.abspath("models/nnue_v5_mb.jnnue"),
        os.path.abspath("models/nnue_v6_mb.jnnue"),
        os.path.abspath("models/nnue_v7_mb.jnnue"),
        os.path.abspath("models/nnue_v8_mb.jnnue"),
        os.path.abspath("models/nnue_v9_mb.jnnue"),
        os.path.abspath("models/nnue_v10_v3_mb.jnnue"),
        os.path.abspath("models/nnue_v10c_v3_mb.jnnue"),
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
        f"[NNUE-v10-v3] 加载宏观 WDL 教师: {wdl_teacher_path} "
        f"(in_ch={wdl_net.in_channels}, attn={wdl_net.attn_blocks}, macro_wdl={getattr(wdl_net, 'use_macro_wdl', False)})",
        flush=True,
    )

    # ---------------- 1. 收集所有 Val/Test 签名用于严格零泄漏隔离 ----------------
    va_t_path = os.path.join(teacher_primary_dir, "val.npz")
    va_p1_path = os.path.join(p1_dir, "val.npz")
    te_p1_path = os.path.join(p1_dir, "test.npz")
    va_t8_path = os.path.join(teacher_secondary_dir, "val.npz")

    forbidden_sigs: Set[bytes] = set()
    for eval_p in (va_t_path, va_p1_path, te_p1_path, va_t8_path):
        if os.path.isfile(eval_p):
            with np.load(eval_p) as d:
                st_e = d["states"][:, :62].astype(np.float32)
                assert float(np.abs(st_e[:, 35]).max()) == 0.0, f"违规：{eval_p} ch35 != 0"
                for i in range(len(st_e)):
                    forbidden_sigs.add(_state_sig_bytes(st_e[i]))
    print(f"[NNUE-v10-v3] 已登记 {len(forbidden_sigs):,} 个验证/测试态字节签名（物理防泄漏屏障）", flush=True)

    # ---------------- 2. 组装双份零漂移教师 + P1 人类终局训练集 ----------------
    states_parts: List[np.ndarray] = []
    has_v_parts: List[np.ndarray] = []
    val_z_parts: List[np.ndarray] = []
    has_s_parts: List[np.ndarray] = []
    search_s_parts: List[np.ndarray] = []
    seen_teacher_sigs: Set[bytes] = set()
    src_counts: Dict[str, int] = {}

    for tag, tdir in (("teacher_v9_train", teacher_primary_dir), ("teacher_v8_train", teacher_secondary_dir)):
        tr_p = os.path.join(tdir, "train.npz")
        if not os.path.isfile(tr_p):
            continue
        with np.load(tr_p) as d:
            st_t = d["states"][:, :62].astype(np.float32).copy()
            assert float(np.abs(st_t[:, 35]).max()) == 0.0, f"违规：{tr_p} ch35 != 0"
            hv_t = d["has_values"].astype(bool).copy()
            vz_t = d["values"].astype(np.float32).copy()
            deg_t = d["teacher_degraded"].astype(bool)
            tb_t = d["teacher_best_score"].astype(np.float32)

        keep_idx = []
        skipped_leak = 0
        skipped_dup = 0
        for i in range(len(st_t)):
            sig = _state_sig_bytes(st_t[i])
            if sig in forbidden_sigs:
                skipped_leak += 1
                continue
            if sig in seen_teacher_sigs:
                skipped_dup += 1
                continue
            seen_teacher_sigs.add(sig)
            keep_idx.append(i)
        ki = np.asarray(keep_idx, dtype=np.int64)
        hs_t = (~deg_t[ki]) & (np.abs(tb_t[ki]) < WIN_SCORE * 0.4)
        states_parts.append(st_t[ki])
        has_v_parts.append(hv_t[ki])
        val_z_parts.append(vz_t[ki])
        has_s_parts.append(hs_t)
        search_s_parts.append(np.clip(tb_t[ki], -400.0, 400.0))
        src_counts[tag] = int(len(ki))
        print(
            f"[NNUE-v10-v3] 载入 {tag}: 保留 {len(ki):,} (剔除泄漏={skipped_leak}, 去重={skipped_dup})",
            flush=True,
        )

    p1_tr_npz = os.path.join(p1_dir, "train.npz")
    with np.load(p1_tr_npz) as d:
        hv_all = np.where(d["has_values"].astype(bool))[0]
        sel = rng.choice(hv_all, size=min(p1_sample_limit, len(hv_all)), replace=False)
        st_p1 = d["states"][sel, :62].astype(np.float32).copy()
        vz_p1 = d["values"][sel].astype(np.float32).copy()
        assert float(np.abs(st_p1[:, 35]).max()) == 0.0, "违规：p1 train ch35 != 0"

    keep_p1 = [i for i in range(len(st_p1)) if _state_sig_bytes(st_p1[i]) not in forbidden_sigs]
    kp = np.asarray(keep_p1, dtype=np.int64)
    states_parts.append(st_p1[kp])
    has_v_parts.append(np.ones(len(kp), dtype=bool))
    val_z_parts.append(vz_p1[kp])
    has_s_parts.append(np.zeros(len(kp), dtype=bool))
    search_s_parts.append(np.zeros(len(kp), dtype=np.float32))
    src_counts["p1_v7_train"] = int(len(kp))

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

    print(
        f"[NNUE-v10-v3] 提取训练集 1728 维 v3 特征 + 纯手工 C++ 基线分 + V7.5 WDL "
        f"(N={len(tr_states):,}, sources={src_counts}) ...",
        flush=True,
    )
    tr_xu, tr_xt = extract_nnue_dense_from_62ch(tr_states, is_seat_turn=True, input_dim=NNUE_INPUT_DIM_V3)
    tr_exp = eval_expert_from_62ch_batch(tr_states)
    tr_qdamp = _compute_quiet_damp(tr_states)
    tr_v75 = _batch_macro_wdl_values(wdl_net, tr_states, device=device)
    tr_pb = _phase_buckets_from_xu(tr_xu, num_buckets)

    # 过滤一步悬子跳变 > 85 分的极端战术噪声 + 真实逐桶扣除先手偏置
    tr_has_s = tr_has_s_raw & (np.abs(tr_search_s - tr_exp) <= 85.0)
    global_tempo = float(np.median(tr_search_s[tr_has_s] - tr_exp[tr_has_s])) if tr_has_s.any() else 0.0
    pb_tempo_offsets = np.full(num_buckets, global_tempo, dtype=np.float32)
    pb_raw_mae: Dict[str, Any] = {}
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
    tr_search_s = (tr_search_s - pb_tempo_offsets[tr_pb]).astype(np.float32)
    print(
        f"[NNUE-v10-v3] 零漂移分桶先手去偏: global={global_tempo:+.2f}, "
        f"pb_offsets={np.round(pb_tempo_offsets, 2).tolist()} | detail={pb_raw_mae}",
        flush=True,
    )

    pb_wdl_offsets = np.zeros(num_buckets, dtype=np.float32)
    for pb in range(num_buckets):
        m_pb = tr_pb == pb
        if m_pb.sum() >= 50:
            pb_wdl_offsets[pb] = float(np.median(tr_v75[m_pb]))
    tr_v75_centered = np.clip(tr_v75 - pb_wdl_offsets[tr_pb], -0.96, 0.96).astype(np.float32)
    tr_target_u = np.where(tr_has_v, 0.25 * tr_val_z + 0.75 * tr_v75_centered, tr_v75_centered).astype(np.float32)

    del wdl_net
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ---------------- 3. 准备独立零漂移验证集 & 冻结终验集 ----------------
    def _prep_eval_set(npz_path: str, is_teacher_npz: bool) -> Dict[str, np.ndarray]:
        with np.load(npz_path) as d:
            st = d["states"][:, :62].astype(np.float32).copy()
            assert float(np.abs(st[:, 35]).max()) == 0.0, f"违规：{npz_path} ch35 != 0"
            vm = st[:, 0:24].sum(axis=(1, 2, 3)) > 0.5
            st = st[vm]
            hv = d["has_values"].astype(bool)[vm]
            vz = d["values"].astype(np.float32)[vm]
            xu, xt = extract_nnue_dense_from_62ch(st, is_seat_turn=True, input_dim=NNUE_INPUT_DIM_V3)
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

    va_t9 = _prep_eval_set(va_t_path, is_teacher_npz=True)
    va_p1 = _prep_eval_set(va_p1_path, is_teacher_npz=False)
    te_p1 = _prep_eval_set(te_p1_path, is_teacher_npz=False)

    # ---------------- 4. 零扰动升维热启动 (v2 1648x128 -> v3 1728x192) ----------------
    model = TorchDualPerspectiveNNUE(
        input_dim=NNUE_INPUT_DIM_V3,
        h1=NNUE_H1_V3,
        num_buckets=num_buckets,
    ).to(device)
    q_ws = QuantizedNNUE.load(warmstart_nnue_path)
    model.load_from_quantized(q_ws)
    print(
        f"[NNUE-v10-v3] 从现役霸主零扰动升维热启动: {warmstart_nnue_path} "
        f"({q_ws.input_dim}x{q_ws.h1} -> {model.input_dim}x{model.h1}, buckets={q_ws.num_buckets})",
        flush=True,
    )

    # 校验 Step-0 与源 nnue_v8_mb 在验证集上的浮点误差 == 0.0
    @torch.no_grad()
    def _predict_deltas(xu_np: np.ndarray, xt_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = np.zeros(len(xu_np), dtype=np.float32)
        for b0 in range(0, len(xu_np), 2048):
            u_t = torch.from_numpy(xu_np[b0 : b0 + 2048]).float().to(device)
            t_t = torch.from_numpy(xt_np[b0 : b0 + 2048]).float().to(device)
            out[b0 : b0 + 2048] = model(u_t, t_t, qat=True).cpu().numpy()
        return out

    ws_vt = _predict_deltas(va_t9["xu"], va_t9["xt"])
    ref_vt = q_ws.eval_dense_batch(va_t9["xu"][:, : q_ws.input_dim], va_t9["xt"][:, : q_ws.input_dim])
    step0_max_diff = float(np.max(np.abs(ws_vt - ref_vt)))
    assert step0_max_diff < 1e-4, f"Step-0 v2->v3 零扰动热启动失配: max_diff={step0_max_diff}"
    print(f"[NNUE-v10-v3] Step-0 零扰动升维校验通过: max_diff={step0_max_diff:.6f}", flush=True)

    # 构造新旧容量掩码用于两阶段差异化梯度调度（旧 1648x128 核心温和，新 80 特征 + 64 神经元优先学习）
    w1_is_new = torch.ones((NNUE_INPUT_DIM_V3, NNUE_H1_V3), dtype=torch.float32, device=device)
    w1_is_new[:NNUE_INPUT_DIM, :NNUE_H1] = 0.0
    b1_is_new = torch.ones((NNUE_H1_V3,), dtype=torch.float32, device=device)
    b1_is_new[:NNUE_H1] = 0.0
    w2_is_new = torch.zeros((model.h2, NNUE_H1_V3 * 2), dtype=torch.float32, device=device)
    w2_is_new[:, NNUE_H1:NNUE_H1_V3] = 1.0
    w2_is_new[:, NNUE_H1_V3 + NNUE_H1 : NNUE_H1_V3 * 2] = 1.0

    # 保存热启动旧核心锚点快照（用于可选旧核 L2 防漂移正则，锁住 v8_mb 残局锐度）
    ws_w1_old = model.w1[:NNUE_INPUT_DIM, :NNUE_H1].detach().clone()
    ws_w2_old = model.w2.detach().clone()
    ws_w2_delta_old = model.w2_delta.detach().clone() if model.w2_delta is not None else None
    ws_w_out_delta_old = model.w_out_delta.detach().clone() if model.w_out_delta is not None else None
    bucket_g_scale = torch.ones((num_buckets, 1, 1), dtype=torch.float32, device=device)
    if endgame_delta_grad_scale != 1.0:
        bucket_g_scale[0:2] = float(endgame_delta_grad_scale)

    pb_scales_t = torch.tensor([150.0, 125.0, 92.0, 95.0, 112.0], dtype=torch.float32, device=device)
    param_groups = [
        {"params": [model.w1], "lr": lr * 0.70, "weight_decay": 4.5e-3},
        {"params": [model.b1, model.w2, model.b2, model.w_out], "lr": lr * 0.55, "weight_decay": 7.0e-4},
    ]
    if model.num_buckets > 1 and model.w2_delta is not None:
        param_groups.append({
            "params": [model.w2_delta, model.b2_delta, model.w_out_delta],
            "lr": lr * 0.75,
            "weight_decay": 7.0e-4,
        })
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.04)
    perms_gpu = [torch.from_numpy(p).long().to(device) for p in _build_klein_perm_tables_v3()]
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.996

    def _compute_val_sel(d_vt: np.ndarray, d_vp1: np.ndarray) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, float]]:
        m_vt_100 = _eval_split_metrics(
            va_t9["exp"], d_vt, va_t9["qd"],
            has_val=va_t9["hv"], val_z=va_t9["vz"], has_search=va_t9["hs"], search_sc=va_t9["tb"],
            scale=val_scale, blend=1.00,
        )
        m_vt_040 = _eval_split_metrics(
            va_t9["exp"], d_vt, va_t9["qd"],
            has_val=va_t9["hv"], val_z=va_t9["vz"], has_search=va_t9["hs"], search_sc=va_t9["tb"],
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
        sel = (
            (m_vt_040["search_mae_base"] - m_vt_040["search_mae_nnue"]) * 2.5
            + (m_vt_100["search_mae_base"] - m_vt_100["search_mae_nnue"]) * 1.2
            + (m_vp1_040["decisive_auc_nnue"] - m_vp1_040["decisive_auc_base"]) * 180.0
            + (m_vp1_100["decisive_auc_nnue"] - m_vp1_100["decisive_auc_base"]) * 140.0
            + (m_vp1_040["wdl_mae_base"] - m_vp1_040["wdl_mae_nnue"]) * 85.0
            + (m_vp1_100["wdl_mae_base"] - m_vp1_100["wdl_mae_nnue"]) * 60.0
        )
        return sel, m_vt_040, m_vt_100, m_vp1_100

    def _eval_calibrated(raw_vt: np.ndarray, raw_vp1: np.ndarray) -> Tuple[float, List[float], Dict[str, float], Dict[str, float], Dict[str, float]]:
        gammas = [1.0] * num_buckets
        cur_vt = raw_vt.copy()
        cur_vp1 = raw_vp1.copy()
        # 严格限制 gamma，支持为残局桶 pb0/pb1 单独设置更紧上限防止战术过冲
        g_hi_default = max(0.80, float(gamma_max))
        g_hi_eg = max(0.80, float(endgame_gamma_max)) if endgame_gamma_max is not None else g_hi_default
        for pb in range(num_buckets):
            g_hi = g_hi_eg if pb <= 1 else g_hi_default
            n_grid = max(9, int(round((g_hi - 0.75) / 0.025)) + 1)
            best_g = 1.0
            best_sc = _compute_val_sel(cur_vt, cur_vp1)[0]
            for g in np.linspace(0.75, g_hi, n_grid):
                c_vt = cur_vt.copy()
                c_vt[va_t9["pb"] == pb] = np.clip(raw_vt[va_t9["pb"] == pb] * g, -80.0, 80.0)
                c_vp1 = cur_vp1.copy()
                c_vp1[va_p1["pb"] == pb] = np.clip(raw_vp1[va_p1["pb"] == pb] * g, -80.0, 80.0)
                sc_g = _compute_val_sel(c_vt, c_vp1)[0]
                if sc_g > best_sc + 1e-4:
                    best_sc = sc_g
                    best_g = float(g)
            gammas[pb] = round(best_g, 3)
            cur_vt[va_t9["pb"] == pb] = np.clip(raw_vt[va_t9["pb"] == pb] * best_g, -80.0, 80.0)
            cur_vp1[va_p1["pb"] == pb] = np.clip(raw_vp1[va_p1["pb"] == pb] * best_g, -80.0, 80.0)
        sc_f, m40, m100, mp1 = _compute_val_sel(cur_vt, cur_vp1)
        return sc_f, gammas, m40, m100, mp1

    ws_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
    ws_sel_raw, ws_m40_raw, ws_m100_raw, ws_mp1_raw = _compute_val_sel(ws_vt, ws_vp1)
    ws_sel, ws_gammas, ws_m40, ws_m100, ws_mp1 = _eval_calibrated(ws_vt, ws_vp1)
    print(
        f"[NNUE-v10-v3] Ep 00 (现役 v8_mb 原始) | V9-Val@0.40: {ws_m40_raw['search_mae_base']:.2f}->{ws_m40_raw['search_mae_nnue']:.2f} "
        f"| @1.00: {ws_m100_raw['search_mae_nnue']:.2f} | p1_val AUC={ws_mp1_raw['decisive_auc_nnue']:.4f} | sel_raw={ws_sel_raw:+.3f}",
        flush=True,
    )
    print(
        f"[NNUE-v10-v3] Ep 00 (现役 v8_mb 校准) | V9-Val@0.40: {ws_m40['search_mae_nnue']:.2f} "
        f"| @1.00: {ws_m100['search_mae_nnue']:.2f} | sel_cal={ws_sel:+.3f} g={ws_gammas}",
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
        is_warmup = ep <= warmup_epochs
        old_w1_scale = 0.06 if is_warmup else float(old_w1_joint_scale)
        new_w1_scale = 1.35 if is_warmup else 1.00
        old_w2_scale = 0.20 if is_warmup else float(old_w2_joint_scale)
        new_w2_scale = 1.35 if is_warmup else 1.00
        w1_g_mult = old_w1_scale * (1.0 - w1_is_new) + new_w1_scale * w1_is_new
        b1_g_mult = old_w1_scale * (1.0 - b1_is_new) + new_w1_scale * b1_is_new
        w2_g_mult = old_w2_scale * (1.0 - w2_is_new) + new_w2_scale * w2_is_new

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
            tot_100 = exp_b + qd_b * delta
            tot_040 = exp_b + 0.40 * qd_b * delta

            hb_b = xu_aug[:, 1616:1625].argmax(dim=-1)
            pb_b = torch.clamp((hb_b + 1) >> 1, 0, num_buckets - 1)
            s_cal_b = pb_scales_t[pb_b]
            u_100 = torch.tanh(tot_100 / s_cal_b)
            u_040 = torch.tanh(tot_040 / s_cal_b)

            wdl_loss = 0.65 * F.mse_loss(u_100, tu_b) + 0.35 * F.mse_loss(u_040, tu_b)
            if hs_b.any():
                s_100 = F.smooth_l1_loss(tot_100[hs_b], ts_b[hs_b], beta=14.0) / 20.0
                s_040 = F.smooth_l1_loss(tot_040[hs_b], ts_b[hs_b], beta=14.0) / 20.0
                s_loss = 0.72 * s_100 + 0.28 * s_040
            else:
                s_loss = wdl_loss.new_tensor(0.0)

            reg_loss = (delta / 35.0).pow(2).mean() * float(delta_reg)
            if model.w2_delta is not None and model.w_out_delta is not None:
                reg_loss = reg_loss + (
                    model.w2_delta.pow(2).mean() * 0.015
                    + (model.w_out_delta / 20.0).pow(2).mean() * 0.015
                )
            if float(ws_anchor_reg) > 0.0:
                anc_l = (
                    (model.w1[:NNUE_INPUT_DIM, :NNUE_H1] - ws_w1_old).pow(2).mean() * 8.0
                    + ((model.w2 - ws_w2_old) * (1.0 - w2_is_new)).pow(2).mean() * 2.0
                )
                if ws_w2_delta_old is not None and model.w2_delta is not None:
                    anc_l = anc_l + ((model.w2_delta - ws_w2_delta_old) * (1.0 - w2_is_new).unsqueeze(0)).pow(2).mean() * 2.0
                if ws_w_out_delta_old is not None and model.w_out_delta is not None:
                    anc_l = anc_l + ((model.w_out_delta[0:2] - ws_w_out_delta_old[0:2]) / 20.0).pow(2).mean() * 1.5
                reg_loss = reg_loss + float(ws_anchor_reg) * anc_l
            loss = 2.25 * s_loss + 1.80 * wdl_loss + reg_loss

            opt.zero_grad()
            loss.backward()
            # 差异化梯度掩码：暖身期保护 v8 主干，让新增 80 维特征与 64 个 L1 神经元优先起飞
            if model.w1.grad is not None:
                model.w1.grad.mul_(w1_g_mult)
            if model.b1.grad is not None:
                model.b1.grad.mul_(b1_g_mult)
            if model.w2.grad is not None:
                model.w2.grad.mul_(w2_g_mult)
            if model.w2_delta is not None and model.w2_delta.grad is not None:
                model.w2_delta.grad.mul_(w2_g_mult.unsqueeze(0) * bucket_g_scale)
            if model.w_out_delta is not None and model.w_out_delta.grad is not None:
                model.w_out_delta.grad.mul_(bucket_g_scale.squeeze(-1))

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema_sd[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)

            ep_loss += float(loss.item())
            steps += 1

        sched.step()
        d_vt = _predict_deltas(va_t9["xu"], va_t9["xt"])
        d_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
        sel, ep_gammas, m40, m100, mp1 = _eval_calibrated(d_vt, d_vp1)
        row = {
            "epoch": ep,
            "phase": "warmup" if is_warmup else "joint",
            "loss": round(ep_loss / max(1, steps), 5),
            "teacher_v9_val_040": m40,
            "teacher_v9_val_100": m100,
            "p1_val_100": mp1,
            "pb_gammas": ep_gammas,
            "sel_score": round(sel, 3),
        }
        history.append(row)
        print(
            f"[NNUE-v10-v3] Ep {ep:02d}/{epochs} ({row['phase']:6s}) | loss={row['loss']:.5f} | "
            f"V9-Val@0.40: {m40['search_mae_base']:.2f}->{m40['search_mae_nnue']:.2f} "
            f"| @1.00: {m100['search_mae_nnue']:.2f} (Corr {m100['search_corr_base']:.4f}->{m100['search_corr_nnue']:.4f}) | "
            f"p1_val AUC: {mp1['decisive_auc_base']:.4f}->{mp1['decisive_auc_nnue']:.4f} | sel_cal={sel:+.3f} g={ep_gammas}",
            flush=True,
        )
        if sel > best_metric:
            best_metric = sel
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_ep = ep
            best_gammas = ep_gammas

    # 对比验证集最佳单轮 vs EMA 平滑快照
    model.load_state_dict(ema_sd)
    ema_vt = _predict_deltas(va_t9["xu"], va_t9["xt"])
    ema_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
    ema_sel, ema_gammas, _, _, _ = _eval_calibrated(ema_vt, ema_vp1)
    selected_tag = f"ep_{best_ep}"
    pb_gammas = best_gammas
    if ema_sel > best_metric:
        print(f"[NNUE-v10-v3] EMA 胜出 ({ema_sel:+.3f} > {best_metric:+.3f})，采用 EMA 导出。", flush=True)
        best_metric = ema_sel
        selected_tag = f"ema_ep_{epochs}"
        pb_gammas = ema_gammas
    else:
        model.load_state_dict(best_sd)
        print(f"[NNUE-v10-v3] 采用 Ep={best_ep} (sel_cal={best_metric:+.3f} >= EMA {ema_sel:+.3f})。", flush=True)

    # 统计新增 80 维特征与 64 个 L1 神经元激活权重范数（诊断确认有效激活）
    with torch.no_grad():
        new_feat_l2 = float(model.w1[NNUE_INPUT_DIM:, :].norm().item())
        new_neur_w2_l2 = float((model.w2[:, NNUE_H1:NNUE_H1_V3].norm() + model.w2[:, NNUE_H1_V3 + NNUE_H1 :].norm()).item())
        print(
            f"[NNUE-v10-v3] 新增容量激活诊断: ||w1[1648:]||_F={new_feat_l2:.3f} | ||w2_new_cols||_F={new_neur_w2_l2:.3f}",
            flush=True,
        )

    if model.num_buckets > 1 and model.w_out_delta is not None:
        with torch.no_grad():
            wo_eff = model.w_out.unsqueeze(0) + model.w_out_delta
            g_t = torch.tensor(pb_gammas, dtype=wo_eff.dtype, device=wo_eff.device).unsqueeze(-1)
            wo_cal = wo_eff * g_t
            wo_mean = wo_cal.mean(dim=0)
            model.w_out.copy_(wo_mean)
            model.w_out_delta.copy_(wo_cal - wo_mean.unsqueeze(0))
        print(f"[NNUE-v10-v3] 应用验证集五分桶读出幅度校准: pb_gammas = {pb_gammas}", flush=True)

    q_nnue = model.export_quantized()
    q_nnue.save(out_path)
    load_global_nnue_dual(out_path)

    with open(out_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    # ---------------- 5. 真实 INT16 导出模型在零漂移 val 与冻结 p1_v7_74ch/test 上同口径横评 ----------------
    q_d_vt = q_nnue.eval_dense_batch(va_t9["xu"], va_t9["xt"])
    q_d_te = q_nnue.eval_dense_batch(te_p1["xu"], te_p1["xt"])

    blend_sweep: Dict[str, Any] = {}
    for bw in (0.25, 0.35, 0.40, 0.50, 1.00):
        blend_sweep[f"{bw:.2f}"] = {
            "teacher_v9_val": _eval_split_metrics(
                va_t9["exp"], q_d_vt, va_t9["qd"],
                has_val=va_t9["hv"], val_z=va_t9["vz"], has_search=va_t9["hs"], search_sc=va_t9["tb"],
                scale=val_scale, blend=bw,
            ),
            "p1_test": _eval_split_metrics(
                te_p1["exp"], q_d_te, te_p1["qd"],
                has_val=te_p1["hv"], val_z=te_p1["vz"], has_search=te_p1["hs"], search_sc=te_p1["tb"],
                scale=val_scale, blend=bw,
            ),
        }

    bucket_breakdown: Dict[str, Any] = {}
    for pb in range(num_buckets):
        m_pb = (va_t9["pb"] == pb) & va_t9["hs"]
        if m_pb.any():
            b_base = float(np.abs(va_t9["exp"][m_pb] - va_t9["tb"][m_pb]).mean())
            b_040 = float(np.abs((va_t9["exp"][m_pb] + 0.40 * va_t9["qd"][m_pb] * q_d_vt[m_pb]) - va_t9["tb"][m_pb]).mean())
            b_100 = float(np.abs((va_t9["exp"][m_pb] + va_t9["qd"][m_pb] * q_d_vt[m_pb]) - va_t9["tb"][m_pb]).mean())
            bucket_breakdown[f"pb_{pb}"] = {
                "count": int(m_pb.sum()),
                "mae_base": round(b_base, 3),
                "mae_040": round(b_040, 3),
                "gain_040": round(b_base - b_040, 3),
                "mae_100": round(b_100, 3),
                "gain_100": round(b_base - b_100, 3),
            }

    baseline_cmp: Dict[str, Any] = {}
    for tag, ref_p in (("v8_mb", "models/nnue_v8_mb.jnnue"), ("v9_mb", "models/nnue_v9_mb.jnnue")):
        if os.path.isfile(ref_p):
            q_ref = QuantizedNNUE.load(ref_p)
            r_vt = q_ref.eval_dense_batch(va_t9["xu"][:, : q_ref.input_dim], va_t9["xt"][:, : q_ref.input_dim])
            r_te = q_ref.eval_dense_batch(te_p1["xu"][:, : q_ref.input_dim], te_p1["xt"][:, : q_ref.input_dim])
            baseline_cmp[tag] = {}
            for bw in (0.40, 1.00):
                baseline_cmp[tag][f"{bw:.2f}"] = {
                    "teacher_v9_val": _eval_split_metrics(
                        va_t9["exp"], r_vt, va_t9["qd"],
                        has_val=va_t9["hv"], val_z=va_t9["vz"], has_search=va_t9["hs"], search_sc=va_t9["tb"],
                        scale=val_scale, blend=bw,
                    ),
                    "p1_test": _eval_split_metrics(
                        te_p1["exp"], r_te, te_p1["qd"],
                        has_val=te_p1["hv"], val_z=te_p1["vz"], has_search=te_p1["hs"], search_sc=te_p1["tb"],
                        scale=val_scale, blend=bw,
                    ),
                }

    # C++ Finny 增量延迟实测（v8_mb vs v10_v3_mb）
    finny_bench: Dict[str, Any] = {}
    try:
        import random as _rnd
        from junqi.config import RuleConfig as _RC
        from junqi.core_bridge import encode_state_blob as _enc_blob, junqi_core
        from junqi.state import deal as _deal
        _st_b = _deal(_rnd.Random(20261205), _RC())
        for _ in range(30):
            if _st_b.is_terminal():
                break
            _st_b = _st_b.apply(_st_b.legal_actions()[0])
        _blob_b = _enc_blob(_st_b)
        for tag, path_b in (("v8_mb", warmstart_nnue_path), ("v10_v3_mb", out_path)):
            if os.path.isfile(path_b) and load_global_nnue_dual(path_b):
                finny_bench[tag] = round(float(junqi_core.bench_nnue_incremental_ns(_blob_b, 20000)), 2)
        load_global_nnue_dual(warmstart_nnue_path)
    except Exception as exc:
        finny_bench["error"] = str(exc)

    summary = {
        "stage": "Batch 77 — P1/P2/P4 Zero-Drift NNUE v10 (v3 1728x192 5-Bucket)",
        "format_version": 3,
        "input_dim": NNUE_INPUT_DIM_V3,
        "h1": NNUE_H1_V3,
        "num_buckets": int(num_buckets),
        "out_path": out_path,
        "sha256": sha256,
        "file_bytes": os.path.getsize(out_path),
        "warmstart_nnue": warmstart_nnue_path,
        "wdl_teacher_used": wdl_teacher_path,
        "source_counts": src_counts,
        "train_samples": int(n_tr),
        "selected_epoch": best_ep,
        "selected_checkpoint": selected_tag,
        "step0_max_diff": round(step0_max_diff, 6),
        "new_feat_w1_norm": round(new_feat_l2, 4),
        "new_neur_w2_norm": round(new_neur_w2_l2, 4),
        "pb_tempo_offsets": [round(float(x), 3) for x in pb_tempo_offsets],
        "pb_wdl_offsets": [round(float(x), 4) for x in pb_wdl_offsets],
        "pb_val_gammas": pb_gammas,
        "finny_incremental_bench": finny_bench,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "blend_sweep": blend_sweep,
        "bucket_val_breakdown": bucket_breakdown,
        "baseline_comparison": baseline_cmp,
        "history": history,
    }
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    m40_f = blend_sweep["0.40"]["teacher_v9_val"]
    m100_f = blend_sweep["1.00"]["teacher_v9_val"]
    t40_f = blend_sweep["0.40"]["p1_test"]
    t100_f = blend_sweep["1.00"]["p1_test"]
    v8_m40 = baseline_cmp.get("v8_mb", {}).get("0.40", {}).get("teacher_v9_val", {})
    v8_t100 = baseline_cmp.get("v8_mb", {}).get("1.00", {}).get("p1_test", {})
    print(
        f"\n[NNUE-v10-v3] 完成 (耗时 {summary['elapsed_sec']:.1f}s, 选型={selected_tag}, 体积={summary['file_bytes']/1024:.1f} KB) -> {out_path}\n"
        f"  零漂移 V9-Val @0.40 : SearchMAE {m40_f['search_mae_base']:.2f} -> v10={m40_f['search_mae_nnue']:.3f} "
        f"(vs v8_mb={v8_m40.get('search_mae_nnue', 0):.3f}) | @1.00: v10={m100_f['search_mae_nnue']:.3f}\n"
        f"  冻结 p1_test  @0.40 : AUC {t40_f['decisive_auc_base']:.4f} -> v10={t40_f['decisive_auc_nnue']:.4f} "
        f"| @1.00: v10={t100_f['decisive_auc_nnue']:.4f} (vs v8_mb={v8_t100.get('decisive_auc_nnue', 0):.4f})\n"
        f"  C++ Finny 延迟: {finny_bench}\n"
        f"  五分桶明细: {bucket_breakdown}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Batch 77 zero-drift NNUE v10 (v3 1728x192)")
    ap.add_argument("--out-path", default="models/nnue_v10_v3_mb.jnnue")
    ap.add_argument("--teacher-primary", default="datasets/p2_teacher_v9_nnue_62ch")
    ap.add_argument("--teacher-secondary", default="datasets/p2_teacher_v8_nnue_62ch")
    ap.add_argument("--p1-dir", default="datasets/p1_v7_74ch")
    ap.add_argument("--wdl-teacher", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--warmstart", default="models/nnue_v8_mb.jnnue")
    ap.add_argument("--report-path", default="reports/nnue_v10_v3_mb_train.json")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--warmup-epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--dropout", type=float, default=0.14)
    ap.add_argument("--p1-limit", type=int, default=44000)
    ap.add_argument("--gamma-max", type=float, default=1.15)
    ap.add_argument("--endgame-gamma-max", type=float, default=None)
    ap.add_argument("--old-w1-scale", type=float, default=0.30)
    ap.add_argument("--old-w2-scale", type=float, default=0.70)
    ap.add_argument("--endgame-delta-grad-scale", type=float, default=1.0)
    ap.add_argument("--ws-anchor-reg", type=float, default=0.0)
    ap.add_argument("--delta-reg", type=float, default=0.028)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    train_nnue_v10_v3_pipeline(
        out_path=args.out_path,
        teacher_primary_dir=args.teacher_primary,
        teacher_secondary_dir=args.teacher_secondary,
        p1_dir=args.p1_dir,
        wdl_teacher_path=args.wdl_teacher,
        warmstart_nnue_path=args.warmstart,
        report_path=args.report_path,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout_p=args.dropout,
        p1_sample_limit=args.p1_limit,
        gamma_max=args.gamma_max,
        endgame_gamma_max=args.endgame_gamma_max,
        old_w1_joint_scale=args.old_w1_scale,
        old_w2_joint_scale=args.old_w2_scale,
        endgame_delta_grad_scale=args.endgame_delta_grad_scale,
        ws_anchor_reg=args.ws_anchor_reg,
        delta_reg=args.delta_reg,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
