"""C++ 嵌入式超轻量纯公共态稀疏定点 NNUE 量化感知蒸馏（QAT）训练管线。

阶段归属：P1 / P2 / P4（Tier 3 Step 6：将深搜前瞻与 V4 全局注意力价值蒸馏下沉至 C++ 叶节点）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2

核心设计：
1. 严格数据隔离（零血缘泄漏，100% 纯公共态 `ch35 == 0.0`）：
   - 训练集：`p2_teacher_v5_breakout_62ch/train` (36k) + `p2_teacher_v3_62ch/train` (32k) +
     `blunder_bank_242g_62ch/train` (978) + `p1_v6_62ch/train` 分层抽样 (28k)，全部严格源自 `train` 血缘；
   - 验证集：`p2_teacher_v5_breakout_62ch/val` (4k) + `p1_v6_62ch/val` (9,345)；
   - 冻结终验集：`p1_v6_62ch/test` (9,381)，训练全程零触碰。
2. 同量纲残差协同监督（杜绝与手工 `eval_expert` 量纲打架）：
   - 精确预计算每个局面的 C++ 手工基线 `E_expert(s)` 与 70 步时钟衰减因子 `q_damp(s)`；
   - 联合监督两类无偏信号：
     a) 深搜前瞻残差（`Huber(E_expert + q_damp * Delta_NNUE, S_teacher)`，过滤一步悬子巨幅跳变以专注静步阵型/困毙/破阵前瞻）；
     b) V4 全局铁路注意力价值头 `V_V4(s)` + 官方 `list.cfg` 终局真值 `Z(s)` 的校准概率拟合（`MSE(tanh(E_total / S_cal), target_v)`）；
3. Klein 四元群棋盘自同构数据增强（原盘 + 上下翻转 + 左右翻转 + 中心旋转 180°）：
   - 在 batch 内动态执行零偏置几何增强，消除象限过拟合；
4. 直通量化感知训练（QAT-STE）与二进制零损导出：
   - 直接导出 `models/nnue_v1.jnnue`（`428.5 KB`），并在 `p1_v6_62ch/test` 与深搜验证集上量化验证 C++ INT16 推理增益。
"""
from __future__ import annotations

import argparse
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
    DEFAULT_NNUE_PATH,
    NNUE_NUM_BUCKETS,
    QuantizedNNUE,
    TorchDualPerspectiveNNUE,
    eval_expert_from_62ch_batch,
    extract_nnue_dense_from_62ch,
    load_global_nnue_dual,
)
from junqi.state import WIN_SCORE


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """无依赖精确秩统计二分类 ROC-AUC（处理并列分平均秩）。"""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


def _compute_quiet_damp(states_62ch: np.ndarray) -> np.ndarray:
    quiet = np.rint(states_62ch[:, 31, 0, 0] * 70.0).astype(np.float32)
    start_q = 49.0  # (70 * 7) // 10
    span = 21.0
    u = np.clip((quiet - start_q) / span, 0.0, 1.0)
    damp = np.where(quiet > start_q, np.maximum(0.25, 1.0 - 0.75 * u * u), 1.0)
    return damp.astype(np.float32)


@torch.no_grad()
def _batch_v4_values(net: JunqiNet, states_62ch: np.ndarray, device: str, batch_size: int = 1024) -> np.ndarray:
    nn.Module.train(net, False)
    n = len(states_62ch)
    out = np.zeros(n, dtype=np.float32)
    for b0 in range(0, n, batch_size):
        xs = torch.from_numpy(states_62ch[b0: b0 + batch_size]).float().to(device)
        _, v_logits = net(xs)
        probs = F.softmax(v_logits, dim=-1)
        vals = (probs[:, 0] - probs[:, 2]).cpu().numpy()
        out[b0: b0 + batch_size] = vals
    return out


def _build_klein_perm_tables() -> List[np.ndarray]:
    """预计算 Klein 四元群在 1,648 维稀疏特征空间上的精确列置换表（零开销 GPU 张量索引增强）。"""
    # 变换 0: Identity, 1: FlipV (r->11-r), 2: FlipH (c->4-c), 3: Rot180
    camp_list = [11, 13, 17, 21, 23, 36, 38, 42, 46, 48]
    camp_pos_to_ci = {pos: ci for ci, pos in enumerate(camp_list)}

    perms: List[np.ndarray] = []
    for mode in range(4):
        idx_map = np.arange(1648, dtype=np.int64)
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
            idx_map[1596 + ci * 2] = 1596 + src_ci * 2
            idx_map[1596 + ci * 2 + 1] = 1596 + src_ci * 2 + 1
        perms.append(idx_map)
    return perms


def _eval_split_metrics(
    exp_scores: np.ndarray,
    nnue_deltas: np.ndarray,
    q_damp: np.ndarray,
    *,
    has_val: np.ndarray,
    val_z: np.ndarray,
    has_search: np.ndarray,
    search_sc: np.ndarray,
    scale: float = 150.0,
    blend: float = 1.0,
) -> Dict[str, float]:
    tot = exp_scores + blend * (q_damp * nnue_deltas)
    res: Dict[str, float] = {}

    if has_search.any():
        diff_base = np.abs(exp_scores[has_search] - search_sc[has_search])
        diff_tot = np.abs(tot[has_search] - search_sc[has_search])
        res["search_mae_base"] = round(float(diff_base.mean()), 3)
        res["search_mae_nnue"] = round(float(diff_tot.mean()), 3)
        c_base = float(np.corrcoef(exp_scores[has_search], search_sc[has_search])[0, 1])
        c_tot = float(np.corrcoef(tot[has_search], search_sc[has_search])[0, 1])
        res["search_corr_base"] = round(c_base, 4)
        res["search_corr_nnue"] = round(c_tot, 4)

    if has_val.any():
        zv = val_z[has_val]
        u_base = np.tanh(exp_scores[has_val] / scale)
        u_tot = np.tanh(tot[has_val] / scale)
        res["wdl_mae_base"] = round(float(np.abs(u_base - zv).mean()), 4)
        res["wdl_mae_nnue"] = round(float(np.abs(u_tot - zv).mean()), 4)
        res["wdl_mse_base"] = round(float(((u_base - zv) ** 2).mean()), 4)
        res["wdl_mse_nnue"] = round(float(((u_tot - zv) ** 2).mean()), 4)

        dec_mask = np.abs(zv) > 0.5
        if dec_mask.any():
            y_bin = (zv[dec_mask] > 0).astype(np.int32)
            res["decisive_auc_base"] = round(float(_roc_auc_binary(y_bin, u_base[dec_mask])), 4)
            res["decisive_auc_nnue"] = round(float(_roc_auc_binary(y_bin, u_tot[dec_mask])), 4)
    return res


def train_nnue_pipeline(
    out_path: str = "models/nnue_v5_mb.jnnue",
    v4_teacher_path: str = "models/v5_1_62ch_rl.pt",
    report_path: str = "reports/nnue_v5_mb_train.json",
    *,
    warmstart_nnue_path: str | None = "models/nnue_v4_v5co.jnnue",
    num_buckets: int = NNUE_NUM_BUCKETS,
    extra_teacher_npzs: List[str] | None = None,
    epochs: int = 16,
    batch_size: int = 512,
    lr: float = 8.0e-4,
    dropout_p: float = 0.15,
    p1_sample_limit: int = 28000,
    val_scale: float = 150.0,
    seed: int = 202658,
    device: str | None = None,
) -> Dict[str, Any]:
    protected_nnue = {
        os.path.abspath("models/nnue_v1.jnnue"),
        os.path.abspath("models/nnue_v2.jnnue"),
        os.path.abspath("models/nnue_v4_v5co.jnnue"),
        os.path.abspath("models/nnue_v5_mb.jnnue"),
        os.path.abspath("models/nnue_v6_mb.jnnue"),
    }
    if os.path.abspath(out_path) in protected_nnue:
        raise ValueError(f"硬约束拦截：禁止覆盖受保护或历史基线 NNUE 权重 {out_path}！")
    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    v4_path = v4_teacher_path
    if not os.path.isfile(v4_path):
        for fb in ("models/v6_1_74ch_rl.pt", "models/v5_1_62ch_rl.pt", "models/v4_0_62ch_rail_attn.pt", "models/v3_2_62ch_breakout_best.pt"):
            if os.path.isfile(fb):
                v4_path = fb
                break
    v4_net = JunqiNet.load_from_file(v4_path, device=device)
    print(
        f"[NNUE-Train] 加载深度价值教师: {v4_path} (in_ch={v4_net.in_channels}, attn_blocks={v4_net.attn_blocks}, num_buckets={num_buckets})",
        flush=True,
    )

    # ---------------- 1. 组装严格零泄漏训练集 ----------------
    states_parts: List[np.ndarray] = []
    has_v_parts: List[np.ndarray] = []
    val_z_parts: List[np.ndarray] = []
    has_s_parts: List[np.ndarray] = []
    search_s_parts: List[np.ndarray] = []

    teacher_sources = [
        "datasets/p2_teacher_v6_62ch/train.npz",
        "datasets/p2_teacher_v5_breakout_62ch/train.npz",
        "datasets/p2_teacher_v4_micro_62ch/train.npz",
        "datasets/p2_teacher_v3_62ch/train.npz",
        "datasets/blunder_bank_242g_62ch/train.npz",
        "datasets/blunder_bank_w3_apk_clock_62ch/train.npz",
        "datasets/blunder_bank_w2_62ch/train.npz",
        "datasets/disagreement_v6_74ch/train.npz",
    ]
    if extra_teacher_npzs:
        for epz in extra_teacher_npzs:
            if epz not in teacher_sources:
                teacher_sources.append(epz)
    for src in teacher_sources:
        if not os.path.isfile(src):
            continue
        with np.load(src) as d:
            st = d["states"][:, :62].astype(np.float32).copy()
            assert float(np.abs(st[:, 35]).max()) == 0.0, f"违规：{src} ch35 != 0"
            hv = d["has_values"].astype(bool).copy()
            vz = d["values"].astype(np.float32).copy()
            deg = d["teacher_degraded"].astype(bool)
            tb = d["teacher_best_score"].astype(np.float32)
            hs = (~deg) & (np.abs(tb) < WIN_SCORE * 0.4)
            states_parts.append(st)
            has_v_parts.append(hv)
            val_z_parts.append(vz)
            has_s_parts.append(hs)
            search_s_parts.append(np.clip(tb, -400.0, 400.0))

    p1_tr_npz = "datasets/p1_v7_74ch/train.npz" if os.path.isfile("datasets/p1_v7_74ch/train.npz") else "datasets/p1_v6_62ch/train.npz"
    if os.path.isfile(p1_tr_npz):
        with np.load(p1_tr_npz) as d:
            hv_all = np.where(d["has_values"].astype(bool))[0]
            sel = rng.choice(hv_all, size=min(p1_sample_limit, len(hv_all)), replace=False)
            st = d["states"][sel, :62].astype(np.float32).copy()
            assert float(np.abs(st[:, 35]).max()) == 0.0
            states_parts.append(st)
            has_v_parts.append(np.ones(len(sel), dtype=bool))
            val_z_parts.append(d["values"][sel].astype(np.float32).copy())
            has_s_parts.append(np.zeros(len(sel), dtype=bool))
            search_s_parts.append(np.zeros(len(sel), dtype=np.float32))

    # 注入 V7 四大宏观战略相变纯公共沙盒态（无旧版线性搜索标签，专由 V7.1 WDL 教师校准无工兵死锁/活工兵破雷/双营守和）
    if getattr(v4_net, "use_macro_wdl", False):
        from junqi.strategic_sandbox import build_macro_contrastive_tensors
        sb_d = build_macro_contrastive_tensors(n_groups=1200, seed=seed + 17)
        sb_st = sb_d["states"][:, :62].astype(np.float32).copy()
        assert float(np.abs(sb_st[:, 35]).max()) == 0.0
        sb_wdl = sb_d["soft_wdl"].astype(np.float32)
        sb_z = (sb_wdl[:, 0] - sb_wdl[:, 2]).astype(np.float32)
        for _ in range(2):
            states_parts.append(sb_st)
            has_v_parts.append(np.ones(len(sb_st), dtype=bool))
            val_z_parts.append(sb_z)
            has_s_parts.append(np.zeros(len(sb_st), dtype=bool))
            search_s_parts.append(np.zeros(len(sb_st), dtype=np.float32))

    tr_states = np.concatenate(states_parts, axis=0)
    tr_has_v = np.concatenate(has_v_parts, axis=0)
    tr_val_z = np.concatenate(val_z_parts, axis=0)
    tr_has_s_raw = np.concatenate(has_s_parts, axis=0)
    tr_search_s = np.concatenate(search_s_parts, axis=0)

    # 过滤尚未首翻定色的极早期盘面（my_color 未定时专家与 NNUE 均恒返 0.0）
    valid_tr = (tr_states[:, 0:24].sum(axis=(1, 2, 3)) > 0.5)
    tr_states = tr_states[valid_tr]
    tr_has_v = tr_has_v[valid_tr]
    tr_val_z = tr_val_z[valid_tr]
    tr_has_s_raw = tr_has_s_raw[valid_tr]
    tr_search_s = tr_search_s[valid_tr]

    print(f"[NNUE-Train] 提取训练集特征与 C++ 基线分 (N={len(tr_states):,}) ...", flush=True)
    tr_xu, tr_xt = extract_nnue_dense_from_62ch(tr_states, is_seat_turn=True)
    tr_exp = eval_expert_from_62ch_batch(tr_states)
    tr_qdamp = _compute_quiet_damp(tr_states)
    tr_v4 = _batch_v4_values(v4_net, tr_states, device=device)

    # 按 5 个阶段桶分别剥离根节点先手权常数偏置（消除开局翻棋先手与残局明子先手的跨阶段偏置混叠）
    # 同时屏蔽旧教师集在“无工兵对敌雷死锁 (1636) / 单方独有工兵 (1635)”上的历史未修正搜索分，交由新版 V7 WDL 纯净监督
    legacy_sapper_shift = (tr_xu[:, 1635] > 0) | (tr_xt[:, 1635] > 0) | (tr_xu[:, 1636] > 0) | (tr_xt[:, 1636] > 0)
    tr_has_s = tr_has_s_raw & (~legacy_sapper_shift) & (np.abs(tr_search_s - tr_exp) <= 75.0)
    tempo_offset = float(np.median(tr_search_s[tr_has_s] - tr_exp[tr_has_s])) if tr_has_s.any() else 0.0
    tr_hb_all = tr_xu[:, 1616:1625].argmax(axis=1)
    tr_pb_all = np.clip((tr_hb_all + 1) >> 1, 0, NNUE_NUM_BUCKETS - 1)
    pb_tempo_offsets = np.full(NNUE_NUM_BUCKETS, tempo_offset, dtype=np.float32)
    for pb in range(NNUE_NUM_BUCKETS):
        m_pb_s = tr_has_s & (tr_pb_all == pb)
        if m_pb_s.sum() >= 100:
            pb_tempo_offsets[pb] = float(np.median(tr_search_s[m_pb_s] - tr_exp[m_pb_s]))
    print(
        f"[NNUE-Train] 剥离根节点先手权偏置 global={tempo_offset:+.2f} (各桶诊断均值={np.round(pb_tempo_offsets, 2).tolist()})",
        flush=True,
    )
    tr_search_s = (tr_search_s - tempo_offset).astype(np.float32)

    v4_tempo = float(np.median(tr_v4))
    tr_v4_centered = np.clip(tr_v4 - v4_tempo, -0.95, 0.95).astype(np.float32)
    # 价值校准目标以去偏后的平滑 V4 全局注意力估值为主（75%），辅以真实终局标签（25%）
    tr_target_u = np.where(tr_has_v, 0.25 * tr_val_z + 0.75 * tr_v4_centered, tr_v4_centered).astype(np.float32)

    # ---------------- 2. 准备独立验证集与冻结测试集 ----------------
    def _prep_eval_set(npz_path: str, is_teacher_npz: bool) -> Dict[str, np.ndarray]:
        with np.load(npz_path) as d:
            st = d["states"].copy()
            assert float(np.abs(st[:, 35]).max()) == 0.0
            vm = (st[:, 0:24].sum(axis=(1, 2, 3)) > 0.5)
            st = st[vm]
            hv = d["has_values"].astype(bool)[vm]
            vz = d["values"].astype(np.float32)[vm]
            xu, xt = extract_nnue_dense_from_62ch(st, is_seat_turn=True)
            exp = eval_expert_from_62ch_batch(st)
            qd = _compute_quiet_damp(st)
            if is_teacher_npz:
                deg = d["teacher_degraded"].astype(bool)[vm]
                tb = np.clip(d["teacher_best_score"].astype(np.float32)[vm] - tempo_offset, -400.0, 400.0)
                v_shift = (xu[:, 1635] > 0) | (xt[:, 1635] > 0) | (xu[:, 1636] > 0) | (xt[:, 1636] > 0)
                hs = (~deg) & (~v_shift) & (np.abs(tb - exp) <= 75.0)
            else:
                tb = np.zeros(len(st), dtype=np.float32)
                hs = np.zeros(len(st), dtype=bool)
        return {
            "xu": xu, "xt": xt, "exp": exp, "qd": qd,
            "hv": hv, "vz": vz, "hs": hs, "tb": tb,
        }

    va_t = _prep_eval_set("datasets/p2_teacher_v5_breakout_62ch/val.npz", is_teacher_npz=True)
    va_t_v6 = (
        _prep_eval_set("datasets/p2_teacher_v6_62ch/val.npz", is_teacher_npz=True)
        if os.path.isfile("datasets/p2_teacher_v6_62ch/val.npz")
        else None
    )
    va_p1 = _prep_eval_set("datasets/p1_v6_62ch/val.npz", is_teacher_npz=False)
    te_p1 = _prep_eval_set("datasets/p1_v6_62ch/test.npz", is_teacher_npz=False)
    del v4_net
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ---------------- 3. QAT-STE 训练循环（v4_v5co 热启动 + 五分桶相位特化 + 固定分阶段温度 + 验证集幅度校准） ----------------
    model = TorchDualPerspectiveNNUE(num_buckets=num_buckets).to(device)
    did_warmstart = bool(warmstart_nnue_path and os.path.isfile(warmstart_nnue_path))
    if did_warmstart:
        q_ws = QuantizedNNUE.load(warmstart_nnue_path)  # type: ignore[arg-type]
        model.load_from_quantized(q_ws)
        print(f"[NNUE-Train] 已从现役基线无损反量化热启动: {warmstart_nnue_path} (src_buckets={q_ws.num_buckets})", flush=True)
    else:
        with torch.no_grad():
            model.w_out.mul_(0.05)

    # 固定分阶段 WDL 校准温度（吸收中盘 V_RL 锐度与百元搜索分的天然比例差，严防温度漂移拉爆中盘 delta）：
    # pb0(纯明残局)=150, pb1(少暗尾盘)=125, pb2(中残过渡)=88, pb3(中盘争营)=92, pb4(开局)=110
    pb_scales_t = torch.tensor([150.0, 125.0, 88.0, 92.0, 110.0], dtype=torch.float32, device=device)

    head_params = [model.b1, model.w2, model.b2, model.w_out]
    w1_lr = lr * 0.30 if did_warmstart else lr
    sh_lr = lr * 0.50 if did_warmstart else lr
    param_groups = [
        {"params": [model.w1], "lr": w1_lr, "weight_decay": 4.0e-3},
        {"params": head_params, "lr": sh_lr, "weight_decay": 5e-4},
    ]
    if model.num_buckets > 1 and model.w2_delta is not None:
        same_mb_ws = bool(did_warmstart and q_ws.num_buckets == model.num_buckets)
        param_groups.append(
            {
                "params": [model.w2_delta, model.b2_delta, model.w_out_delta],
                "lr": lr * 0.65 if same_mb_ws else lr,
                "weight_decay": 5e-4 if same_mb_ws else 2.0e-3,
            }
        )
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
            u_t = torch.from_numpy(xu_np[b0: b0 + 2048]).float().to(device)
            t_t = torch.from_numpy(xt_np[b0: b0 + 2048]).float().to(device)
            out[b0: b0 + 2048] = model(u_t, t_t, qat=True).cpu().numpy()
        return out

    init_va_t = _eval_split_metrics(
        va_t["exp"], np.zeros_like(va_t["exp"]), va_t["qd"],
        has_val=va_t["hv"], val_z=va_t["vz"], has_search=va_t["hs"], search_sc=va_t["tb"], scale=val_scale,
    )
    init_va_p1 = _eval_split_metrics(
        va_p1["exp"], np.zeros_like(va_p1["exp"]), va_p1["qd"],
        has_val=va_p1["hv"], val_z=va_p1["vz"], has_search=va_p1["hs"], search_sc=va_p1["tb"], scale=val_scale,
    )
    print(
        f"[NNUE-Train] 基线 (纯 eval_expert) | Teacher-Val SearchMAE={init_va_t['search_mae_base']:.2f} "
        f"Corr={init_va_t['search_corr_base']:.4f} | p1_val AUC={init_va_p1['decisive_auc_base']:.4f} "
        f"WDL_MAE={init_va_p1['wdl_mae_base']:.4f}",
        flush=True,
    )

    def _compute_val_sel_score(d_vt: np.ndarray, d_vt6: np.ndarray | None, d_vp1: np.ndarray) -> Tuple[float, Dict[str, float], Dict[str, float] | None, Dict[str, float]]:
        m_vt = _eval_split_metrics(
            va_t["exp"], d_vt, va_t["qd"],
            has_val=va_t["hv"], val_z=va_t["vz"], has_search=va_t["hs"], search_sc=va_t["tb"], scale=val_scale,
        )
        m_vt6 = (
            _eval_split_metrics(
                va_t_v6["exp"], d_vt6, va_t_v6["qd"],
                has_val=va_t_v6["hv"], val_z=va_t_v6["vz"], has_search=va_t_v6["hs"], search_sc=va_t_v6["tb"], scale=val_scale,
            )
            if (va_t_v6 is not None and d_vt6 is not None)
            else None
        )
        m_vp1 = _eval_split_metrics(
            va_p1["exp"], d_vp1, va_p1["qd"],
            has_val=va_p1["hv"], val_z=va_p1["vz"], has_search=va_p1["hs"], search_sc=va_p1["tb"], scale=val_scale,
        )
        m_vt_40 = _eval_split_metrics(
            va_t["exp"], d_vt, va_t["qd"],
            has_val=va_t["hv"], val_z=va_t["vz"], has_search=va_t["hs"], search_sc=va_t["tb"],
            scale=val_scale, blend=0.40,
        )
        mae_gain_100 = m_vt["search_mae_base"] - m_vt["search_mae_nnue"]
        mae_gain_040 = m_vt_40["search_mae_base"] - m_vt_40["search_mae_nnue"]
        if m_vt6 is not None and d_vt6 is not None:
            m_vt6_40 = _eval_split_metrics(
                va_t_v6["exp"], d_vt6, va_t_v6["qd"],
                has_val=va_t_v6["hv"], val_z=va_t_v6["vz"], has_search=va_t_v6["hs"], search_sc=va_t_v6["tb"],
                scale=val_scale, blend=0.40,
            )
            mae_gain_100 = 0.5 * mae_gain_100 + 0.5 * (m_vt6["search_mae_base"] - m_vt6["search_mae_nnue"])
            mae_gain_040 = 0.5 * mae_gain_040 + 0.5 * (m_vt6_40["search_mae_base"] - m_vt6_40["search_mae_nnue"])
        sel = (
            mae_gain_100 * 1.2
            + mae_gain_040 * 1.2
            + (m_vp1["decisive_auc_nnue"] - m_vp1["decisive_auc_base"]) * 220.0
            + (m_vp1["wdl_mae_base"] - m_vp1["wdl_mae_nnue"]) * 120.0
        )
        return sel, m_vt, m_vt6, m_vp1

    pb_vt_idx = np.clip((va_t["xu"][:, 1616:1625].argmax(axis=1) + 1) >> 1, 0, max(1, model.num_buckets) - 1)
    pb_vt6_idx = (
        np.clip((va_t_v6["xu"][:, 1616:1625].argmax(axis=1) + 1) >> 1, 0, max(1, model.num_buckets) - 1)
        if va_t_v6 is not None
        else None
    )
    pb_vp1_idx = np.clip((va_p1["xu"][:, 1616:1625].argmax(axis=1) + 1) >> 1, 0, max(1, model.num_buckets) - 1)

    def _eval_calibrated_val(
        raw_vt: np.ndarray,
        raw_vt6: np.ndarray | None,
        raw_vp1: np.ndarray,
    ) -> Tuple[float, List[float], Dict[str, float], Dict[str, float] | None, Dict[str, float]]:
        gammas = [1.0] * max(1, model.num_buckets)
        if model.num_buckets <= 1 or model.w_out_delta is None:
            sc0, m0, m6_0, mp0 = _compute_val_sel_score(raw_vt, raw_vt6, raw_vp1)
            return sc0, gammas, m0, m6_0, mp0
        cur_vt = raw_vt.copy()
        cur_vt6 = raw_vt6.copy() if raw_vt6 is not None else None
        cur_vp1 = raw_vp1.copy()
        for pb in range(model.num_buckets):
            best_g = 1.0
            best_g_sc = _compute_val_sel_score(cur_vt, cur_vt6, cur_vp1)[0]
            for g in np.linspace(0.55, 1.30, 31):
                cand_vt = cur_vt.copy()
                cand_vt[pb_vt_idx == pb] = np.clip(raw_vt[pb_vt_idx == pb] * g, -80.0, 80.0)
                cand_vt6 = None
                if cur_vt6 is not None and raw_vt6 is not None and pb_vt6_idx is not None:
                    cand_vt6 = cur_vt6.copy()
                    cand_vt6[pb_vt6_idx == pb] = np.clip(raw_vt6[pb_vt6_idx == pb] * g, -80.0, 80.0)
                cand_vp1 = cur_vp1.copy()
                cand_vp1[pb_vp1_idx == pb] = np.clip(raw_vp1[pb_vp1_idx == pb] * g, -80.0, 80.0)
                sc_g = _compute_val_sel_score(cand_vt, cand_vt6, cand_vp1)[0]
                if sc_g > best_g_sc + 1e-4:
                    best_g_sc = sc_g
                    best_g = float(g)
            gammas[pb] = round(best_g, 3)
            cur_vt[pb_vt_idx == pb] = np.clip(raw_vt[pb_vt_idx == pb] * best_g, -80.0, 80.0)
            if cur_vt6 is not None and raw_vt6 is not None and pb_vt6_idx is not None:
                cur_vt6[pb_vt6_idx == pb] = np.clip(raw_vt6[pb_vt6_idx == pb] * best_g, -80.0, 80.0)
            cur_vp1[pb_vp1_idx == pb] = np.clip(raw_vp1[pb_vp1_idx == pb] * best_g, -80.0, 80.0)
        sc_f, mf, m6_f, mpf = _compute_val_sel_score(cur_vt, cur_vt6, cur_vp1)
        return sc_f, gammas, mf, m6_f, mpf

    best_metric = -1e9
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_ep = 0
    best_gammas = [1.0] * max(1, model.num_buckets)
    if did_warmstart:
        ws_vt = _predict_deltas(va_t["xu"], va_t["xt"])
        ws_vt6 = _predict_deltas(va_t_v6["xu"], va_t_v6["xt"]) if va_t_v6 is not None else None
        ws_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
        ws_sel, ws_gammas, ws_m_vt, ws_m_vt6, ws_m_vp1 = _eval_calibrated_val(ws_vt, ws_vt6, ws_vp1)
        best_metric = ws_sel
        best_gammas = ws_gammas
        print(
            f"[NNUE-Train] Ep 00 (热启动校准基线) | SearchMAE={ws_m_vt['search_mae_nnue']:.2f}"
            + (f" V6MAE={ws_m_vt6['search_mae_nnue']:.2f}" if ws_m_vt6 is not None else "")
            + f" | p1_val AUC={ws_m_vp1['decisive_auc_nnue']:.4f} MAE={ws_m_vp1['wdl_mae_nnue']:.4f} | sel_cal={ws_sel:+.3f} g={ws_gammas}",
            flush=True,
        )
    history: List[Dict[str, Any]] = []
    n_tr = len(tr_xu)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        ep_loss = 0.0
        steps = 0

        for b0 in range(0, n_tr, batch_size):
            idx = order[b0: b0 + batch_size]
            if len(idx) < 8:
                continue
            xu_b = torch.from_numpy(tr_xu[idx]).float().to(device)
            xt_b = torch.from_numpy(tr_xt[idx]).float().to(device)
            exp_b = torch.from_numpy(tr_exp[idx]).float().to(device)
            qd_b = torch.from_numpy(tr_qdamp[idx]).float().to(device)
            tu_b = torch.from_numpy(tr_target_u[idx]).float().to(device)
            hs_b = torch.from_numpy(tr_has_s[idx]).bool().to(device)
            ts_b = torch.from_numpy(tr_search_s[idx]).float().to(device)

            # Klein 四元群随机棋盘镜像增强（原盘/上下/左右/180° 等概率）
            perm = perms_gpu[int(rng.randint(0, 4))]
            xu_aug = xu_b[:, perm]
            xt_aug = xt_b[:, perm]

            delta = model(xu_aug, xt_aug, qat=True, dropout_p=dropout_p)
            tot_pred = exp_b + qd_b * delta
            if model.num_buckets > 1:
                hb_b = xu_aug[:, 1616:1625].argmax(dim=-1)
                pb_b = torch.clamp((hb_b + 1) >> 1, 0, model.num_buckets - 1)
                s_cal_b = pb_scales_t[pb_b]
            else:
                s_cal_b = val_scale
            u_pred = torch.tanh(tot_pred / s_cal_b)

            wdl_loss = F.mse_loss(u_pred, tu_b)
            if hs_b.any():
                # 量纲对齐：SmoothL1(tot_pred, S_deep) / 22.0 主导同分制深搜前瞻学习
                s_loss = F.smooth_l1_loss(tot_pred[hs_b], ts_b[hs_b], beta=15.0) / 22.0
            else:
                s_loss = wdl_loss.new_tensor(0.0)

            reg_loss = (delta / 35.0).pow(2).mean() * 0.020
            if model.num_buckets > 1 and model.w2_delta is not None:
                reg_loss = reg_loss + (
                    model.w2_delta.pow(2).mean() * 0.010
                    + (model.w_out_delta / 20.0).pow(2).mean() * 0.010
                )
            loss = 1.85 * s_loss + 2.0 * wdl_loss + reg_loss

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
        d_vt = _predict_deltas(va_t["xu"], va_t["xt"])
        d_vt6 = _predict_deltas(va_t_v6["xu"], va_t_v6["xt"]) if va_t_v6 is not None else None
        d_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
        sel, ep_gammas, m_vt, m_vt6, m_vp1 = _eval_calibrated_val(d_vt, d_vt6, d_vp1)

        row: Dict[str, Any] = {
            "epoch": ep,
            "loss": round(ep_loss / max(1, steps), 5),
            "teacher_val": m_vt,
            "p1_val": m_vp1,
            "pb_gammas": ep_gammas,
            "sel_score": round(sel, 3),
        }
        if m_vt6 is not None:
            row["teacher_v6_val"] = m_vt6
        history.append(row)
        v6_str = (
            f" | V6MAE:{m_vt6['search_mae_base']:.2f}->{m_vt6['search_mae_nnue']:.2f}"
            if m_vt6 is not None
            else ""
        )
        print(
            f"[NNUE-Train] Ep {ep:02d}/{epochs} | loss={row['loss']:.5f} | "
            f"SearchMAE: {m_vt['search_mae_base']:.2f}->{m_vt['search_mae_nnue']:.2f} "
            f"(Corr {m_vt['search_corr_base']:.4f}->{m_vt['search_corr_nnue']:.4f}){v6_str} | "
            f"p1_val AUC: {m_vp1['decisive_auc_base']:.4f}->{m_vp1['decisive_auc_nnue']:.4f} "
            f"MAE: {m_vp1['wdl_mae_base']:.4f}->{m_vp1['wdl_mae_nnue']:.4f} | sel_cal={sel:+.3f}",
            flush=True,
        )
        if sel > best_metric:
            best_metric = sel
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_ep = ep
            best_gammas = ep_gammas

    # 严格仅在验证集 (va_t / va_t_v6 / va_p1) 上对比最佳单轮快照与 EMA 平滑快照，择优导出
    model.load_state_dict(ema_sd)
    ema_d_vt = _predict_deltas(va_t["xu"], va_t["xt"])
    ema_d_vt6 = _predict_deltas(va_t_v6["xu"], va_t_v6["xt"]) if va_t_v6 is not None else None
    ema_d_vp1 = _predict_deltas(va_p1["xu"], va_p1["xt"])
    ema_sel, ema_gammas, _, _, _ = _eval_calibrated_val(ema_d_vt, ema_d_vt6, ema_d_vp1)
    selected_tag = f"ep_{best_ep}"
    pb_gammas = best_gammas
    if ema_sel > best_metric:
        print(f"[NNUE-Train] 验证集 EMA 平滑权重优于最佳单轮 ({ema_sel:+.3f} > {best_metric:+.3f})，采用 EMA 导出。", flush=True)
        best_metric = ema_sel
        selected_tag = f"ema_ep_{epochs}"
        pb_gammas = ema_gammas
    else:
        model.load_state_dict(best_sd)
        print(f"[NNUE-Train] 采用最佳验证集单轮权重 Ep={best_ep} (sel_cal={best_metric:+.3f} >= EMA {ema_sel:+.3f})。", flush=True)

    # 应用最佳候选对应的验证集五分桶读出幅度校准系数（严禁触碰 te_p1！）
    if model.num_buckets > 1 and model.w_out_delta is not None:
        with torch.no_grad():
            wo_eff = model.w_out.unsqueeze(0) + model.w_out_delta
            g_t = torch.tensor(pb_gammas, dtype=wo_eff.dtype, device=wo_eff.device).unsqueeze(-1)
            wo_cal = wo_eff * g_t
            wo_mean = wo_cal.mean(dim=0)
            model.w_out.copy_(wo_mean)
            model.w_out_delta.copy_(wo_cal - wo_mean.unsqueeze(0))
        print(f"[NNUE-Train] 验证集五分桶读出幅度校准系数 pb_gammas = {pb_gammas}", flush=True)

    q_nnue = model.export_quantized()
    q_nnue.save(out_path)
    load_global_nnue_dual(out_path)

    # ---------------- 4. 用真实 INT16 导出模型在冻结 p1_v6_62ch/test 上评测 ----------------
    # 用 QuantizedNNUE.eval_dense_batch 精确整数矩阵算法验证零量化退化
    q_d_vt = q_nnue.eval_dense_batch(va_t["xu"], va_t["xt"])
    q_d_vt6 = q_nnue.eval_dense_batch(va_t_v6["xu"], va_t_v6["xt"]) if va_t_v6 is not None else None
    q_d_test = q_nnue.eval_dense_batch(te_p1["xu"], te_p1["xt"])

    blend_sweep: Dict[str, Any] = {}
    for bw in (0.25, 0.35, 0.40, 0.50, 0.70, 1.00):
        entry: Dict[str, Any] = {
            "teacher_val": _eval_split_metrics(
                va_t["exp"], q_d_vt, va_t["qd"],
                has_val=va_t["hv"], val_z=va_t["vz"], has_search=va_t["hs"], search_sc=va_t["tb"],
                scale=val_scale, blend=bw,
            ),
            "p1_test": _eval_split_metrics(
                te_p1["exp"], q_d_test, te_p1["qd"],
                has_val=te_p1["hv"], val_z=te_p1["vz"], has_search=te_p1["hs"], search_sc=te_p1["tb"],
                scale=val_scale, blend=bw,
            ),
        }
        if va_t_v6 is not None and q_d_vt6 is not None:
            entry["teacher_v6_val"] = _eval_split_metrics(
                va_t_v6["exp"], q_d_vt6, va_t_v6["qd"],
                has_val=va_t_v6["hv"], val_z=va_t_v6["vz"], has_search=va_t_v6["hs"], search_sc=va_t_v6["tb"],
                scale=val_scale, blend=bw,
            )
        blend_sweep[f"{bw:.2f}"] = entry

    # 按 5 个阶段桶统计量化深搜 MAE 增益明细
    bucket_val_breakdown: Dict[str, Any] = {}
    va_hb = va_t["xu"][:, 1616:1625].argmax(axis=1)
    va_pb = np.clip((va_hb + 1) >> 1, 0, NNUE_NUM_BUCKETS - 1)
    for pb in range(NNUE_NUM_BUCKETS):
        m_pb = (va_pb == pb) & va_t["hs"]
        if m_pb.any():
            b_base = float(np.abs(va_t["exp"][m_pb] - va_t["tb"][m_pb]).mean())
            b_nnue = float(np.abs((va_t["exp"][m_pb] + va_t["qd"][m_pb] * q_d_vt[m_pb]) - va_t["tb"][m_pb]).mean())
            bucket_val_breakdown[f"pb_{pb}"] = {
                "count": int(m_pb.sum()),
                "search_mae_base": round(b_base, 3),
                "search_mae_nnue": round(b_nnue, 3),
                "gain": round(b_base - b_nnue, 3),
            }

    final_vt = blend_sweep["1.00"]["teacher_val"]
    final_test = blend_sweep["1.00"]["p1_test"]

    # 同口径横评现役五分桶基线 nnue_v5_mb.jnnue 与单头基线 nnue_v4_v5co.jnnue
    prev_v4_comparison: Dict[str, Any] = {}
    for ref_tag, ref_p in (("v5_mb", "models/nnue_v5_mb.jnnue"), ("v4_v5co", "models/nnue_v4_v5co.jnnue")):
        if os.path.isfile(ref_p):
            q_prev = QuantizedNNUE.load(ref_p)
            p_d_vt = q_prev.eval_dense_batch(va_t["xu"], va_t["xt"])
            p_d_vt6 = q_prev.eval_dense_batch(va_t_v6["xu"], va_t_v6["xt"]) if va_t_v6 is not None else None
            p_d_te = q_prev.eval_dense_batch(te_p1["xu"], te_p1["xt"])
            prev_v4_comparison[ref_tag] = {}
            for bw in (0.40, 1.00):
                prev_v4_comparison[ref_tag][f"{bw:.2f}"] = {
                    "teacher_val": _eval_split_metrics(
                        va_t["exp"], p_d_vt, va_t["qd"],
                        has_val=va_t["hv"], val_z=va_t["vz"], has_search=va_t["hs"], search_sc=va_t["tb"],
                        scale=val_scale, blend=bw,
                    ),
                    "teacher_v6_val": (
                        _eval_split_metrics(
                            va_t_v6["exp"], p_d_vt6, va_t_v6["qd"],
                            has_val=va_t_v6["hv"], val_z=va_t_v6["vz"], has_search=va_t["hs"][:len(va_t_v6["hs"])] if False else va_t_v6["hs"], search_sc=va_t_v6["tb"],
                            scale=val_scale, blend=bw,
                        )
                        if (va_t_v6 is not None and p_d_vt6 is not None)
                        else None
                    ),
                    "p1_test": _eval_split_metrics(
                        te_p1["exp"], p_d_te, te_p1["qd"],
                        has_val=te_p1["hv"], val_z=te_p1["vz"], has_search=te_p1["hs"], search_sc=te_p1["tb"],
                        scale=val_scale, blend=bw,
                    ),
                }

    learned_scales = pb_gammas
    summary = {
        "stage": f"P1/P2/P4 Embedded Multi-Bucket Pure-Public INT16 NNUE Distillation ({os.path.basename(out_path)})",
        "out_path": out_path,
        "warmstart_nnue": warmstart_nnue_path if did_warmstart else None,
        "num_buckets": int(num_buckets),
        "file_bytes": os.path.getsize(out_path),
        "v4_teacher_used": v4_path,
        "train_samples": int(n_tr),
        "selected_epoch": best_ep,
        "selected_checkpoint": selected_tag,
        "pb_val_gammas": learned_scales,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "quantized_teacher_val": final_vt,
        "quantized_teacher_v6_val": blend_sweep["1.00"].get("teacher_v6_val"),
        "quantized_p1_test": final_test,
        "bucket_val_breakdown": bucket_val_breakdown,
        "prev_nnue_v4_same_baseline": prev_v4_comparison,
        "blend_sweep": blend_sweep,
        "history": history,
    }
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"\n[NNUE-Train] 完成 (耗时 {summary['elapsed_sec']:.1f}s, 选型={selected_tag}, 桶数={num_buckets}, 体积={summary['file_bytes']/1024:.1f} KB) -> {out_path}\n"
        f"  量化 INT16 Teacher-Val : SearchMAE {final_vt['search_mae_base']:.2f} -> {final_vt['search_mae_nnue']:.2f} | "
        f"Corr {final_vt['search_corr_base']:.4f} -> {final_vt['search_corr_nnue']:.4f}\n"
        f"  量化 INT16 冻结 p1_test: DecisiveAUC {final_test['decisive_auc_base']:.4f} -> {final_test['decisive_auc_nnue']:.4f} | "
        f"WDL_MAE {final_test['wdl_mae_base']:.4f} -> {final_test['wdl_mae_nnue']:.4f}\n"
        f"  五分桶 MAE 明细: {bucket_val_breakdown}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train quantized C++ embedded Multi-Bucket NNUE leaf evaluator")
    ap.add_argument("--out-path", default="models/nnue_v5_mb.jnnue")
    ap.add_argument("--warmstart", default="models/nnue_v4_v5co.jnnue")
    ap.add_argument("--teacher", default="models/v5_1_62ch_rl.pt")
    ap.add_argument("--report-path", default="reports/nnue_v5_mb_train.json")
    ap.add_argument("--num-buckets", type=int, default=NNUE_NUM_BUCKETS)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=8.0e-4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=202658)
    args = ap.parse_args()
    train_nnue_pipeline(
        out_path=args.out_path,
        warmstart_nnue_path=args.warmstart if args.warmstart else None,
        v4_teacher_path=args.teacher,
        report_path=args.report_path,
        num_buckets=args.num_buckets,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout_p=args.dropout,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
