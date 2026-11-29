"""第二步落地（阶段：P2）— V7.0-WDL-Macro 大局观与胜和相变双头蒸馏管线：
1. 导出零泄漏 74ch 真实人类高手实战谱 `datasets/p1_v7_74ch`（继承 `p1_v6_62ch` 的 760/95/96 局冻结 `canonical_test.json` 切分）；
2. 从 `models/v6_1_74ch_rl.pt` 执行 Step-0 零扰动热启动，激活 `JunqiNet(use_macro_wdl=True)`（20 维胜和相变标量同时注入指针策略上下文与三分类 WDL 头）；
3. 三源解耦大局观蒸馏（打破 C++ 5 步子力教师天花板）：
   - 源 A：951 局人类高手实战谱 **胜方 + 劣势成功守和方** 优势加权模仿（仅用 `ch68/ch66` 与 `>=42` 分硬掉子红线过滤人类偶发漏算，完整保留弃排长抢翻、满营跨界翻棋、保工兵破雷、炸师长求拖和等宏观棋感）；
   - 源 B：`junqi/strategic_sandbox.py` 四大宏观母题对比 DPO 与胜和相变锚点；
   - 源 C：`p2_teacher_v6` + `blunder_anchor_v6_merged_74ch` 纯战术死活防恶手锚点；
4. 代数解耦三分类 WDL 精校（`p1_v7_74ch/train` 真实胜/和/负标签 + 宏观相变状态），严禁在训练或选型期触碰冻结 `test` 集。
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
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays, value_health_metrics
from junqi.v6_tactical_planes import upgrade_62ch_to_74ch_np

PROTECTED_MODELS = {
    os.path.abspath("models/best.pt"),
    os.path.abspath("models/v3_2_62ch_breakout_best.pt"),
    os.path.abspath("models/v4_0_62ch_rail_attn.pt"),
    os.path.abspath("models/v4_2_62ch_rail_attn.pt"),
    os.path.abspath("models/v5_0_distill.pt"),
    os.path.abspath("models/v5_1_62ch_rl.pt"),
    os.path.abspath("models/v6_0_distill.pt"),
    os.path.abspath("models/v6_1_74ch_rl.pt"),
}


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


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_p1_v7_74ch_exported(src_dir: str, dst_dir: str, device: str) -> Dict[str, Any]:
    """将零泄漏 62ch 人类复盘集无损升维落盘为 74ch (`datasets/p1_v7_74ch`)，100% 保持原对局切分与冻结 test 隔离。"""
    meta_dst = os.path.join(dst_dir, "metadata.json")
    if (
        os.path.isfile(meta_dst)
        and os.path.isfile(os.path.join(dst_dir, "train.npz"))
        and os.path.isfile(os.path.join(dst_dir, "val.npz"))
        and os.path.isfile(os.path.join(dst_dir, "test.npz"))
    ):
        with open(meta_dst, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("in_channels", 0)) == NUM_CHANNELS_V6 and bool(meta.get("leak_free", False)):
            print(f"[P1-74ch] 复用已导出零泄漏数据集: {dst_dir}", flush=True)
            return meta

    with open(os.path.join(src_dir, "metadata.json"), "r", encoding="utf-8") as f:
        src_meta = json.load(f)
    with open("datasets/canonical_test.json", "r", encoding="utf-8") as f:
        canon_files = set(json.load(f)["files"])
    tr_files = set(src_meta["split_files"]["train"])
    va_files = set(src_meta["split_files"]["val"])
    te_files = set(src_meta["split_files"]["test"])
    assert len(tr_files & canon_files) == 0 and len(va_files & canon_files) == 0, "训练/验证集与 canonical_test 存在重叠！"
    assert te_files == canon_files, "测试集不等于 canonical_test！"

    os.makedirs(dst_dir, exist_ok=True)
    hashes = {}
    for split in ("train", "val", "test"):
        src_npz = os.path.join(src_dir, f"{split}.npz")
        dst_npz = os.path.join(dst_dir, f"{split}.npz")
        with np.load(src_npz) as d:
            st62 = d["states"].astype(np.float32)
            assert float(np.abs(st62[:, 35]).max()) == 0.0, f"{src_npz} ch35 != 0.0！"
            st74 = upgrade_62ch_to_74ch_np(st62, device=device)
            assert st74.shape[1] == NUM_CHANNELS_V6
            payload = {k: d[k] for k in d.files if k != "states"}
            payload["states"] = st74
            np.savez_compressed(dst_npz, **payload)
        hashes[f"{split}.npz"] = _sha256_file(dst_npz)
        print(f"[P1-74ch] 已导出 {dst_npz}: shape={st74.shape}", flush=True)

    new_meta = copy.deepcopy(src_meta)
    new_meta["version"] = "7.0.0"
    new_meta["in_channels"] = NUM_CHANNELS_V6
    new_meta["upgraded_from"] = src_dir
    new_meta["leak_free"] = True
    new_meta["hashes"] = hashes
    with open(meta_dst, "w", encoding="utf-8") as f:
        json.dump(new_meta, f, ensure_ascii=False, indent=2)
    return new_meta


@torch.no_grad()
def build_human_advantage_macro_stream(
    p1_74_train_npz: str,
    anchor_net: JunqiNet,
    device: str,
    max_samples: int = 28000,
    seed: int = 20261129,
) -> Dict[str, np.ndarray]:
    """从 90,645 步真实人类高手训练谱中提取『胜方 + 劣势成功守和方』大局观样本，并用 74ch 物理防送子平面过滤低级失误。"""
    anchor_net.eval()
    with np.load(p1_74_train_npz) as d:
        states = d["states"].astype(np.float32)
        masks = d["masks"].astype(bool)
        actions = d["actions"].astype(np.int64)
        val_cls = d["val_classes"].astype(np.int64)
        has_val = d["has_values"].astype(bool)
        phases = d["phases"].astype(np.int64)

    assert states.shape[1] == NUM_CHANNELS_V6 and float(np.abs(states[:, 35]).max()) == 0.0

    # 先按优势条件筛选候选下标：
    # 1) 最终获胜方 (val_cls == 0)
    # 2) 子力落后却成功拖和方 (val_cls == 1 且 md < -0.025)
    # 3) 开局抢营翻棋期不败方 (phases == 0 且 val_cls in {0, 1} 且动作属翻棋 ha < 50)
    cand_indices: List[int] = []
    for i in range(len(states)):
        if not has_val[i]:
            continue
        ha = int(actions[i])
        if ha < 0 or not masks[i, ha]:
            continue
        vc = int(val_cls[i])
        md_i = float(states[i, 25, 0, 0])
        ph_i = int(phases[i])
        is_win_play = (vc == 0)
        is_def_draw_hold = (vc == 1 and md_i < -0.025)
        is_open_flip = (ph_i == 0 and vc in (0, 1) and ha < 50)
        if not (is_win_play or is_def_draw_hold or is_open_flip):
            continue

        # 74ch 显式战术安全网：剔除人类偶发把明子白送到敌一步净吃火力网 (ch68) 的漏算手
        if ha >= 50:
            to_cell = (ha - 50) % 60
            tr, tc = divmod(to_cell, 5)
            opp_occ = float(states[i, 12:24, tr, tc].sum())
            unsafe_land = float(states[i, 68, tr, tc])
            if opp_occ < 0.5 and unsafe_land > 0.38:
                continue
        cand_indices.append(i)

    rng = np.random.RandomState(seed)
    if len(cand_indices) > max_samples:
        cand_arr = rng.choice(np.array(cand_indices, dtype=np.int64), size=max_samples, replace=False)
        cand_arr.sort()
    else:
        cand_arr = np.array(cand_indices, dtype=np.int64)

    sub_s = states[cand_arr]
    sub_m = masks[cand_arr]
    sub_a = actions[cand_arr]
    sub_vc = val_cls[cand_arr]
    n = len(cand_arr)

    pi_out = np.zeros((n, 3650), dtype=np.float32)
    best_out = np.zeros(n, dtype=np.int64)
    bmask_out = np.zeros((n, 3650), dtype=bool)
    margin_out = np.zeros(n, dtype=np.float32)
    has_dpo_out = np.zeros(n, dtype=bool)
    wdl_out = np.zeros((n, 3), dtype=np.float32)
    keep: List[int] = []

    bs = 512
    for s in range(0, n, bs):
        e = min(n, s + bs)
        xb = torch.from_numpy(sub_s[s:e]).to(device)
        mb = torch.from_numpy(sub_m[s:e]).to(device)
        p_logits, v_logits = anchor_net(xb, legal_mask=mb)
        p_anc = F.softmax(p_logits, dim=-1).cpu().numpy()
        v_anc = F.softmax(v_logits, dim=-1).cpu().numpy()

        for j in range(e - s):
            idx = s + j
            ha = int(sub_a[idx])
            win_cap_max = float(sub_s[idx, 66].max())
            # 若盘面存在明显一步白吃大子/拔旗 (ch66 >= 0.68) 而人类着法概率极低，说明人类漏看战术吃子，跳过
            if win_cap_max >= 0.68 and float(p_anc[j, ha]) < 0.02:
                continue

            # 优势人类宏观着法赋予 0.65 主导权重，混合 0.35 V6.1 分布保持平滑熵
            h_blend = 0.68 if int(sub_vc[idx]) == 1 else 0.62
            row_pi = (1.0 - h_blend) * p_anc[j]
            row_pi[ha] += h_blend
            row_pi /= max(1e-9, float(row_pi.sum()))
            pi_out[idx] = row_pi
            best_out[idx] = ha

            hard_w = np.zeros(3, dtype=np.float32)
            hard_w[int(sub_vc[idx])] = 1.0
            wdl_out[idx] = 0.75 * hard_w + 0.25 * v_anc[j]
            keep.append(idx)

    ka = np.array(keep, dtype=np.int64)
    print(f"[HumanMacro] 精选人类高手优势/守和着法: {len(ka):,} / {len(states):,}", flush=True)
    return {
        "states": sub_s[ka],
        "masks": sub_m[ka],
        "pi": pi_out[ka],
        "best_idx": best_out[ka],
        "blunder_mask": bmask_out[ka],
        "dpo_margin": margin_out[ka],
        "has_dpo": has_dpo_out[ka],
        "soft_wdl": wdl_out[ka],
        "is_blunder": np.zeros(len(ka), dtype=bool),
    }


def _prepare_teacher_or_blunder_74ch(
    npz_path: str,
    *,
    device: str,
    blunder_ev_gap: float = 24.0,
    human_macro_gap: float = 42.0,
    human_blend: float = 0.48,
    is_hard_bank: bool = False,
) -> Dict[str, np.ndarray]:
    """构建教师/错题 74ch 数据流：将旧版 10 分人类融合门槛放宽至 42 分（仅拦截真掉中大子，全面放行人类宏观选择）！"""
    with np.load(npz_path) as d:
        raw_states = d["states"].astype(np.float32)
        assert float(np.abs(raw_states[:, 35]).max()) == 0.0, f"致命违规：{npz_path} ch35 != 0.0！"
        masks = d["masks"].astype(bool)
        h_acts = d["human_actions"].astype(np.int64) if "human_actions" in d.files else np.full(len(raw_states), -1, dtype=np.int64)
        val_cls = d["val_classes"].astype(np.int64) if "val_classes" in d.files else np.full(len(raw_states), -1, dtype=np.int64)
        has_val = d["has_values"].astype(bool) if "has_values" in d.files else np.zeros(len(raw_states), dtype=bool)
        t_idx = d["teacher_act_indices"].astype(np.int64)
        t_sc = d["teacher_act_scores"].astype(np.float64)
        t_best_raw = (
            d["teacher_best_score"].astype(np.float64)
            if "teacher_best_score" in d.files
            else np.max(np.where(t_idx >= 0, t_sc, -1e9), axis=1)
        )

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
        tau = 1.2 if is_mate_band else (5.0 if is_hard_bank else 14.0)
        shifted = np.clip((comp_scores - top_comp) / tau, -50.0, 0.0)
        exps = np.exp(shifted)
        probs = (exps / max(1e-12, float(exps.sum()))).astype(np.float32)
        pi_arr[i, ia] = probs

        ha = int(h_acts[i])
        vc_i = int(val_cls[i]) if has_val[i] else -1
        # 当人类为赢棋方或守和方，且未发生 >=42 分严重掉子且非必杀漏算时，高比例融合人类大局选择！
        if (not is_hard_bank) and (not is_mate_band) and ha >= 0 and masks[i, ha] and vc_i in (0, 1):
            match_pos = np.where(ia == ha)[0]
            if len(match_pos) > 0 and (top_comp - float(comp_scores[match_pos[0]])) <= human_macro_gap:
                pi_arr[i] *= (1.0 - human_blend)
                pi_arr[i, ha] += human_blend

        gaps = top_comp - comp_scores
        eff_gap_thr = blunder_ev_gap if is_hard_bank else 36.0
        bad_locs = np.where(gaps >= eff_gap_thr)[0]
        if len(bad_locs) > 0:
            bad_acts = ia[bad_locs]
            blunder_mask[i, bad_acts] = True
            has_dpo[i] = True
            min_gap = float(np.min(gaps[bad_locs]))
            base_m = min(3.30, max(0.85, min_gap / 24.0))
            if is_hard_bank:
                base_m = min(3.55, base_m + 0.35)
            dpo_margin[i] = base_m

        if has_val[i] and val_cls[i] in (0, 1, 2):
            hard_w = np.zeros(3, dtype=np.float32)
            hard_w[int(val_cls[i])] = 1.0
            t_ev = math.tanh(float(np.clip(t_best_raw[i], -800.0, 800.0)) / 185.0)
            p_d = 0.42 * (1.0 - abs(t_ev))
            p_w = max(0.0, 0.5 * (1.0 - p_d + t_ev))
            p_l = max(0.0, 1.0 - p_d - p_w)
            t_wdl = np.array([p_w, p_d, p_l], dtype=np.float32)
            soft_wdl[i] = 0.78 * hard_w + 0.22 * t_wdl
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


def _compute_listwise_dpo_loss(
    logits: torch.Tensor,
    best_idx: torch.Tensor,
    blunder_mask: torch.Tensor,
    dpo_margin: torch.Tensor,
    has_dpo: torch.Tensor,
    beta: float = 1.45,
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


@torch.no_grad()
def evaluate_macro_val_suite(net: JunqiNet, macro_val: Dict[str, np.ndarray], device: str) -> Dict[str, float]:
    """在独立生成的四大宏观战略验证集上测试正手命中率、劣手率与三分类 WDL 交叉熵。"""
    net.eval()
    xs = macro_val["states"]
    ms = macro_val["masks"]
    pis = macro_val["pi"]
    bmasks = macro_val["blunder_mask"]
    hdpo = macro_val["has_dpo"]
    wdls = macro_val["soft_wdl"]

    n = len(xs)
    bs = 256
    good_hits = 0
    bad_hits = 0
    dpo_cnt = 0
    wdl_kl_sum = 0.0

    for s in range(0, n, bs):
        e = min(n, s + bs)
        xb = torch.from_numpy(xs[s:e]).to(device)
        mb = torch.from_numpy(ms[s:e]).to(device)
        tw = torch.from_numpy(wdls[s:e]).to(device)
        logits, vlg = net(xb, legal_mask=mb)
        preds = logits.argmax(dim=-1).cpu().numpy()
        log_vp = F.log_softmax(vlg, dim=-1)
        wdl_kl = F.kl_div(log_vp, tw, reduction="sum").item()
        wdl_kl_sum += float(wdl_kl)

        for j, pr in enumerate(preds):
            idx = s + j
            if not hdpo[idx]:
                continue
            dpo_cnt += 1
            if pis[idx, int(pr)] > 0.01:
                good_hits += 1
            if bmasks[idx, int(pr)]:
                bad_hits += 1

    denom = max(1, dpo_cnt)
    return {
        "dpo_cases": dpo_cnt,
        "macro_good_rate": round(good_hits / denom, 4),
        "macro_bad_rate": round(bad_hits / denom, 4),
        "macro_wdl_kl": round(wdl_kl_sum / max(1, n), 4),
    }


@torch.no_grad()
def evaluate_hard_npz(net: JunqiNet, npz_path: str, device: str) -> Dict[str, float]:
    net.eval()
    with np.load(npz_path) as d:
        raw_s = d["states"].astype(np.float32)
        states = raw_s if raw_s.shape[1] == NUM_CHANNELS_V6 else upgrade_62ch_to_74ch_np(raw_s, device=device)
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
        if reg >= 25.0:
            blunders += 1

    m = max(1, len(regrets))
    return {
        "samples": len(regrets),
        "top1_near_opt_rate": round(top1_hits / m, 4),
        "blunder_rate_25": round(blunders / m, 4),
        "mean_regret": round(float(np.mean(regrets)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="models/v6_1_74ch_rl.pt")
    parser.add_argument("--p1-src", default="datasets/p1_v6_62ch")
    parser.add_argument("--p1-74-dir", default="datasets/p1_v7_74ch")
    parser.add_argument("--teacher-dir", default="datasets/p2_teacher_v6_62ch")
    parser.add_argument("--blunder-anchor", default="datasets/blunder_anchor_v6_merged_74ch/train.npz")
    parser.add_argument("--blunder-val", default="datasets/blunder_bank_w3_apk_clock_62ch/val.npz")
    parser.add_argument("--out", default="models/v7_0_74ch_wdl_macro.pt")
    parser.add_argument("--report", default="reports/v7_0_wdl_macro_train.json")
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--joint-epochs", type=int, default=6)
    parser.add_argument("--value-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dpo-weight", type=float, default=0.65)
    parser.add_argument("--anchor-kl-weight", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    if os.path.abspath(args.out) in PROTECTED_MODELS:
        raise RuntimeError(f"严禁覆盖受保护或现役基线模型: {args.out}")

    _set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    # 1. 导出零泄漏 74ch 人类复盘库 datasets/p1_v7_74ch
    ensure_p1_v7_74ch_exported(args.p1_src, args.p1_74_dir, device=device)

    # 2. Step-0 零扰动热启动 V7.0 (use_macro_wdl=True)
    print(f"[V7-Train] 加载 V6.1 基座: {args.base} (device={device}) ...", flush=True)
    anchor_net = JunqiNet.load_from_file(args.base, device=device)
    anchor_net.eval()
    for p in anchor_net.parameters():
        p.requires_grad = False

    v7_net = JunqiNet(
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
    ).to(device)
    JunqiNet.load_state_dict_into(v7_net, anchor_net.state_dict())

    # 3. 构建四大训练与验证数据流
    p1_train_74 = load_p1_arrays(args.p1_74_dir, "train")
    p1_val_74 = load_p1_arrays(args.p1_74_dir, "val")
    assert float(np.abs(p1_train_74["x"][:, 35]).max()) == 0.0

    tr_human_macro = build_human_advantage_macro_stream(
        os.path.join(args.p1_74_dir, "train.npz"), anchor_net, device=device, max_samples=26000, seed=args.seed
    )
    tr_teacher = _prepare_teacher_or_blunder_74ch(
        os.path.join(args.teacher_dir, "train.npz"), device=device, blunder_ev_gap=32.0, human_macro_gap=42.0, human_blend=0.48, is_hard_bank=False
    )
    tr_blunder = _prepare_teacher_or_blunder_74ch(
        args.blunder_anchor, device=device, blunder_ev_gap=18.0, is_hard_bank=True
    )
    tr_macro_sb = build_macro_contrastive_tensors(n_groups=1100, seed=args.seed + 101)
    va_macro_sb = build_macro_contrastive_tensors(n_groups=260, seed=args.seed + 909)

    # 校验 Step-0 严格 0.0 零扰动等价
    v7_net.eval()
    with torch.no_grad():
        xb0 = torch.from_numpy(va_macro_sb["states"][:32]).to(device)
        mb0 = torch.from_numpy(va_macro_sb["masks"][:32]).to(device)
        p_a, v_a = anchor_net(xb0, legal_mask=mb0)
        p_7, v_7 = v7_net(xb0, legal_mask=mb0)
        dp = float((p_a - p_7).abs().max().item())
        dv = float((v_a - v_7).abs().max().item())
    print(f"[V7-Train] Step-0 热启动零扰动校验: max_policy_diff={dp:.2e}, max_value_diff={dv:.2e}", flush=True)
    assert dp == 0.0 and dv == 0.0, "V7 Step-0 未严格归零！"

    base_macro_eval = evaluate_macro_val_suite(anchor_net, va_macro_sb, device=device)
    base_blunder_eval = evaluate_hard_npz(anchor_net, args.blunder_val, device=device)
    print(f"[V7-Train] V6.1 基座基准 | macro_val={base_macro_eval} | blunder_val={base_blunder_eval}", flush=True)

    # 合并三源策略池：人类高手优势谱 + 放宽人类融合的教师谱 + 2x 防恶手锚点 + 4x 宏观战略母题对比
    common_keys = ("states", "masks", "pi", "best_idx", "blunder_mask", "dpo_margin", "has_dpo", "soft_wdl", "is_blunder")
    merged: Dict[str, np.ndarray] = {}
    for k in common_keys:
        parts = [
            tr_human_macro[k],
            tr_teacher[k],
            tr_blunder[k],
            tr_blunder[k],
            tr_macro_sb[k],
            tr_macro_sb[k],
            tr_macro_sb[k],
            tr_macro_sb[k],
        ]
        merged[k] = np.concatenate(parts, axis=0)

    n_total = len(merged["states"])
    print(
        f"[V7-Train] 融合大局观+战术池就绪: N={n_total:,} "
        f"(human_adv={len(tr_human_macro['states']):,}, teacher={len(tr_teacher['states']):,}, "
        f"blunder_2x={2*len(tr_blunder['states']):,}, macro_4x={4*len(tr_macro_sb['states']):,})",
        flush=True,
    )

    history: List[Dict[str, Any]] = []

    def _run_policy_epoch(opt: torch.optim.Optimizer, stage_tag: str) -> Dict[str, Any]:
        v7_net.train()
        _freeze_bn_stats(v7_net)
        perm = np.random.permutation(n_total)
        bs = int(args.batch_size)
        steps = 0
        ce_sum, dpo_sum, kl_sum, v_sum = 0.0, 0.0, 0.0, 0.0

        for s in range(0, n_total, bs):
            idx = perm[s:s + bs]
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
            logits, vlg = v7_net(xb, legal_mask=mb)
            log_p = F.log_softmax(logits, dim=-1)
            ce_per = -(pib * log_p).sum(dim=-1)
            row_w = torch.where(ibb, torch.full_like(ce_per, 1.25), torch.ones_like(ce_per))
            p_ce = (ce_per * row_w).mean()

            dpo_l = _compute_listwise_dpo_loss(logits, bib, bmb, dmb, hdb, beta=1.45)

            with torch.no_grad():
                anc_lg, _ = anchor_net(xb, legal_mask=mb)
                anc_p = F.softmax(anc_lg, dim=-1)
            kl_anc = F.kl_div(log_p, anc_p, reduction="batchmean")

            log_vp = F.log_softmax(vlg, dim=-1)
            v_ce = -(swb * log_vp).sum(dim=-1).mean()

            loss = p_ce + float(args.dpo_weight) * dpo_l + float(args.anchor_kl_weight) * kl_anc + 0.30 * v_ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in v7_net.parameters() if p.requires_grad], max_norm=2.5)
            opt.step()

            ce_sum += float(p_ce.item())
            dpo_sum += float(dpo_l.item())
            kl_sum += float(kl_anc.item())
            v_sum += float(v_ce.item())
            steps += 1

        v7_net.eval()
        m_eval = evaluate_macro_val_suite(v7_net, va_macro_sb, device=device)
        b_eval = evaluate_hard_npz(v7_net, args.blunder_val, device=device)
        rec = {
            "stage": stage_tag,
            "ce": round(ce_sum / max(1, steps), 4),
            "dpo": round(dpo_sum / max(1, steps), 4),
            "kl_v6_1": round(kl_sum / max(1, steps), 4),
            "val_macro": m_eval,
            "val_blunder": b_eval,
        }
        print(
            f"[{stage_tag}] ce={rec['ce']:.4f} dpo={rec['dpo']:.4f} kl={rec['kl_v6_1']:.4f} | "
            f"macro_good={m_eval['macro_good_rate']:.4f} macro_bad={m_eval['macro_bad_rate']:.4f} | "
            f"blunder25={b_eval['blunder_rate_25']:.4f}",
            flush=True,
        )
        history.append(rec)
        return rec

    # ---------------- Stage 1: 冻结主干，预热新增 macro_policy_ctx / macro_value_head / pointer_policy_head ----------------
    for name, p in v7_net.named_parameters():
        p.requires_grad = name.startswith(("macro_policy_ctx", "macro_value_head", "pointer_policy_head", "policy_head", "card_value_head"))
    opt_warm = torch.optim.AdamW(
        [p for p in v7_net.parameters() if p.requires_grad], lr=3.5e-4, weight_decay=1.5e-4
    )
    for ep in range(1, args.warmup_epochs + 1):
        _run_policy_epoch(opt_warm, f"WarmupMacro-{ep}/{args.warmup_epochs}")

    # ---------------- Stage 2: 解冻后半主干 + 注意力 + 双头协同蒸馏 ----------------
    n_blocks = len(v7_net.blocks)
    mid_split = n_blocks // 2
    trunk_params, head_params = [], []
    for name, p in v7_net.named_parameters():
        if name.startswith("value_scalar") or name.startswith("in_conv"):
            p.requires_grad = False
            continue
        if name.startswith("blocks."):
            b_idx = int(name.split(".")[1])
            if b_idx < mid_split:
                p.requires_grad = False
                continue
            p.requires_grad = True
            trunk_params.append(p)
        else:
            p.requires_grad = True
            head_params.append(p)

    opt_joint = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": 6.5e-5, "weight_decay": 2e-4},
            {"params": head_params, "lr": 2.2e-4, "weight_decay": 1.5e-4},
        ]
    )
    sched_joint = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=max(1, args.joint_epochs), eta_min=2e-5)

    best_pol_score = -1e9
    best_pol_sd = copy.deepcopy(v7_net.state_dict())
    for ep in range(1, args.joint_epochs + 1):
        rec = _run_policy_epoch(opt_joint, f"JointMacro-{ep}/{args.joint_epochs}")
        sched_joint.step()
        # 联合选型准则：宏观正手率高、宏观劣手率低，且战术错题恶手率严守底线
        sc = (
            rec["val_macro"]["macro_good_rate"] * 65.0
            + (1.0 - rec["val_macro"]["macro_bad_rate"]) * 45.0
            + (1.0 - rec["val_blunder"]["blunder_rate_25"]) * 75.0
            - rec["val_blunder"]["mean_regret"] * 0.25
        )
        if sc > best_pol_score:
            best_pol_score = sc
            best_pol_sd = copy.deepcopy(v7_net.state_dict())

    v7_net.load_state_dict(best_pol_sd)
    # 恢复 V6.1 校准过的 value_head / card_value_head 起点，进入 Stage 3 代数解耦三分类 WDL 精校
    v7_net.value_head.load_state_dict(anchor_net.value_head.state_dict())
    v7_net.card_value_head.load_state_dict(anchor_net.card_value_head.state_dict())
    v7_net.value_logit_adj.copy_(anchor_net.value_logit_adj)
    nn.init.zeros_(v7_net.macro_value_head[-1].weight)
    nn.init.zeros_(v7_net.macro_value_head[-1].bias)

    # ---------------- Stage 3: 代数解耦三分类 WDL + 宏观胜和相变精校 ----------------
    for name, p in v7_net.named_parameters():
        p.requires_grad = name.startswith(("macro_value_head", "card_value_head", "value_head"))

    opt_val = torch.optim.AdamW(
        [
            {"params": list(v7_net.macro_value_head.parameters()), "lr": 9.0e-4, "weight_decay": 2e-3},
            {"params": list(v7_net.card_value_head.parameters()), "lr": 5.0e-4, "weight_decay": 3e-3},
            {"params": list(v7_net.value_head.parameters()), "lr": 5.0e-5, "weight_decay": 4e-3},
        ]
    )
    sched_val = torch.optim.lr_scheduler.CosineAnnealingLR(opt_val, T_max=max(1, args.value_epochs), eta_min=1e-5)

    # 组装硬三分类 p1_train_74 + 软 WDL 宏观相变集 (6x 加权让无工兵对雷阵=Draw、双营抗单炸=Draw 学深学透)
    p1_hard_wdl = np.zeros((len(p1_train_74["y"]), 3), dtype=np.float32)
    p1_hard_wdl[np.arange(len(p1_train_74["y"])), p1_train_74["y"].astype(np.int64)] = 1.0
    sb_x = tr_macro_sb["states"]
    sb_w = tr_macro_sb["soft_wdl"]
    sb_v = sb_w[:, 0] - sb_w[:, 2]

    all_vx = np.concatenate([p1_train_74["x"]] + [sb_x] * 6, axis=0)
    all_vw = np.concatenate([p1_hard_wdl] + [sb_w] * 6, axis=0)
    all_vn = np.concatenate([p1_train_74["v"].astype(np.float32)] + [sb_v] * 6, axis=0)
    all_is_sb = np.concatenate(
        [np.zeros(len(p1_train_74["x"]), dtype=bool)] + [np.ones(len(sb_x), dtype=bool)] * 6, axis=0
    )
    n_vx = len(all_vx)
    steps_v = max(160, n_vx // 256)

    init_vh = evaluate_value_health(v7_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
    init_m_va = evaluate_macro_val_suite(v7_net, va_macro_sb, device=device)
    best_val_sc = (
        float(init_vh.get("auc") or 0.0) * 1.8
        + float(init_vh["balanced_acc"]) * 0.75
        - float(init_vh["mae"]) * 1.15
        - float(init_m_va["macro_wdl_kl"]) * 0.12
        - (2.0 if init_vh["collapse_warning"] else 0.0)
    )
    best_val_sd = copy.deepcopy(v7_net.state_dict())
    v7_net.value_logit_adj.zero_()

    for v_ep in range(1, args.value_epochs + 1):
        v7_net.eval()
        v7_net.macro_value_head.train()
        v7_net.card_value_head.train()
        v7_net.value_head.train()
        _freeze_bn_stats(v7_net.value_head)

        perm_v = np.random.permutation(n_vx)
        v_loss_sum = 0.0
        for s_v in range(0, steps_v * 256, 256):
            idx_v = perm_v[s_v:s_v + 256]
            if len(idx_v) < 64:
                break
            xb_v = torch.from_numpy(all_vx[idx_v]).to(device)
            wb_v = torch.from_numpy(all_vw[idx_v]).to(device)
            vnb_v = torch.from_numpy(all_vn[idx_v]).to(device)
            is_sb_b = torch.from_numpy(all_is_sb[idx_v]).to(device)

            opt_val.zero_grad(set_to_none=True)
            with torch.no_grad():
                feat_v = v7_net._extract_features(xb_v)
                base_sc = v7_net.value_scalar(state_scalars(xb_v)) if v7_net.scalar_skip else 0.0
                _, anc_vl = anchor_net(xb_v)
                anc_p = F.softmax(anc_vl, dim=-1)

            sp_v = v7_net.value_head(feat_v)
            card_v = v7_net.card_value_head(F.dropout(card_counting_scalars(xb_v), p=0.05, training=True))
            macro_v = v7_net.macro_value_head(F.dropout(macro_wdl_scalars(xb_v), p=0.05, training=True))
            vl_v = sp_v + base_sc + card_v + macro_v

            log_pr = F.log_softmax(vl_v, dim=-1)
            pr_v = F.softmax(vl_v, dim=-1)
            smooth_w = 0.95 * wb_v + 0.05 / 3.0
            ce_v = -(smooth_w * log_pr).sum(dim=-1).mean()
            mse_v = F.mse_loss(pr_v[:, 0] - pr_v[:, 2], vnb_v)
            # 仅对常规人类谱样本施加对 V6.1 价值信任域 KL，允许宏观相变态彻底纠偏子力幻觉！
            non_sb = ~is_sb_b
            trust_kl = (
                F.kl_div(log_pr[non_sb], anc_p[non_sb], reduction="batchmean")
                if bool(non_sb.any())
                else vl_v.new_zeros(())
            )
            sp_l2 = (sp_v ** 2).mean()

            loss_v = 0.68 * ce_v + 0.28 * mse_v + 0.18 * trust_kl + 0.48 * sp_l2
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(
                list(v7_net.macro_value_head.parameters())
                + list(v7_net.card_value_head.parameters())
                + list(v7_net.value_head.parameters()),
                max_norm=1.5,
            )
            opt_val.step()
            v_loss_sum += float(loss_v.item())

        sched_val.step()
        v7_net.eval()
        vh = evaluate_value_health(v7_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
        m_va = evaluate_macro_val_suite(v7_net, va_macro_sb, device=device)
        sc_v = (
            float(vh.get("auc") or 0.0) * 1.8
            + float(vh["balanced_acc"]) * 0.75
            - float(vh["mae"]) * 1.15
            - float(m_va["macro_wdl_kl"]) * 0.12
            - (2.0 if vh["collapse_warning"] else 0.0)
        )
        print(
            f"[ValueCal-{v_ep}/{args.value_epochs}] loss={v_loss_sum/max(1, steps_v):.4f} | "
            f"p1_val: BalAcc={vh['balanced_acc']:.4f} AUC={vh['auc']:.4f} MAE={vh['mae']:.4f} | "
            f"macro_wdl_kl={m_va['macro_wdl_kl']:.4f}",
            flush=True,
        )
        if sc_v > best_val_sc:
            best_val_sc = sc_v
            best_val_sd = copy.deepcopy(v7_net.state_dict())

    v7_net.load_state_dict(best_val_sd)
    v7_net.eval()

    # Stage 3.5: 仅在 p1_val_74 上做和棋偏置微调（严禁触碰 test）
    with torch.no_grad():
        v7_net.value_logit_adj.zero_()
        raw_vlg = []
        for b in range(0, len(p1_val_74["y"]), 512):
            xs = torch.from_numpy(p1_val_74["x"][b:b + 512]).float().to(device)
            _, vlg = v7_net(xs)
            raw_vlg.append(vlg.cpu().numpy())
        raw_val_logits = np.concatenate(raw_vlg, axis=0)

    base_vh = evaluate_value_health(v7_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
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
        v7_net.value_logit_adj.copy_(torch.tensor([0.0, -best_adj, 0.0], device=device))

    # 最终单次冻结 p1_test 盲测核验
    p1_test_74 = load_p1_arrays(args.p1_74_dir, "test")
    base_test_h = evaluate_value_health(anchor_net, p1_test_74["x"], p1_test_74["y"], p1_test_74["v"], device=device)
    final_test_h = evaluate_value_health(v7_net, p1_test_74["x"], p1_test_74["y"], p1_test_74["v"], device=device)
    final_val_h = evaluate_value_health(v7_net, p1_val_74["x"], p1_val_74["y"], p1_val_74["v"], device=device)
    final_macro_eval = evaluate_macro_val_suite(v7_net, va_macro_sb, device=device)
    final_blunder_eval = evaluate_hard_npz(v7_net, args.blunder_val, device=device)

    print(
        f"[V7-Train] 冻结盲测 p1_test: V6.1(BalAcc={base_test_h['balanced_acc']:.4f}, AUC={base_test_h['auc']:.4f}, MAE={base_test_h['mae']:.4f}) -> "
        f"V7.0(BalAcc={final_test_h['balanced_acc']:.4f}, AUC={final_test_h['auc']:.4f}, MAE={final_test_h['mae']:.4f})",
        flush=True,
    )
    print(f"[V7-Train] 终验 | macro_val: {base_macro_eval} -> {final_macro_eval}", flush=True)
    print(f"[V7-Train] 终验 | blunder_val: {base_blunder_eval} -> {final_blunder_eval}", flush=True)

    v7_net.save(args.out)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    summary = {
        "stage": "P2 V7.0-WDL-Macro (Human Master Advantage-Weighted 74ch + 4 Strategic Archetypes + Explicit WDL Phase Calibration)",
        "model_out": args.out,
        "base_model": args.base,
        "p1_74_dir": args.p1_74_dir,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "base_v6_1_macro_val": base_macro_eval,
        "final_v7_0_macro_val": final_macro_eval,
        "base_v6_1_blunder_val": base_blunder_eval,
        "final_v7_0_blunder_val": final_blunder_eval,
        "base_v6_1_p1_test_health": base_test_h,
        "final_v7_0_p1_val_health": final_val_h,
        "final_v7_0_p1_test_health": final_test_h,
        "history": history,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[V7-Train] 已保存 V7.0 模型至 {args.out} -> {args.report}", flush=True)


if __name__ == "__main__":
    main()
