"""第三步落地（阶段：P3）— V7.1 战略沙盒高模 Gumbel 自博弈强化学习 + 轨迹 SWA 融合管线：
1. 以 `models/v7_0_74ch_wdl_macro.pt` (`use_macro_wdl=True`, 74ch) 为起点，在隔离目录 `models_v7_1_rl` 运行多进程单卡集中推理 Gumbel MCTS 自博弈；
2. 42% 采样四大宏观战略沙盒（按官方实战规则 70 步无吃子判和 + 3 次长捉判负真实推演终局）+ 22% 微战区快战 + 16% 决胜残局 + 10% 中盘 + 10% 全盘开局；
3. 全程激活双向胜和动态效用 `compute_wdl_dynamic_contempt`（优势严拒兑光活工兵铁桶和，劣势主动持炸换军师求 70 步守和）与纯公共态 3-ply QSearch 叶校准；
4. 步内挂载【反事实战术错题 + 升级版四大宏观母题（含驻营炸师长、河口双捉、1明1暗工兵护火种、部分进营抢翻）】联合重锚池；
5. 汇总末段健康快照执行 SWA 权重平均与 BN 重标定，并完成 `p1_v7_74ch/val` 价值头校验，产出 `models/v7_1_74ch_wdl_rl.pt`（严禁覆盖任何历史模型）。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.encoder import NUM_CHANNELS_V6
from junqi.net import JunqiNet, card_counting_scalars, macro_wdl_scalars, state_scalars
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import load_blunder_policy_anchors, run_training, value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays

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
}


def build_combined_rl_anchor_npz(
    blunder_npz: str,
    out_npz: str,
    macro_groups: int = 900,
    seed: int = 20261130,
) -> Dict[str, int]:
    """构建供 `train_rl` 步内重锚使用的 74ch 战术防恶手 + 四大宏观正手联合锚点库（零暗子泄漏 ch35 == 0.0）。"""
    bp = load_blunder_policy_anchors(blunder_npz, in_channels=NUM_CHANNELS_V6)
    mb = build_macro_contrastive_tensors(n_groups=macro_groups, seed=seed)
    has_pol = mb["best_idx"] >= 0
    m_st = mb["states"][has_pol]
    m_mk = mb["masks"][has_pol]
    m_pi = mb["pi"][has_pol]

    # 将概率向量还原为紧凑 top-8 (indices, log-scores) 兼容 load_blunder_policy_anchors 格式
    all_x = np.concatenate([bp["x"], m_st, m_st], axis=0)
    all_m = np.concatenate([bp["mask"], m_mk, m_mk], axis=0)
    all_pi = np.concatenate([bp["pi"], m_pi, m_pi], axis=0)
    assert float(np.abs(all_x[:, 35]).max()) == 0.0, "RL 锚点池 ch35 != 0.0！"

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
        act_indices[i, :len(nz)] = nz
        # tau = 4.5 in load_blunder_policy_anchors => score = 4.5 * log(p) 精确还原目标概率分布！
        act_scores[i, :len(nz)] = (4.5 * np.log(np.maximum(all_pi[i, nz], 1e-8))).astype(np.float32)

    os.makedirs(os.path.dirname(out_npz) or ".", exist_ok=True)
    np.savez_compressed(
        out_npz,
        states=all_x.astype(np.float32),
        masks=all_m.astype(bool),
        teacher_act_indices=act_indices,
        teacher_act_scores=act_scores,
    )
    return {"total": int(n), "blunder": int(len(bp["x"])), "macro_2x": int(len(m_st) * 2)}


@torch.no_grad()
def recalibrate_bn_stats(model: JunqiNet, states_np: np.ndarray, device: str, max_samples: int = 6144) -> None:
    """在 SWA 权重平均后用真实 74ch 公共状态刷新 BatchNorm 均值/方差统计。"""
    n = min(len(states_np), max_samples)
    idx = np.random.RandomState(20261130).choice(len(states_np), size=n, replace=False)
    nn.Module.train(model, True)
    # 冻结无需重算或含 dropout 的价值旁路，仅刷新卷积主干与各头 BN
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    bs = 256
    for s in range(0, n, bs):
        xb = torch.from_numpy(states_np[idx[s:s + bs]]).float().to(device)
        model(xb)
    model.eval()


def polish_post_swa_macro_and_wdl(
    swa_net: JunqiNet,
    anchor_v7_0: JunqiNet,
    p1_74_dir: str,
    device: str,
) -> None:
    """在 SWA 自博弈融合后，使用升级后的真实对局形态宏观沙盒（含驻营炸师长、河口双捉、1明1暗工兵、部分进营抢翻）
    执行 1 轮轻量对比精修与三分类 WDL 护栏对齐（严禁触碰 test 集）。
    """
    tr_sb = build_macro_contrastive_tensors(n_groups=720, seed=20261201)
    p1_tr = load_p1_arrays(p1_74_dir, "train")
    p1_va = load_p1_arrays(p1_74_dir, "val")

    # 1) 轻量策略对比精修（仅微调策略头/指针头/macro_policy_ctx，不扰动主干）
    has_dpo = tr_sb["has_dpo"]
    sx = tr_sb["states"][has_dpo]
    sm = tr_sb["masks"][has_dpo]
    spi = tr_sb["pi"][has_dpo]
    sbi = tr_sb["best_idx"][has_dpo]
    sbm = tr_sb["blunder_mask"][has_dpo]

    for name, p in swa_net.named_parameters():
        p.requires_grad = name.startswith(("macro_policy_ctx", "pointer_policy_head", "policy_head"))
    opt_p = torch.optim.AdamW([p for p in swa_net.parameters() if p.requires_grad], lr=1.2e-4, weight_decay=1e-4)

    swa_net.eval()
    bs = 128
    for _ep in range(2):
        perm = np.random.permutation(len(sx))
        for s in range(0, len(sx), bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            xb = torch.from_numpy(sx[idx]).float().to(device)
            mb = torch.from_numpy(sm[idx]).bool().to(device)
            pib = torch.from_numpy(spi[idx]).float().to(device)
            bib = torch.from_numpy(sbi[idx]).long().to(device)
            bmb = torch.from_numpy(sbm[idx]).bool().to(device)

            opt_p.zero_grad(set_to_none=True)
            lg, _ = swa_net(xb, legal_mask=mb)
            log_p = F.log_softmax(lg, dim=-1)
            ce = -(pib * log_p).sum(dim=-1).mean()
            z_good = lg.gather(1, bib.unsqueeze(1)).squeeze(1)
            z_bad = torch.logsumexp(lg.masked_fill(~bmb, -1e9), dim=-1)
            dpo = F.softplus(-1.5 * (z_good - z_bad - 1.1)).mean()
            with torch.no_grad():
                alg, _ = anchor_v7_0(xb, legal_mask=mb)
                ap = F.softmax(alg, dim=-1)
            kl = F.kl_div(log_p, ap, reduction="batchmean")
            loss = ce + 0.65 * dpo + 0.35 * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in swa_net.parameters() if p.requires_grad], 2.0)
            opt_p.step()

    # 2) Value 头在 p1_val 上的单调非退化校验：若 SWA 后价值健康度不及重锚精修，则微调 macro_value_head / card_value_head
    base_vh = evaluate_value_health(swa_net, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
    best_sc = float(base_vh.get("auc") or 0.0) * 1.6 + float(base_vh["balanced_acc"]) * 0.8 - float(base_vh["mae"])
    best_sd = copy.deepcopy(swa_net.state_dict())

    for name, p in swa_net.named_parameters():
        p.requires_grad = name.startswith(("macro_value_head", "card_value_head"))
    opt_v = torch.optim.AdamW([p for p in swa_net.parameters() if p.requires_grad], lr=3.0e-4, weight_decay=2e-3)

    p1_hw = np.zeros((len(p1_tr["y"]), 3), dtype=np.float32)
    p1_hw[np.arange(len(p1_tr["y"])), p1_tr["y"].astype(np.int64)] = 1.0
    vx = np.concatenate([p1_tr["x"][:36000]] + [tr_sb["states"]] * 4, axis=0)
    vw = np.concatenate([p1_hw[:36000]] + [tr_sb["soft_wdl"]] * 4, axis=0)
    perm_v = np.random.permutation(len(vx))
    for s in range(0, min(len(vx), 48000), 256):
        iv = perm_v[s:s + 256]
        if len(iv) < 64:
            break
        xb_v = torch.from_numpy(vx[iv]).float().to(device)
        wb_v = torch.from_numpy(vw[iv]).float().to(device)
        opt_v.zero_grad(set_to_none=True)
        with torch.no_grad():
            feat_v = swa_net._extract_features(xb_v)
            bsc = swa_net.value_scalar(state_scalars(xb_v)) if swa_net.scalar_skip else 0.0
            sp_v = swa_net.value_head(feat_v)
        vl = sp_v + bsc + swa_net.card_value_head(card_counting_scalars(xb_v)) + swa_net.macro_value_head(macro_wdl_scalars(xb_v)) + swa_net.value_logit_adj
        lpr = F.log_softmax(vl, dim=-1)
        sm_w = 0.95 * wb_v + 0.05 / 3.0
        lv = -(sm_w * lpr).sum(dim=-1).mean()
        lv.backward()
        opt_v.step()

    swa_net.eval()
    post_vh = evaluate_value_health(swa_net, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
    post_sc = float(post_vh.get("auc") or 0.0) * 1.6 + float(post_vh["balanced_acc"]) * 0.8 - float(post_vh["mae"])
    if post_vh["collapse_warning"] or post_sc < best_sc - 0.003:
        swa_net.load_state_dict(best_sd)
    swa_net.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="P3 V7.1 Strategic Sandbox High-Sim Gumbel RL + SWA")
    ap.add_argument("--base", default="models/v7_0_74ch_wdl_macro.pt")
    ap.add_argument("--work-dir", default="models_v7_1_rl")
    ap.add_argument("--out", default="models/v7_1_74ch_wdl_rl.pt")
    ap.add_argument("--report", default="reports/v7_1_74ch_wdl_rl_train.json")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sims", type=int, default=48)
    ap.add_argument("--focal-sims", type=int, default=88)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    out_abs = os.path.abspath(args.out)
    if out_abs in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁覆盖受保护模型权重 {args.out}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed % (2 ** 31))

    anchor_npz = "datasets/v7_rl_policy_anchors_74ch.npz"
    print("[V7.1-RL] 构建 74ch 战术防恶手 + 四大宏观母题联合重锚池 ...", flush=True)
    anc_stats = build_combined_rl_anchor_npz(
        "datasets/blunder_anchor_v6_merged_74ch/train.npz", anchor_npz, macro_groups=900, seed=args.seed
    )
    print(f"[V7.1-RL] 联合重锚池就绪: {anc_stats}", flush=True)

    # 清理隔离工作目录旧快照并预注入跨代强手联盟池（v5_1 + v6_1）去近亲繁殖
    import shutil
    os.makedirs(args.work_dir, exist_ok=True)
    for fn in os.listdir(args.work_dir):
        fp = os.path.join(args.work_dir, fn)
        if os.path.isfile(fp) and (fn.endswith(".pt") or fn.endswith(".pkl") or fn.endswith(".jsonl") or fn.endswith(".json")):
            os.remove(fp)
    pool_dir = os.path.join(args.work_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)
    for src_p, dst_fn in [
        ("models/v5_1_62ch_rl.pt", "pool_01_v5_1.pt"),
        ("models/v6_1_74ch_rl.pt", "pool_02_v6_1_a.pt"),
        ("models/v6_1_74ch_rl.pt", "pool_03_v6_1_b.pt"),
    ]:
        if os.path.isfile(src_p):
            shutil.copy2(src_p, os.path.join(pool_dir, dst_fn))

    net_last = run_training(
        epochs=args.epochs,
        games_per_epoch=args.games,
        sims=args.sims,
        eval_games=0,
        ref_games=0,
        workers=args.workers,
        strategic_prob=0.42,
        micro_prob=0.22,
        curriculum_prob=0.16,
        midgame_prob=0.10,
        batch_size=128,
        lr=4.5e-5,
        lr_schedule="cosine",
        out_dir=args.work_dir,
        seed=args.seed,
        device=device,
        fresh=True,
        resign_enabled=False,
        reanchor_enabled=True,
        anchor_p1_ratio=0.55,
        pool_weights="adaptive",
        opp_preset="diverse",
        buffer_save_every=-1,
        base=args.base,
        mcts_batch_size=8,
        gpu_selfplay=True,
        policy_kl_weight=0.22,
        contempt=0.28,
        focal_sims=args.focal_sims,
        focal_prob=0.38,
        draw_policy_max_quiet=24,
        asym_prob=0.20,
        early_dead_draw=True,
        use_gumbel=True,
        blunder_anchor_npz=anchor_npz,
        blunder_policy_mix=0.30,
        tactical_leaf_qsearch=True,
        snapshot_every=1,
    )

    # SWA 聚合后半程健康轨迹快照
    snaps = sorted(
        os.path.join(args.work_dir, fn)
        for fn in os.listdir(args.work_dir)
        if fn.startswith("traj_ep") and fn.endswith(".pt")
    )
    use_snaps = snaps[-min(4, len(snaps)):] if snaps else []
    anchor_v7_0 = JunqiNet.load_from_file(args.base, device=device)
    anchor_v7_0.eval()

    if len(use_snaps) >= 2:
        print(f"[V7.1-RL] 执行轨迹 SWA 融合: {use_snaps}", flush=True)
        swa_net = JunqiNet.load_from_file(use_snaps[-1], device=device)
        avg_sd = copy.deepcopy(swa_net.state_dict())
        for k in avg_sd:
            if avg_sd[k].is_floating_point():
                avg_sd[k].zero_()
        for sp in use_snaps:
            m_i = JunqiNet.load_from_file(sp, device=device)
            sd_i = m_i.state_dict()
            for k in avg_sd:
                if avg_sd[k].is_floating_point():
                    avg_sd[k].add_(sd_i[k] / float(len(use_snaps)))
        swa_net.load_state_dict(avg_sd)
        p1_tr_x = load_p1_arrays("datasets/p1_v7_74ch", "train")["x"]
        recalibrate_bn_stats(swa_net, p1_tr_x, device=device)
    else:
        swa_net = net_last

    polish_post_swa_macro_and_wdl(swa_net, anchor_v7_0, "datasets/p1_v7_74ch", device=device)

    # 单次冻结 p1_v7_74ch/test 健康度门控验收
    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh_test = evaluate_value_health(swa_net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    v_ok, v_detail = value_acceptance(vh_test)
    print(f"[V7.1-RL] p1_v7_74ch/test 价值健康度: {v_detail} (ok={v_ok})", flush=True)
    if not v_ok:
        raise RuntimeError(f"V7.1 冻结 test 价值健康度未过线: {v_detail}")

    from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=args.seed + 99)
    macro_eval = evaluate_macro_val_suite(swa_net, va_macro, device=device)
    blunder_eval = evaluate_hard_npz(swa_net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    print(f"[V7.1-RL] 终验 | macro_val={macro_eval} | blunder_val={blunder_eval}", flush=True)

    swa_net.save(args.out)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    rep = {
        "stage": "P3 V7.1-74ch-WDL-RL (Strategic Sandbox 70-ply Gumbel MCTS + Bidirectional WDL Contempt + SWA)",
        "base_model": args.base,
        "out_model": args.out,
        "snapshots_averaged": use_snaps,
        "anchor_pool": anc_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "p1_v7_test_value_health": vh_test,
        "macro_val": macro_eval,
        "blunder_val": blunder_eval,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"[V7.1-RL] 已落盘 {args.out} -> {args.report} (总耗时 {rep['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
