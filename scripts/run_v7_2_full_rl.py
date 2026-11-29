"""方案 A 第二步（阶段：P3）— V7.2『真实中盘反事实分叉 + 全盘/战略混合 12 轮高模 Gumbel 联盟自博弈 + 余弦尾段轨迹 SWA』管线：
1. 以 `models/v7_1_74ch_wdl_rl.pt` 为热启动起点，在隔离工作目录 `models_v7_2_rl` 运行 12 轮跨代联盟 Gumbel MCTS 自博弈；
2. 均衡课程配比：25% 全盘开局 (ply 0) + 22% 真实人类/实盘高张力中盘分水岭 (每次重抽守恒暗池) + 28% 四大战略沙盒 + 15% 七轨微战区 + 10% 决胜残局；
3. 步内联合重锚：合并【反事实战术错题库 + 实证反事实分叉推演集 (`v7_2_counterfactual_forks_74ch.npz`, 3x) + 四大宏观对比母题】；
4. 跨代对手池注入 `V5.1 + V6.1 + V7.0 + V7.1` 四代强手，根除自博弈遗忘与循环克制；
5. 聚合余弦尾段健康轨迹快照执行 SWA 权重平均、BN 重标定及验证集门控下包含实证反事实 WDL 的轻量精修，产出 `models/v7_2_74ch_wdl_rl.pt`。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.encoder import ACTION_SPACE_SIZE, NUM_CHANNELS_V6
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
    os.path.abspath("models/v7_1_74ch_wdl_rl.pt"),
}


def build_v7_2_triple_anchor_npz(
    blunder_npz: str,
    cf_npz: str,
    out_npz: str,
    macro_groups: int = 800,
    seed: int = 202672,
) -> Dict[str, int]:
    """合并战术防恶手 + 实证反事实分叉推演 (3x) + 四大宏观对比样本为统一 74ch 重锚池（严格 ch35 == 0.0）。"""
    bp = load_blunder_policy_anchors(blunder_npz, in_channels=NUM_CHANNELS_V6)
    mb = build_macro_contrastive_tensors(n_groups=macro_groups, seed=seed)
    has_pol = mb["best_idx"] >= 0
    m_st = mb["states"][has_pol]
    m_mk = mb["masks"][has_pol]
    m_pi = mb["pi"][has_pol]

    parts_x = [bp["x"], m_st]
    parts_m = [bp["mask"], m_mk]
    parts_pi = [bp["pi"], m_pi]
    cf_cnt = 0

    if os.path.isfile(cf_npz):
        cf_loaded = load_blunder_policy_anchors(cf_npz, in_channels=NUM_CHANNELS_V6)
        cf_cnt = int(len(cf_loaded["x"]))
        if cf_cnt > 0:
            for _ in range(3):
                parts_x.append(cf_loaded["x"])
                parts_m.append(cf_loaded["mask"])
                parts_pi.append(cf_loaded["pi"])

    all_x = np.concatenate(parts_x, axis=0)
    all_m = np.concatenate(parts_m, axis=0)
    all_pi = np.concatenate(parts_pi, axis=0)
    assert float(np.abs(all_x[:, 35]).max()) == 0.0, "V7.2 RL 锚点池 ch35 != 0.0！"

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
        act_scores[i, :len(nz)] = (4.5 * np.log(np.maximum(all_pi[i, nz], 1e-8))).astype(np.float32)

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
        "blunder": int(len(bp["x"])),
        "macro": int(len(m_st)),
        "counterfactual_raw": cf_cnt,
        "counterfactual_3x": cf_cnt * 3,
    }


@torch.no_grad()
def recalibrate_bn_stats(model: JunqiNet, states_np: np.ndarray, device: str, max_samples: int = 6144) -> None:
    n = min(len(states_np), max_samples)
    idx = np.random.RandomState(202672).choice(len(states_np), size=n, replace=False)
    nn.Module.train(model, True)
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    bs = 256
    for s in range(0, n, bs):
        xb = torch.from_numpy(states_np[idx[s:s + bs]]).float().to(device)
        model(xb)
    model.eval()


def polish_post_swa_with_counterfactuals(
    swa_net: JunqiNet,
    anchor_net: JunqiNet,
    p1_74_dir: str,
    cf_npz: str,
    device: str,
) -> None:
    """SWA 后在验证集门控保护下执行轻量策略头 + 实证反事实 WDL 价值旁路精修（零触碰 test）。"""
    tr_sb = build_macro_contrastive_tensors(n_groups=640, seed=202675)
    p1_tr = load_p1_arrays(p1_74_dir, "train")
    p1_va = load_p1_arrays(p1_74_dir, "val")

    has_dpo = tr_sb["has_dpo"]
    sx_list = [tr_sb["states"][has_dpo]]
    sm_list = [tr_sb["masks"][has_dpo]]
    spi_list = [tr_sb["pi"][has_dpo]]

    tact_npz = "datasets/blunder_anchor_v6_merged_74ch/train.npz"
    if os.path.isfile(tact_npz):
        tp = load_blunder_policy_anchors(tact_npz, in_channels=NUM_CHANNELS_V6)
        if len(tp["x"]) > 0:
            sx_list.append(tp["x"])
            sm_list.append(tp["mask"])
            spi_list.append(tp["pi"])

    cf_vx = None
    cf_vwdl = None
    if os.path.isfile(cf_npz):
        cf_pol = load_blunder_policy_anchors(cf_npz, in_channels=NUM_CHANNELS_V6)
        if len(cf_pol["x"]) > 0:
            for _ in range(4):
                sx_list.append(cf_pol["x"])
                sm_list.append(cf_pol["mask"])
                spi_list.append(cf_pol["pi"])
        with np.load(cf_npz) as d:
            if "empirical_wdl" in d:
                cf_vx = d["states"].astype(np.float32)
                cf_vwdl = d["empirical_wdl"].astype(np.float32)

    sx = np.concatenate(sx_list, axis=0)
    sm = np.concatenate(sm_list, axis=0)
    spi = np.concatenate(spi_list, axis=0)

    # 1) 联合微调最后一层注意力/策略头（战术冲刺 + 反事实分叉 + 宏观母题三源对齐），锚定 anchor_net KL 防退化
    for name, p in swa_net.named_parameters():
        p.requires_grad = name.startswith(("attn_layers.1", "macro_policy_ctx", "pointer_policy_head", "policy_head"))
    opt_p = torch.optim.AdamW([p for p in swa_net.parameters() if p.requires_grad], lr=7.5e-5, weight_decay=1e-4)

    swa_net.eval()
    bs = 128
    for _ep_p in range(2):
        perm = np.random.permutation(len(sx))
        for s in range(0, len(sx), bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            xb = torch.from_numpy(sx[idx]).float().to(device)
            mb = torch.from_numpy(sm[idx]).bool().to(device)
            pib = torch.from_numpy(spi[idx]).float().to(device)

            opt_p.zero_grad(set_to_none=True)
            lg, _ = swa_net(xb, legal_mask=mb)
            log_p = F.log_softmax(lg, dim=-1)
            ce = -(pib * log_p).sum(dim=-1).mean()
            with torch.no_grad():
                alg, _ = anchor_net(xb, legal_mask=mb)
                ap = F.softmax(alg, dim=-1)
            kl = F.kl_div(log_p, ap, reduction="batchmean")
            loss = 0.72 * ce + 0.38 * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in swa_net.parameters() if p.requires_grad], 2.0)
            opt_p.step()

    # 2) 验证集单调非退化门控下的 Value 旁路校准（融合人类终局 + 反事实实证 WDL + 宏观沙盒 WDL）
    base_vh = evaluate_value_health(swa_net, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
    best_sc = float(base_vh.get("auc") or 0.0) * 1.6 + float(base_vh["balanced_acc"]) * 0.8 - float(base_vh["mae"])
    best_sd = copy.deepcopy(swa_net.state_dict())

    for name, p in swa_net.named_parameters():
        p.requires_grad = name.startswith(("macro_value_head", "card_value_head"))
    opt_v = torch.optim.AdamW([p for p in swa_net.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=2e-3)

    p1_hw = np.zeros((len(p1_tr["y"]), 3), dtype=np.float32)
    p1_hw[np.arange(len(p1_tr["y"])), p1_tr["y"].astype(np.int64)] = 1.0
    v_parts_x = [p1_tr["x"][:36000], tr_sb["states"], tr_sb["states"]]
    v_parts_w = [p1_hw[:36000], tr_sb["soft_wdl"], tr_sb["soft_wdl"]]
    if cf_vx is not None and cf_vwdl is not None and len(cf_vx) > 0:
        for _ in range(4):
            v_parts_x.append(cf_vx)
            v_parts_w.append(cf_vwdl)

    vx = np.concatenate(v_parts_x, axis=0)
    vw = np.concatenate(v_parts_w, axis=0)
    perm_v = np.random.permutation(len(vx))
    for s in range(0, min(len(vx), 46000), 256):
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
    if post_vh["collapse_warning"] or post_sc < best_sc - 0.002:
        swa_net.load_state_dict(best_sd)
    swa_net.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan A Step 2 — P3 V7.2 12-Epoch Counterfactual + Full-Board Gumbel RL")
    ap.add_argument("--base", default="models/v7_1_74ch_wdl_rl.pt")
    ap.add_argument("--work-dir", default="models_v7_2_rl")
    ap.add_argument("--out", default="models/v7_2_74ch_wdl_rl.pt")
    ap.add_argument("--report", default="reports/v7_2_74ch_wdl_rl_train.json")
    ap.add_argument("--cf-npz", default="datasets/v7_2_counterfactual_forks_74ch.npz")
    ap.add_argument("--midgame-jsonl", default="datasets/v7_2_real_midgame_forks.jsonl")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--games", type=int, default=36)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sims", type=int, default=48)
    ap.add_argument("--focal-sims", type=int, default=88)
    ap.add_argument("--seed", type=int, default=202672)
    ap.add_argument("--resume", action="store_true", help="从 work-dir 中已有 candidate_latest.pt 断点无缝续训至目标总轮数")
    args = ap.parse_args()

    if os.path.abspath(args.out) in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁覆盖受保护模型权重 {args.out}")

    if os.path.isfile(args.midgame_jsonl):
        os.environ["JUNQI_MIDGAME_STARTS_JSONL"] = os.path.abspath(args.midgame_jsonl)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed % (2 ** 31))

    anchor_npz = "datasets/v7_2_rl_triple_anchors_74ch.npz"
    anc_stats = build_v7_2_triple_anchor_npz(
        "datasets/blunder_anchor_v6_merged_74ch/train.npz",
        args.cf_npz,
        anchor_npz,
        macro_groups=800,
        seed=args.seed,
    )
    print(f"[V7.2-RL] 三源联合重锚池就绪: {anc_stats}", flush=True)

    os.makedirs(args.work_dir, exist_ok=True)
    ckpt_latest = os.path.join(args.work_dir, "candidate_latest.pt")
    done_epochs = 0
    if args.resume and os.path.isfile(ckpt_latest):
        ck_meta = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
        done_epochs = int(ck_meta.get("epoch", 0))
        miss_snap = os.path.join(args.work_dir, f"traj_ep{done_epochs:02d}.pt")
        if done_epochs > 0 and not os.path.isfile(miss_snap):
            JunqiNet.load_from_file(ckpt_latest, device="cpu").save(miss_snap)
            print(f"[V7.2-RL] 已从断点补全轨迹快照: {miss_snap}", flush=True)
        del ck_meta
        print(f"[V7.2-RL] 检测到断点续训: 已完成 {done_epochs}/{args.epochs} 轮", flush=True)
    else:
        for fn in os.listdir(args.work_dir):
            fp = os.path.join(args.work_dir, fn)
            if os.path.isfile(fp) and fn.endswith((".pt", ".pkl", ".jsonl", ".json")):
                os.remove(fp)

    pool_dir = os.path.join(args.work_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)
    for src_p, dst_fn in [
        ("models/v5_1_62ch_rl.pt", "pool_01_v5_1.pt"),
        ("models/v6_1_74ch_rl.pt", "pool_02_v6_1.pt"),
        ("models/v7_0_74ch_wdl_macro.pt", "pool_03_v7_0.pt"),
        ("models/v7_1_74ch_wdl_rl.pt", "pool_04_v7_1.pt"),
    ]:
        dst_p = os.path.join(pool_dir, dst_fn)
        if os.path.isfile(src_p) and not os.path.isfile(dst_p):
            shutil.copy2(src_p, dst_p)

    rem_epochs = max(0, int(args.epochs) - done_epochs)
    import math
    eff_lr = 4.0e-5
    if done_epochs > 0 and args.epochs > 1:
        cos_fac = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, done_epochs / float(args.epochs - 1))))
        eff_lr = 4.0e-5 * cos_fac

    # 25% 全盘开局 + 22% 真实中盘分水岭 + 28% 四大战略沙盒 + 15% 微战区 + 10% 决胜残局
    if rem_epochs > 0:
        net_last = run_training(
            epochs=rem_epochs,
            games_per_epoch=args.games,
            sims=args.sims,
            eval_games=0,
            ref_games=0,
            workers=args.workers,
            strategic_prob=0.28,
            micro_prob=0.15,
            curriculum_prob=0.10,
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
            opp_preset="diverse",
            buffer_save_every=3,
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
            rep_trip_limit=0.28,
            rep_consec_limit=0.18,
        )
    else:
        net_last = JunqiNet.load_from_file(ckpt_latest, device=device)

    snaps = sorted(
        os.path.join(args.work_dir, fn)
        for fn in os.listdir(args.work_dir)
        if fn.startswith("traj_ep") and fn.endswith(".pt")
    )
    use_snaps = snaps[-min(5, len(snaps)):] if snaps else []
    anchor_v7_1 = JunqiNet.load_from_file(args.base, device=device)
    anchor_v7_1.eval()

    if len(use_snaps) >= 2:
        print(f"[V7.2-RL] 执行余弦尾段轨迹 SWA 融合 ({len(use_snaps)} 个快照): {use_snaps}", flush=True)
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

    polish_post_swa_with_counterfactuals(swa_net, anchor_v7_1, "datasets/p1_v7_74ch", args.cf_npz, device=device)

    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh_test = evaluate_value_health(swa_net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    v_ok, v_detail = value_acceptance(vh_test)
    print(f"[V7.2-RL] p1_v7_74ch/test 价值健康度: {v_detail} (ok={v_ok})", flush=True)
    if not v_ok:
        raise RuntimeError(f"V7.2 冻结 test 价值健康度未过线: {v_detail}")

    from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=args.seed + 99)
    macro_eval = evaluate_macro_val_suite(swa_net, va_macro, device=device)
    blunder_eval = evaluate_hard_npz(swa_net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    print(f"[V7.2-RL] 终验 | macro_val={macro_eval} | blunder_val={blunder_eval}", flush=True)

    swa_net.save(args.out)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    rep = {
        "stage": "Plan A Step 2 — P3 V7.2-74ch-WDL-RL (12-Epoch Counterfactual + Full-Board Gumbel League RL + SWA)",
        "base_model": args.base,
        "out_model": args.out,
        "epochs": args.epochs,
        "games_per_epoch": args.games,
        "total_selfplay_games": args.epochs * args.games,
        "snapshots_averaged": use_snaps,
        "anchor_pool": anc_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "p1_v7_test_value_health": vh_test,
        "macro_val": macro_eval,
        "blunder_val": blunder_eval,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"[V7.2-RL] 已落盘 {args.out} -> {args.report} (总耗时 {rep['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
