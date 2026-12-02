"""第六十九批第 3 步（阶段：P3）— V7.4『零弱手六代精英联盟 + 全盘 70 步官方规则 + 先后手 50/50 全对称 + 12 轮高模 Gumbel 自博弈 + 零主干覆写纯轨迹 SWA』管线：
1. 根治前序自博弈三大数据瓶颈：
   - 启用 `opp_preset="elite_league"` (`mirror 35% + 六代冠军池 [V5.1..V7.3] 40% + C++ Finny-NNUE expert3 25%`)，0% random、0% greedy；
   - 启用 `official_rules=True`：全盘 (ply 0)、中盘分水岭、微战区与战略沙盒 100% 运行于官方 70 步无吃子判和 + 3 次长捉判负规则 (`ch26 = quiet/70.0` 全链路零偏移)；
   - 启用 `cand_seat` 先后手 50/50 严格轮换，根除候选网络在对阵 best/expert 时仅执先手 (seat 0) 的开局盲区；
2. 45% 全盘 25v25 开局 (ply 0) + 20% 真实人类中盘分水岭 + 20% 四大战略沙盒 + 10% 微战区 + 5% 决胜残局，跑满 12 轮 (`sims=56, focal_sims=104`)；
3. 严禁 SWA 后静态错题集覆写注意力主干：合成【纯尾段 5 快照 SWA (`swa_pure`)】与【`0.65 * swa_pure + 0.35 * V7.2` 轨迹汤 (`wise_soup`)】，经内部 12 局全盘 25v25 选拔赛与 `p1_v7_74ch/val` 验证门控择优落盘 `models/v7_4_74ch_wdl_rl.pt`。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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

from junqi.config import RuleConfig
from junqi.encoder import NUM_CHANNELS_V6
from junqi.net import JunqiNet, card_counting_scalars, macro_wdl_scalars, state_scalars
from junqi.selfplay import play_game
from junqi.state import deal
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
    os.path.abspath("models/v7_2_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_3_74ch_wdl_rl.pt"),
}


def build_v7_4_balanced_anchor_npz(
    blunder_npz: str,
    cf_npz: str,
    disagree_npz: str,
    out_npz: str,
    macro_groups: int = 800,
    seed: int = 202674,
) -> Dict[str, int]:
    """均衡步内防遗忘重锚池（仅占 RL Policy 批 22%，温和守护战术底线且不压制全盘 MCTS 探索，严格 ch35 == 0.0）。"""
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
    dis_cnt = 0

    if os.path.isfile(cf_npz):
        cf_loaded = load_blunder_policy_anchors(cf_npz, in_channels=NUM_CHANNELS_V6)
        cf_cnt = int(len(cf_loaded["x"]))
        if cf_cnt > 0:
            for _ in range(3):
                parts_x.append(cf_loaded["x"])
                parts_m.append(cf_loaded["mask"])
                parts_pi.append(cf_loaded["pi"])

    if os.path.isfile(disagree_npz):
        dis_loaded = load_blunder_policy_anchors(disagree_npz, in_channels=NUM_CHANNELS_V6)
        dis_cnt = int(len(dis_loaded["x"]))
        if dis_cnt > 0:
            parts_x.append(dis_loaded["x"])
            parts_m.append(dis_loaded["mask"])
            parts_pi.append(dis_loaded["pi"])

    all_x = np.concatenate(parts_x, axis=0)
    all_m = np.concatenate(parts_m, axis=0)
    all_pi = np.concatenate(parts_pi, axis=0)
    assert float(np.abs(all_x[:, 35]).max()) == 0.0, "V7.4 RL 锚点池 ch35 != 0.0！"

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
        "counterfactual_3x": cf_cnt * 3,
        "disagree_1x": dis_cnt,
    }


@torch.no_grad()
def recalibrate_bn_stats(model: JunqiNet, states_np: np.ndarray, device: str, max_samples: int = 6144) -> None:
    n = min(len(states_np), max_samples)
    idx = np.random.RandomState(202674).choice(len(states_np), size=n, replace=False)
    nn.Module.train(model, True)
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    bs = 256
    for s in range(0, n, bs):
        xb = torch.from_numpy(states_np[idx[s:s + bs]]).float().to(device)
        model(xb)
    model.eval()


def calibrate_value_bypass_only(
    model: JunqiNet,
    p1_74_dir: str,
    cf_npz: str,
    device: str,
) -> None:
    """100% 冻结卷积/注意力主干与全部策略头，仅在验证集单调非退化门控下微调宏观/记牌 Value 旁路。"""
    tr_sb = build_macro_contrastive_tensors(n_groups=520, seed=202678)
    p1_tr = load_p1_arrays(p1_74_dir, "train")
    p1_va = load_p1_arrays(p1_74_dir, "val")

    base_vh = evaluate_value_health(model, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
    best_sc = float(base_vh.get("auc") or 0.0) * 1.6 + float(base_vh["balanced_acc"]) * 0.8 - float(base_vh["mae"])
    best_sd = copy.deepcopy(model.state_dict())

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(("macro_value_head", "card_value_head"))
    opt_v = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.8e-4, weight_decay=2e-3)

    p1_hw = np.zeros((len(p1_tr["y"]), 3), dtype=np.float32)
    p1_hw[np.arange(len(p1_tr["y"])), p1_tr["y"].astype(np.int64)] = 1.0
    v_parts_x = [p1_tr["x"][:36000], tr_sb["states"]]
    v_parts_w = [p1_hw[:36000], tr_sb["soft_wdl"]]
    if os.path.isfile(cf_npz):
        with np.load(cf_npz) as d:
            if "empirical_wdl" in d:
                cf_vx = d["states"].astype(np.float32)
                cf_vw = d["empirical_wdl"].astype(np.float32)
                for _ in range(3):
                    v_parts_x.append(cf_vx)
                    v_parts_w.append(cf_vw)

    vx = np.concatenate(v_parts_x, axis=0)
    vw = np.concatenate(v_parts_w, axis=0)
    model.eval()
    perm_v = np.random.permutation(len(vx))
    for s in range(0, min(len(vx), 40000), 256):
        iv = perm_v[s:s + 256]
        if len(iv) < 64:
            break
        xb_v = torch.from_numpy(vx[iv]).float().to(device)
        wb_v = torch.from_numpy(vw[iv]).float().to(device)
        opt_v.zero_grad(set_to_none=True)
        with torch.no_grad():
            feat_v = model._extract_features(xb_v)
            bsc = model.value_scalar(state_scalars(xb_v)) if model.scalar_skip else 0.0
            sp_v = model.value_head(feat_v)
        vl = sp_v + bsc + model.card_value_head(card_counting_scalars(xb_v)) + model.macro_value_head(macro_wdl_scalars(xb_v)) + model.value_logit_adj
        lpr = F.log_softmax(vl, dim=-1)
        sm_w = 0.95 * wb_v + 0.05 / 3.0
        lv = -(sm_w * lpr).sum(dim=-1).mean()
        lv.backward()
        opt_v.step()

    model.eval()
    post_vh = evaluate_value_health(model, p1_va["x"], p1_va["y"], p1_va["v"], device=device)
    post_sc = float(post_vh.get("auc") or 0.0) * 1.6 + float(post_vh["balanced_acc"]) * 0.8 - float(post_vh["mae"])
    if post_vh["collapse_warning"] or post_sc < best_sc:
        model.load_state_dict(best_sd)
    model.eval()


def _mini_fullboard_select(cand_a_pt: str, cand_b_pt: str, device: str, seed: int = 202699) -> float:
    """内部选拔赛（独立种子 202699，与终验门控 202673 零重叠）：12 局 ply 0 全盘 25v25 Gumbel-28 对决。"""
    cfg = RuleConfig()
    wins_a = draws = losses_a = 0
    for b_idx in range(6):
        base_st = deal(random.Random(seed + b_idx * 131), cfg)
        for leg in (0, 1):
            mp0, mp1 = (cand_a_pt, cand_b_pt) if leg == 0 else (cand_b_pt, cand_a_pt)
            rec = play_game(
                "gumbel_mcts_28",
                "gumbel_mcts_28",
                seed=seed + b_idx * 131 + leg,
                cfg=cfg,
                model_path0=mp0,
                model_path1=mp1,
                init_state=base_st.copy(),
                device=device,
            )
            w = rec.get("winner")
            a_seat = 0 if leg == 0 else 1
            if w is None or w == -1:
                draws += 1
            elif w == a_seat:
                wins_a += 1
            else:
                losses_a += 1
    return (wins_a + 0.5 * draws) / 12.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 69 Step 3 — P3 V7.4 12-Epoch Elite-League Official-70-Ply Full-Board RL")
    ap.add_argument("--base", default="models/v7_2_74ch_wdl_rl.pt")
    ap.add_argument("--work-dir", default="models_v7_4_rl")
    ap.add_argument("--out", default="models/v7_4_74ch_wdl_rl.pt")
    ap.add_argument("--report", default="reports/v7_4_74ch_wdl_rl_train.json")
    ap.add_argument("--cf-npz", default="datasets/v7_2_counterfactual_forks_74ch.npz")
    ap.add_argument("--disagree-npz", default="datasets/v7_3_fullboard_sprint_anchors_74ch.npz")
    ap.add_argument("--midgame-jsonl", default="datasets/v7_2_real_midgame_forks.jsonl")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sims", type=int, default=56)
    ap.add_argument("--focal-sims", type=int, default=104)
    ap.add_argument("--seed", type=int, default=202674)
    ap.add_argument("--resume", action="store_true")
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

    anchor_npz = "datasets/v7_4_rl_balanced_anchors_74ch.npz"
    anc_stats = build_v7_4_balanced_anchor_npz(
        "datasets/blunder_anchor_v6_merged_74ch/train.npz",
        args.cf_npz,
        args.disagree_npz,
        anchor_npz,
        macro_groups=800,
        seed=args.seed,
    )
    print(f"[V7.4-RL] 均衡防遗忘重锚池就绪: {anc_stats}", flush=True)

    os.makedirs(args.work_dir, exist_ok=True)
    ckpt_latest = os.path.join(args.work_dir, "candidate_latest.pt")
    done_epochs = 0
    if args.resume and os.path.isfile(ckpt_latest):
        ck_meta = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
        done_epochs = int(ck_meta.get("epoch", 0))
        miss_snap = os.path.join(args.work_dir, f"traj_ep{done_epochs:02d}.pt")
        if done_epochs > 0 and not os.path.isfile(miss_snap):
            JunqiNet.load_from_file(ckpt_latest, device="cpu").save(miss_snap)
        del ck_meta
        print(f"[V7.4-RL] 检测到断点续训: 已完成 {done_epochs}/{args.epochs} 轮", flush=True)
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
        ("models/v7_2_74ch_wdl_rl.pt", "pool_05_v7_2.pt"),
        ("models/v7_3_74ch_wdl_rl.pt", "pool_06_v7_3.pt"),
    ]:
        dst_p = os.path.join(pool_dir, dst_fn)
        if os.path.isfile(src_p) and not os.path.isfile(dst_p):
            shutil.copy2(src_p, dst_p)

    rem_epochs = max(0, int(args.epochs) - done_epochs)
    eff_lr = 3.0e-5
    if done_epochs > 0 and args.epochs > 1:
        cos_fac = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, done_epochs / float(args.epochs - 1))))
        eff_lr = 3.0e-5 * cos_fac

    # 45% 全盘开局 (ply 0) + 20% 真实中盘分水岭 + 20% 四大战略沙盒 + 10% 微战区 + 5% 决胜残局
    if rem_epochs > 0:
        net_last = run_training(
            epochs=rem_epochs,
            games_per_epoch=args.games,
            sims=args.sims,
            eval_games=0,
            ref_games=0,
            workers=args.workers,
            strategic_prob=0.20,
            micro_prob=0.10,
            curriculum_prob=0.05,
            midgame_prob=0.20,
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
            opp_preset="elite_league",
            buffer_save_every=3,
            base=args.base,
            mcts_batch_size=8,
            gpu_selfplay=True,
            policy_kl_weight=0.25,
            contempt=0.28,
            focal_sims=args.focal_sims,
            focal_prob=0.40,
            draw_policy_max_quiet=22,
            asym_prob=0.18,
            early_dead_draw=True,
            use_gumbel=True,
            blunder_anchor_npz=anchor_npz,
            blunder_policy_mix=0.22,
            tactical_leaf_qsearch=True,
            snapshot_every=1,
            rep_trip_limit=0.30,
            rep_consec_limit=0.20,
            official_rules=True,
            elite_expert=True,
        )
    else:
        net_last = JunqiNet.load_from_file(ckpt_latest, device=device)

    snaps = sorted(
        os.path.join(args.work_dir, fn)
        for fn in os.listdir(args.work_dir)
        if fn.startswith("traj_ep") and fn.endswith(".pt")
    )
    use_snaps = snaps[-min(5, len(snaps)):] if snaps else []
    anchor_v7_2 = JunqiNet.load_from_file(args.base, device=device)
    anchor_v7_2.eval()
    p1_tr_x = load_p1_arrays("datasets/p1_v7_74ch", "train")["x"]

    if len(use_snaps) >= 2:
        print(f"[V7.4-RL] 执行零主干覆写纯余弦尾段 SWA ({len(use_snaps)} 个快照): {use_snaps}", flush=True)
        swa_pure = JunqiNet.load_from_file(use_snaps[-1], device=device)
        avg_sd = copy.deepcopy(swa_pure.state_dict())
        for k in avg_sd:
            if avg_sd[k].is_floating_point():
                avg_sd[k].zero_()
        for sp in use_snaps:
            m_i = JunqiNet.load_from_file(sp, device=device)
            sd_i = m_i.state_dict()
            for k in avg_sd:
                if avg_sd[k].is_floating_point():
                    avg_sd[k].add_(sd_i[k] / float(len(use_snaps)))
        swa_pure.load_state_dict(avg_sd)
        recalibrate_bn_stats(swa_pure, p1_tr_x, device=device)
    else:
        swa_pure = net_last

    calibrate_value_bypass_only(swa_pure, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    pure_pt = os.path.join(args.work_dir, "_cand_swa_pure.pt")
    swa_pure.save(pure_pt)

    # 同步构造 WiSE-FT 轨迹汤 (0.65 * swa_pure + 0.35 * V7.2) 并在内部 12 局全盘 25v25 选拔赛择优
    wise_net = JunqiNet.load_from_file(pure_pt, device=device)
    sd_w = copy.deepcopy(swa_pure.state_dict())
    sd_b = anchor_v7_2.state_dict()
    for k in sd_w:
        if sd_w[k].is_floating_point():
            sd_w[k] = 0.65 * sd_w[k] + 0.35 * sd_b[k]
    wise_net.load_state_dict(sd_w)
    recalibrate_bn_stats(wise_net, p1_tr_x, device=device)
    wise_pt = os.path.join(args.work_dir, "_cand_wise_soup.pt")
    wise_net.save(wise_pt)

    pure_vs_wise = _mini_fullboard_select(pure_pt, wise_pt, device=device, seed=202699)
    chosen_variant = "swa_pure" if pure_vs_wise >= 0.50 else "wise_soup_65_35"
    final_net = swa_pure if pure_vs_wise >= 0.50 else wise_net
    print(f"[V7.4-RL] 内部 12 局全盘选拔赛 swa_pure 得分率={pure_vs_wise:.4f} -> 择优采用 {chosen_variant}", flush=True)

    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh_test = evaluate_value_health(final_net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    v_ok, v_detail = value_acceptance(vh_test)
    print(f"[V7.4-RL] p1_v7_74ch/test 价值健康度: {v_detail} (ok={v_ok})", flush=True)
    if not v_ok:
        raise RuntimeError(f"V7.4 冻结 test 价值健康度未过线: {v_detail}")

    from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=args.seed + 99)
    macro_eval = evaluate_macro_val_suite(final_net, va_macro, device=device)
    blunder_eval = evaluate_hard_npz(final_net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    print(f"[V7.4-RL] 终验 | macro_val={macro_eval} | blunder_val={blunder_eval}", flush=True)

    final_net.save(args.out)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    rep = {
        "stage": "Batch 69 Step 3 — P3 V7.4-74ch-WDL-RL (12-Epoch Elite-League Official-70-Ply Symmetric Full-Board RL)",
        "base_model": args.base,
        "out_model": args.out,
        "chosen_variant": chosen_variant,
        "internal_12g_pure_vs_wise_score": round(pure_vs_wise, 4),
        "epochs": args.epochs,
        "games_per_epoch": args.games,
        "sims": args.sims,
        "focal_sims": args.focal_sims,
        "opp_preset": "elite_league",
        "official_rules_70ply": True,
        "seat_symmetry_50_50": True,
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
    print(f"[V7.4-RL] 已落盘 {args.out} -> {args.report} (总耗时 {rep['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
