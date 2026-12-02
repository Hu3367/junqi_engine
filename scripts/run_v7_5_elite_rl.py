"""第七十三批第 3 步（阶段：P3）— V7.5『八代冠军精英联盟 + Batch 71/72/73 C++/NNUE v8 强陪练 + 高模 64/120 全盘官方规则对称自博弈 + 温控防过尖重锚 + 零主干覆写纯轨迹 SWA / 1,472 局超级模型汤择优』管线：
1. 从现役 1,088 局三冠王模型汤 `models/v7_4_soup_74ch_wdl_rl.pt` 起跳；
2. 升级至八代冠军对手池 `[V5.1, V6.1, V7.0, V7.1, V7.2, V7.3, V7.4, V7.4_Soup]` + Batch 71/72/73 `expert3_nnue40(nnue_v8_mb)`；
3. 挂载全新零泄漏 `V7.4_Soup` 高分歧错题池（`datasets/v7_5_disagreement_anchors_74ch.npz`），并将重锚对数温度由 `4.5` 柔化至 `3.4` 以防 0-ply 低熵尖峰；
4. 跑满 12 轮 × 32 局 = 384 局高模拟（`sims=64, focal_sims=120`）全盘主导官方 70 步对称自博弈；
5. 零主干静态覆写合成【纯尾段 5 快照 SWA (`swa_pure`)】与【`0.60 * swa_pure + 0.40 * V7.4_Soup` 超级轨迹汤 (`wise_soup_60_40`，累计融合 `1,472` 局)】，经独立 12 局 `ply 0` 全盘选拔赛择优落盘 `models/v7_5_74ch_wdl_rl.pt`。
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.encoder import NUM_CHANNELS_V6
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import load_blunder_policy_anchors, run_training, value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.run_v7_4_elite_rl import (
    _mini_fullboard_select,
    calibrate_value_bypass_only,
    recalibrate_bn_stats,
)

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
    os.path.abspath("models/v7_4_74ch_wdl_rl.pt"),
    os.path.abspath("models/v7_4_soup_74ch_wdl_rl.pt"),
}


def build_v7_5_balanced_anchor_npz(
    blunder_npz: str,
    cf_npz: str,
    disagree_v73_npz: str,
    disagree_v75_npz: str,
    out_npz: str,
    macro_groups: int = 800,
    seed: int = 202675,
) -> Dict[str, int]:
    """温控防过尖重锚池（对数温度 3.4 替代 4.5，保护战术底线同时抑制 0-ply 低熵尖峰，严格 ch35 == 0.0）。"""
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
    d73_cnt = 0
    d75_cnt = 0

    if os.path.isfile(cf_npz):
        cf_loaded = load_blunder_policy_anchors(cf_npz, in_channels=NUM_CHANNELS_V6)
        cf_cnt = int(len(cf_loaded["x"]))
        if cf_cnt > 0:
            for _ in range(3):
                parts_x.append(cf_loaded["x"])
                parts_m.append(cf_loaded["mask"])
                parts_pi.append(cf_loaded["pi"])

    if os.path.isfile(disagree_v73_npz):
        d_loaded = load_blunder_policy_anchors(disagree_v73_npz, in_channels=NUM_CHANNELS_V6)
        d73_cnt = int(len(d_loaded["x"]))
        if d73_cnt > 0:
            parts_x.append(d_loaded["x"])
            parts_m.append(d_loaded["mask"])
            parts_pi.append(d_loaded["pi"])

    if os.path.isfile(disagree_v75_npz):
        d5_loaded = load_blunder_policy_anchors(disagree_v75_npz, in_channels=NUM_CHANNELS_V6)
        d75_cnt = int(len(d5_loaded["x"]))
        if d75_cnt > 0:
            for _ in range(2):
                parts_x.append(d5_loaded["x"])
                parts_m.append(d5_loaded["mask"])
                parts_pi.append(d5_loaded["pi"])

    all_x = np.concatenate(parts_x, axis=0)
    all_m = np.concatenate(parts_m, axis=0)
    all_pi = np.concatenate(parts_pi, axis=0)
    assert float(np.abs(all_x[:, 35]).max()) == 0.0, "V7.5 RL 锚点池 ch35 != 0.0！"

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
        act_indices[i, : len(nz)] = nz
        # 柔化温度系数 3.4（较旧 4.5 防止过度压低策略熵导致 0-ply 尖峰）
        act_scores[i, : len(nz)] = (3.4 * np.log(np.maximum(all_pi[i, nz], 1e-8))).astype(np.float32)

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
        "disagree_v73_1x": d73_cnt,
        "disagree_v75_2x": d75_cnt * 2,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 73 Step 3 — P3 V7.5 12-Epoch Elite-League 64/120 Full-Board RL")
    ap.add_argument("--base", default="models/v7_4_soup_74ch_wdl_rl.pt")
    ap.add_argument("--work-dir", default="models_v7_5_rl")
    ap.add_argument("--out", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--report", default="reports/v7_5_74ch_wdl_rl_train.json")
    ap.add_argument("--cf-npz", default="datasets/v7_2_counterfactual_forks_74ch.npz")
    ap.add_argument("--disagree-v73-npz", default="datasets/v7_3_fullboard_sprint_anchors_74ch.npz")
    ap.add_argument("--disagree-v75-npz", default="datasets/v7_5_disagreement_anchors_74ch.npz")
    ap.add_argument("--midgame-jsonl", default="datasets/v7_2_real_midgame_forks.jsonl")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--focal-sims", type=int, default=120)
    ap.add_argument("--seed", type=int, default=202675)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if os.path.abspath(args.out) in PROTECTED_MODELS:
        raise RuntimeError(f"安全拦截：严禁覆盖受保护模型权重 {args.out}")

    assert ensure_default_nnue_loaded(), "Failed to load default NNUE v8"
    if os.path.isfile(args.midgame_jsonl):
        os.environ["JUNQI_MIDGAME_STARTS_JSONL"] = os.path.abspath(args.midgame_jsonl)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed % (2 ** 31))

    anchor_npz = "datasets/v7_5_rl_balanced_anchors_74ch.npz"
    anc_stats = build_v7_5_balanced_anchor_npz(
        "datasets/blunder_anchor_v6_merged_74ch/train.npz",
        args.cf_npz,
        args.disagree_v73_npz,
        args.disagree_v75_npz,
        anchor_npz,
        macro_groups=800,
        seed=args.seed,
    )
    print(f"[V7.5-RL] 温控均衡防遗忘重锚池就绪: {anc_stats}", flush=True)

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
        print(f"[V7.5-RL] 检测到断点续训: 已完成 {done_epochs}/{args.epochs} 轮", flush=True)
    else:
        for fn in os.listdir(args.work_dir):
            fp = os.path.join(args.work_dir, fn)
            if os.path.isfile(fp) and fn.endswith((".pt", ".pkl", ".jsonl", ".json")):
                os.remove(fp)

    # 八代冠军精英池 [V5.1 .. V7.4_Soup]
    pool_dir = os.path.join(args.work_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)
    for src_p, dst_fn in [
        ("models/v5_1_62ch_rl.pt", "pool_01_v5_1.pt"),
        ("models/v6_1_74ch_rl.pt", "pool_02_v6_1.pt"),
        ("models/v7_0_74ch_wdl_macro.pt", "pool_03_v7_0.pt"),
        ("models/v7_1_74ch_wdl_rl.pt", "pool_04_v7_1.pt"),
        ("models/v7_2_74ch_wdl_rl.pt", "pool_05_v7_2.pt"),
        ("models/v7_3_74ch_wdl_rl.pt", "pool_06_v7_3.pt"),
        ("models/v7_4_74ch_wdl_rl.pt", "pool_07_v7_4.pt"),
        ("models/v7_4_soup_74ch_wdl_rl.pt", "pool_08_v7_4_soup.pt"),
    ]:
        dst_p = os.path.join(pool_dir, dst_fn)
        if os.path.isfile(src_p) and not os.path.isfile(dst_p):
            shutil.copy2(src_p, dst_p)

    rem_epochs = max(0, int(args.epochs) - done_epochs)
    base_lr = 2.5e-5
    eff_lr = base_lr
    if done_epochs > 0 and args.epochs > 1:
        cos_fac = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, done_epochs / float(args.epochs - 1))))
        eff_lr = base_lr * cos_fac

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
            policy_kl_weight=0.28,
            contempt=0.26,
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
    anchor_base = JunqiNet.load_from_file(args.base, device=device)
    anchor_base.eval()
    p1_tr_x = load_p1_arrays("datasets/p1_v7_74ch", "train")["x"]

    if len(use_snaps) >= 2:
        print(f"[V7.5-RL] 执行零主干覆写纯余弦尾段 SWA ({len(use_snaps)} 个快照，保留多阶段平均 BN 统计量): {use_snaps}", flush=True)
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
    else:
        swa_pure = net_last

    calibrate_value_bypass_only(swa_pure, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    pure_pt = os.path.join(args.work_dir, "_cand_swa_pure.pt")
    swa_pure.save(pure_pt)

    # 构造 1,472 局超级轨迹汤（主干/策略 0.55*swa + 0.45*V7.4_Soup，价值头 0.40/0.60，保留同盆地平均 BN 统计量）
    wise_net = JunqiNet.load_from_file(pure_pt, device=device)
    sd_w = copy.deepcopy(swa_pure.state_dict())
    sd_b = anchor_base.state_dict()
    for k in sd_w:
        if sd_w[k].is_floating_point():
            if any(k.startswith(pfx) for pfx in ("value_", "card_value_", "macro_value_")):
                sd_w[k] = 0.40 * sd_w[k] + 0.60 * sd_b[k]
            else:
                sd_w[k] = 0.55 * sd_w[k] + 0.45 * sd_b[k]
    wise_net.load_state_dict(sd_w)
    calibrate_value_bypass_only(wise_net, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    wise_pt = os.path.join(args.work_dir, "_cand_wise_soup.pt")
    wise_net.save(wise_pt)

    pure_vs_wise = _mini_fullboard_select(pure_pt, wise_pt, device=device, seed=202699)
    chosen_variant = "swa_pure_avgbn" if pure_vs_wise >= 0.50 else "wise_soup_55_45_avgbn"
    final_net = swa_pure if pure_vs_wise >= 0.50 else wise_net
    print(f"[V7.5-RL] 内部 12 局全盘选拔赛 swa_pure 得分率={pure_vs_wise:.4f} -> 择优采用 {chosen_variant}", flush=True)

    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh_test = evaluate_value_health(final_net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    v_ok, v_detail = value_acceptance(vh_test)
    print(f"[V7.5-RL] p1_v7_74ch/test 价值健康度: {v_detail} (ok={v_ok})", flush=True)
    if not v_ok:
        raise RuntimeError(f"V7.5 冻结 test 价值健康度未过线: {v_detail}")

    from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=args.seed + 99)
    macro_eval = evaluate_macro_val_suite(final_net, va_macro, device=device)
    blunder_eval = evaluate_hard_npz(final_net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    print(f"[V7.5-RL] 终验 | macro_val={macro_eval} | blunder_val={blunder_eval}", flush=True)

    final_net.save(args.out)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    rep = {
        "stage": "Batch 73 Step 3 — P3 V7.5-74ch-WDL-RL (12-Epoch 8-Gen Elite-League 64/120 Official-70-Ply RL)",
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
    print(f"[V7.5-RL] 已落盘 {args.out} -> {args.report} (总耗时 {rep['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
