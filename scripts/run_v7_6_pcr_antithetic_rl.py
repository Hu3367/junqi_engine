"""第七十五批（阶段：P3）— V7.6『真对称 Playout Cap Randomization (12/112) + 240 副同初始暗阵镜像双局
+ 开中局受控主动分叉探索 + 多档 Contempt (0.0/0.18/0.36) + MCTS 零和步距速胜微调 + 九代精英联盟』自博弈管线：
1. 从现役默认主力 `models/v7_5_74ch_wdl_rl.pt` 热启动（严禁覆盖任何受保护权重）；
2. 构建九代冠军对手池 `[V5.1 .. V7.5]` + Batch 71/72/73 `expert3_nnue40(nnue_v8_mb)`；
3. 跑满 10 轮 × 48 局 = 480 局（240 副同初始暗阵镜像双局，12 Workers 并发，`mcts_batch_size=16`）；
4. 保留同盆地余弦尾段平均 BN 统计量（杜绝纯 `p1_train` 重刷 BN 的中残局退化），合成
   `swa_pure_avgbn` 与 `wise_soup_55_45_avgbn`（累计融合 1,952 局），经 12 局全盘选拔择优落盘 `models/v7_6_74ch_wdl_rl.pt`。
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

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.train_rl import run_training, value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.run_v7_4_elite_rl import (
    _mini_fullboard_select,
    calibrate_value_bypass_only,
)
from scripts.run_v7_5_elite_rl import build_v7_5_balanced_anchor_npz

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
    os.path.abspath("models/v7_5_74ch_wdl_rl.pt"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 75 — P3 V7.6 True-PCR + Antithetic + Multi-Contempt + Branching RL")
    ap.add_argument("--base", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--work-dir", default="models_v7_6_rl")
    ap.add_argument("--out", default="models/v7_6_74ch_wdl_rl.pt")
    ap.add_argument("--report", default="reports/v7_6_74ch_wdl_rl_train.json")
    ap.add_argument("--cf-npz", default="datasets/v7_2_counterfactual_forks_74ch.npz")
    ap.add_argument("--disagree-v73-npz", default="datasets/v7_3_fullboard_sprint_anchors_74ch.npz")
    ap.add_argument("--disagree-v75-npz", default="datasets/v7_5_disagreement_anchors_74ch.npz")
    ap.add_argument("--midgame-jsonl", default="datasets/v7_2_real_midgame_forks.jsonl")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fast-sims", type=int, default=24)
    ap.add_argument("--focal-sims", type=int, default=120)
    ap.add_argument("--focal-prob", type=float, default=0.18)
    ap.add_argument("--branch-prob", type=float, default=0.08)
    ap.add_argument("--speed-tiebreak", type=float, default=0.004)
    ap.add_argument("--seed", type=int, default=2026762)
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
    if not os.path.isfile(anchor_npz):
        anc_stats = build_v7_5_balanced_anchor_npz(
            "datasets/blunder_anchor_v6_merged_74ch/train.npz",
            args.cf_npz,
            args.disagree_v73_npz,
            args.disagree_v75_npz,
            anchor_npz,
            macro_groups=800,
            seed=args.seed,
        )
    else:
        with np.load(anchor_npz) as d:
            assert float(np.abs(d["states"][:, 35]).max()) == 0.0, "锚点池 ch35 != 0"
            anc_stats = {"total": int(len(d["states"])), "reused_verified_v7_5_anchors": True}
    print(f"[V7.6-RL] 零泄漏重锚池就绪: {anc_stats}", flush=True)

    os.makedirs(args.work_dir, exist_ok=True)
    ckpt_latest = os.path.join(args.work_dir, "candidate_latest.pt")
    done_epochs = 0
    if args.resume and os.path.isfile(ckpt_latest):
        ck_meta = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
        done_epochs = int(ck_meta.get("epoch", 0))
        del ck_meta
        print(f"[V7.6-RL] 断点续训: 已完成 {done_epochs}/{args.epochs} 轮", flush=True)
    else:
        for fn in os.listdir(args.work_dir):
            fp = os.path.join(args.work_dir, fn)
            if os.path.isfile(fp) and fn.endswith((".pt", ".pkl", ".jsonl", ".json")):
                os.remove(fp)

    # 九代冠军精英池 [V5.1 .. V7.5]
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
        ("models/v7_5_74ch_wdl_rl.pt", "pool_09_v7_5.pt"),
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

    mc_levels = (0.0, 0.18, 0.36)
    if rem_epochs > 0:
        net_last = run_training(
            epochs=rem_epochs,
            games_per_epoch=args.games,
            sims=64,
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
            buffer_save_every=4,
            base=args.base,
            mcts_batch_size=16,
            gpu_selfplay=True,
            policy_kl_weight=0.28,
            contempt=0.24,
            focal_sims=args.focal_sims,
            focal_prob=args.focal_prob,
            draw_policy_max_quiet=22,
            asym_prob=0.15,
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
            fast_sims=args.fast_sims,
            paired_antithetic=True,
            explore_branch_prob=args.branch_prob,
            explore_branch_max_ply=28,
            multi_contempt_levels=mc_levels,
            speed_tiebreak=args.speed_tiebreak,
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

    # 严格保留同盆地尾段平均 BN 统计量（Batch 73 实证：避免用 p1_train 单分布重刷 BN 导致中残局偏移）
    if len(use_snaps) >= 2:
        print(f"[V7.6-RL] 合成余弦尾段 Avg-BN SWA ({len(use_snaps)} 快照): {use_snaps}", flush=True)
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
    pure_pt = os.path.join(args.work_dir, "_cand_swa_pure_avgbn.pt")
    swa_pure.save(pure_pt)

    # 1,952 局累计轨迹汤（主干/策略 0.55*swa + 0.45*V7.5，价值头 0.40/0.60，保留同盆地平均 BN）
    wise_net = JunqiNet.load_from_file(pure_pt, device=device)
    sd_w = copy.deepcopy(swa_pure.state_dict())
    sd_b = anchor_base.state_dict()
    for k in sd_w:
        if k in sd_b and sd_w[k].is_floating_point() and sd_w[k].shape == sd_b[k].shape:
            if any(k.startswith(pfx) for pfx in ("value_", "card_value_", "macro_value_")):
                sd_w[k] = 0.40 * sd_w[k] + 0.60 * sd_b[k].to(sd_w[k].device)
            else:
                sd_w[k] = 0.55 * sd_w[k] + 0.45 * sd_b[k].to(sd_w[k].device)
    wise_net.load_state_dict(sd_w)
    calibrate_value_bypass_only(wise_net, "datasets/p1_v7_74ch", args.cf_npz, device=device)
    wise_pt = os.path.join(args.work_dir, "_cand_wise_soup_avgbn.pt")
    wise_net.save(wise_pt)

    print("[V7.6-RL] 内部选拔（12 局全盘 + JBS-v2.1 gumbel48 联合择优）...", flush=True)
    from junqi.jbs_suite import make_jbs_agent
    from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles, evaluate_jbs_v2_1_audited
    from junqi.jbs_v2_hard import compute_jbs_v2_oracle_scores

    sc_pure_vs_wise = _mini_fullboard_select(pure_pt, wise_pt, device=device, seed=20261203)
    p2a = build_jbs_v2_1_audited_puzzles()
    o2a = compute_jbs_v2_oracle_scores(p2a, oracle_depth=6, oracle_ms=250)
    gm_pure = evaluate_jbs_v2_1_audited(make_jbs_agent("gumbel_mcts_48", model_path=pure_pt, device=device), p2a, o2a)["overall_score_100"]
    gm_wise = evaluate_jbs_v2_1_audited(make_jbs_agent("gumbel_mcts_48", model_path=wise_pt, device=device), p2a, o2a)["overall_score_100"]
    print(f"  内部选拔结果: swa_pure vs wise_soup = {sc_pure_vs_wise:.4f} | gumbel48 v2.1: pure={gm_pure:.2f}, wise={gm_wise:.2f}", flush=True)
    if sc_pure_vs_wise > 0.50 and gm_pure >= gm_wise - 0.5:
        chosen_tag = "swa_pure_avgbn"
        final_net = swa_pure
    else:
        chosen_tag = "wise_soup_55_45_avgbn"
        final_net = wise_net

    final_net.save(args.out)

    # 离线体检（冻结 p1_v7_74ch/test + 独立 macro_val / blunder_val）
    from junqi.strategic_sandbox import build_macro_contrastive_tensors
    from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite

    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh = evaluate_value_health(final_net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    ok_vh, msg_vh = value_acceptance(vh)
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=args.seed + 99)
    mv = evaluate_macro_val_suite(final_net, va_macro, device=device)
    bv = evaluate_hard_npz(final_net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    elapsed = time.perf_counter() - t0

    rep = {
        "stage": "Batch 75 — P3 V7.6 True-PCR (12/112) + 240-Pair Antithetic + Branching + Multi-Contempt RL",
        "base_model": args.base,
        "out_model": args.out,
        "chosen_variant": chosen_tag,
        "internal_12g_pure_vs_wise_score": round(float(sc_pure_vs_wise), 4),
        "epochs": int(args.epochs),
        "games_per_epoch": int(args.games),
        "total_selfplay_games": int(args.epochs * args.games),
        "antithetic_pairs": int(args.epochs * args.games // 2),
        "fast_sims": int(args.fast_sims),
        "focal_sims": int(args.focal_sims),
        "focal_prob": float(args.focal_prob),
        "explore_branch_prob": float(args.branch_prob),
        "multi_contempt_levels": list(mc_levels),
        "speed_tiebreak": float(args.speed_tiebreak),
        "snapshots_averaged": use_snaps,
        "anchor_pool": anc_stats,
        "elapsed_sec": round(elapsed, 2),
        "p1_v7_test_value_health": vh,
        "value_accepted": bool(ok_vh),
        "value_detail": msg_vh,
        "macro_val": mv,
        "blunder_val": bv,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    print(
        f"[V7.6-RL] 完成 ({elapsed/60:.1f}min) -> {args.out} ({chosen_tag}) | "
        f"p1_test: BalAcc={vh['balanced_acc']:.4f} MAE={vh['mae']:.4f} AUC={vh['auc']:.4f} ({ok_vh}) | "
        f"macro={mv['macro_good_rate']:.4f} | blunder_top1={bv['top1_near_opt_rate']:.4f} regret={bv['mean_regret']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
