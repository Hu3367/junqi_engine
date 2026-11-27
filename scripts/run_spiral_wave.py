"""阶段三（P2 / P3 / P4）双向螺旋进化单轮闭环编排器（支持 Wave 1 & Wave 2 断点续跑）。

每轮闭环严格执行 4 步：
  Step 1. 异构高质量造局（260~280 局）：`p4_hybrid(V4.x, GPUInferenceServer)` vs `expert3_nnue40(NNUE vX)`，
          全覆盖大盘开局、中盘种子与全 7 轨微战区，落盘 `games/overnight_w{wave}/`。
  Step 2. 反事实深搜筛错题：调用升级版 C++ 强教师（`NNUE vX + 广义 GONG/ZHA 残局库`, `d=4->7, 550ms`），
          剥离纯翻牌坏运气，按种子血缘严格隔离并合并前代错题库，构建 `2,500+` 零泄漏错题库 `datasets/blunder_bank_w{wave}_62ch`。
  Step 3. V4.{wave} 两阶段解耦蒸馏 + Gumbel Stochastic MCTS 联盟强化精炼：
          先产出 `models/v4_{wave}_distill_cand.pt`，再在隔离目录运行 `10~12` 轮 Gumbel RL
          （含全 7 轨微战区 + 不对称破和 + `DRAW_POLICY_MAX_QUIET=20` + 7 维熔断器 + `p1_v6_62ch/test` 逐轮校验），
          经多标尺门控择优产出 `models/v4_{wave}_62ch_rail_attn.pt`。
  Step 4. 双向反哺 QAT-STE 蒸馏产出 `models/nnue_v{wave+1}.jnnue`，对比前代 NNUE 择优晋级。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junqi.ai import ExpertAgent
from junqi.blunder_attribution import run_games_blunder_pipeline
from junqi.config import EvalWeights, RuleConfig, SearchConfig
from junqi.gpu_infer_server import GPUInferenceServer, init_gpu_worker
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    run_jbs_l2_duplicate,
)
from junqi.micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
from junqi.net import JunqiNet
from junqi.nnue import load_global_nnue_dual
from junqi.p2_dual_distill import evaluate_value_health, load_p1_arrays
from junqi.state import GameState, deal, position_key
from junqi.train_rl import run_training
from scripts.train_nnue import train_nnue_pipeline
from scripts.train_v4_rail_attn import train_v4_rail_attention

PROTECTED_MODELS = {
    os.path.abspath("models/best.pt"),
    os.path.abspath("models/v3_2_62ch_breakout_best.pt"),
    os.path.abspath("models/v4_0_62ch_rail_attn.pt"),
    os.path.abspath("models/nnue_v1.jnnue"),
}


def _assert_not_protected(path: str) -> None:
    if os.path.abspath(path) in PROTECTED_MODELS:
        raise ValueError(f"致命违规拦截：严禁覆盖受保护基线权重 {path}！")


# =====================================================================
# Step 1: 多进程异构高质量造局 (GPUInferenceServer + 6 CPU Workers)
# =====================================================================

_HETERO_HYB: Optional[HybridDecisionEngine] = None
_HETERO_EXP: Optional[ExpertAgent] = None


def _ensure_hetero_engines(nnue_path: str, hyb_ms: int, exp_ms: int, seed: int) -> Tuple[HybridDecisionEngine, ExpertAgent]:
    global _HETERO_HYB, _HETERO_EXP
    if _HETERO_HYB is None or _HETERO_EXP is None:
        if nnue_path and os.path.isfile(nnue_path):
            load_global_nnue_dual(nnue_path)
        _HETERO_HYB = HybridDecisionEngine(
            model_path="__gpu_slot_0__",
            k_worlds=4,
            candidate_k=10,
            tactical_depth=3,
            time_limit_ms=hyb_ms,
            strategic_sims=24,
            search_threads=1,
            device="cpu",
            seed=seed + 11,
        )
        _HETERO_EXP = ExpertAgent(
            SearchConfig(depth=3, time_limit_ms=exp_ms),
            weights=EvalWeights(nnue_weight=0.40),
            seed=seed + 29,
        )
    return _HETERO_HYB, _HETERO_EXP


def _hetero_worker_chunk(chunk_args: Tuple[List[Dict[str, Any]], str, str, int, int]) -> Dict[str, Any]:
    specs, out_dir, nnue_path, hyb_ms, exp_ms = chunk_args
    os.makedirs(out_dir, exist_ok=True)
    cfg = RuleConfig()
    hyb, exp = _ensure_hetero_engines(nnue_path, hyb_ms, exp_ms, seed=specs[0]["seed"] if specs else 2026)

    w_hyb = draws = l_hyb = 0
    total_plies = 0
    by_mode = Counter()

    for sp in specs:
        gid = int(sp["gid"])
        seed = int(sp["seed"])
        swap = int(sp["swap"])
        mode = str(sp["mode"])
        init_json = sp.get("init_state_json")
        fname = os.path.join(out_dir, f"game_{gid:04d}_{mode.replace(':', '_')}_s{seed}_sw{swap}.json")

        if os.path.isfile(fname):
            try:
                with open(fname, encoding="utf-8") as f:
                    old = json.load(f)
                hs = int(old.get("hyb_seat", 0))
                wn = old.get("winner")
                if wn == hs:
                    w_hyb += 1
                elif wn == 1 - hs:
                    l_hyb += 1
                else:
                    draws += 1
                total_plies += len(old.get("moves", []))
                by_mode[mode] += 1
                continue
            except Exception:
                pass

        if init_json:
            st = GameState.from_json(init_json, cfg)
        else:
            st = deal(random.Random(seed), cfg)

        hyb.reset()
        hyb.engine.tt.clear()
        exp.engine.tt.clear()
        exp.engine.clear_heuristics()

        hyb_seat = swap  # swap=0 -> hyb 先手(0); swap=1 -> exp 先手(0), hyb 后手(1)
        seen = Counter([position_key(st)])
        moves_rec = []
        max_game_plies = 220 if mode.startswith("micro:") else 380
        start_ply = st.ply

        while not st.is_terminal() and (st.ply - start_ply) < max_game_plies:
            acts = st.legal_actions()
            if not acts:
                st.winner, st.win_reason = 1 - st.turn, "immobilized"
                break
            rep_lim = st.cfg.repetition_draw_count
            avoid_set = {k for k, cnt in seen.items() if cnt >= rep_lim - 1} if rep_lim > 1 else None

            if st.turn == hyb_seat:
                act = hyb.select_action(st, avoid=avoid_set, history_counts=seen)
                eng_tag = "p4_hybrid"
            else:
                act = exp.select_action(st, avoid=avoid_set)
                eng_tag = "expert3_nnue40"
            if act is None or act not in acts:
                act = acts[0]

            moves_rec.append(
                {
                    "kind": act.kind,
                    "frm": list(act.frm),
                    "to": list(act.to) if act.to is not None else None,
                    "engine": eng_tag,
                }
            )
            st = st.apply(act)
            if not st.is_terminal():
                pk = position_key(st)
                seen[pk] += 1
                if rep_lim > 0 and seen[pk] >= rep_lim:
                    st.winner, st.win_reason = -1, "repetition"
                    break

        if st.winner is None:
            st.winner, st.win_reason = -1, "max_plies"

        rec = {
            "game_id": gid,
            "seed": seed,
            "mode": mode,
            "hyb_seat": hyb_seat,
            "matchup": "p4_hybrid vs expert3_nnue40" if hyb_seat == 0 else "expert3_nnue40 vs p4_hybrid",
            "winner": st.winner,
            "reason": st.win_reason or "draw",
            "moves": moves_rec,
        }
        if init_json:
            rec["init_state_json"] = init_json

        with open(fname, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)

        if st.winner == hyb_seat:
            w_hyb += 1
        elif st.winner == 1 - hyb_seat:
            l_hyb += 1
        else:
            draws += 1
        total_plies += len(moves_rec)
        by_mode[mode] += 1

    return {
        "w_hyb": w_hyb,
        "draws": draws,
        "l_hyb": l_hyb,
        "total_plies": total_plies,
        "by_mode": dict(by_mode),
    }


def generate_heterogeneous_games(
    *,
    wave: int,
    v4_model_path: str,
    nnue_path: str,
    out_games_dir: str,
    total_pairs: int = 130,  # 130 副牌 × 先后手互换 = 260 局
    workers: int = 6,
    hyb_ms: int = 230,
    exp_ms: int = 190,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = RuleConfig()
    midgame_lines: List[str] = []
    if os.path.isfile("eval_sets/midgame.jsonl"):
        with open("eval_sets/midgame.jsonl", encoding="utf-8") as f:
            midgame_lines = [ln.strip() for ln in f if ln.strip()]

    # 配比：36 副全盘(72局) + 24 副中盘(48局) + 70 副全7轨微战区(10副/轨=140局) = 130 副 = 260 局
    n_micro_pairs = 70
    n_mid_pairs = min(24, max(0, total_pairs - n_micro_pairs) // 2)
    n_full_pairs = max(10, total_pairs - n_micro_pairs - n_mid_pairs)

    base_seed = 700_000 * wave + 1000
    all_specs: List[Dict[str, Any]] = []
    gid = 0

    # 1. 全暗大盘开局
    for i in range(n_full_pairs):
        sd = base_seed + i
        for sw in (0, 1):
            all_specs.append({"gid": gid, "seed": sd, "swap": sw, "mode": "full_board", "init_state_json": None})
            gid += 1

    # 2. 中盘起始局面
    for i in range(n_mid_pairs):
        sd = base_seed + 10_000 + i
        if midgame_lines:
            init_j = midgame_lines[(i + wave * 17) % len(midgame_lines)]
        else:
            rng_m = random.Random(sd)
            st_m = deal(rng_m, cfg)
            for _ in range(rng_m.randint(42, 76)):
                if st_m.is_terminal():
                    break
                st_m = st_m.apply(rng_m.choice(st_m.legal_actions()))
            init_j = st_m.to_json()
        for sw in (0, 1):
            all_specs.append({"gid": gid, "seed": sd, "swap": sw, "mode": "midgame", "init_state_json": init_j})
            gid += 1

    # 3. 全 7 轨微战区
    for i in range(n_micro_pairs):
        sd = base_seed + 20_000 + i
        tk = ALL_MICRO_TRACKS[i % len(ALL_MICRO_TRACKS)]
        st_mc = gen_micro_scenario(tk, random.Random(sd), cfg)
        init_j = st_mc.to_json()
        for sw in (0, 1):
            all_specs.append({"gid": gid, "seed": sd, "swap": sw, "mode": f"micro:{tk}", "init_state_json": init_j})
            gid += 1

    eff_w = min(max(1, workers), len(all_specs))
    chunks = [all_specs[w::eff_w] for w in range(eff_w)]
    jobs = [(ch, out_games_dir, nnue_path, hyb_ms, exp_ms) for ch in chunks if ch]

    v4_net = JunqiNet.load_from_file(v4_model_path, device="cuda")
    print(
        f"[Wave {wave} | Step 1] 启动异构对弈造局: {len(all_specs)} 局 "
        f"(p4_hybrid[{os.path.basename(v4_model_path)}] vs expert3_nnue40[{os.path.basename(nnue_path)}], "
        f"workers={len(jobs)}) -> {out_games_dir}",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    with GPUInferenceServer({0: v4_net}, num_workers=len(jobs), device="cuda") as gpu_srv:
        with ctx.Pool(
            processes=len(jobs),
            initializer=init_gpu_worker,
            initargs=gpu_srv.worker_initargs(),
        ) as pool:
            part_res = pool.map(_hetero_worker_chunk, jobs)
        gs = gpu_srv.stats_summary()

    del v4_net
    torch.cuda.empty_cache()

    w_tot = sum(r["w_hyb"] for r in part_res)
    d_tot = sum(r["draws"] for r in part_res)
    l_tot = sum(r["l_hyb"] for r in part_res)
    plies_tot = sum(r["total_plies"] for r in part_res)
    n_tot = max(1, w_tot + d_tot + l_tot)
    win_rate = round((w_tot + 0.5 * d_tot) / n_tot, 4)
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[Wave {wave} | Step 1] 异构造局完成 ({elapsed:.1f}s): "
        f"p4_hybrid {w_tot}W/{d_tot}D/{l_tot}L = {win_rate:.2%} | 总步数={plies_tot:,} | GPU吞吐={gs['states_per_wall_sec']}/s",
        flush=True,
    )
    return {
        "games": n_tot,
        "w_hyb": w_tot,
        "draws": d_tot,
        "l_hyb": l_tot,
        "hyb_score_rate": win_rate,
        "total_plies": plies_tot,
        "gpu_stats": gs,
        "elapsed_sec": elapsed,
    }


# =====================================================================
# Step 2: 反事实深搜筛错题 + 严格血缘隔离合并错题库
# =====================================================================

NPZ_KEYS = (
    "states",
    "masks",
    "human_actions",
    "phases",
    "values",
    "val_classes",
    "has_values",
    "teacher_act_indices",
    "teacher_act_scores",
    "teacher_best_score",
    "teacher_depth_reached",
    "teacher_degraded",
)


def _board_digest(state_62ch: np.ndarray) -> bytes:
    return hashlib.blake2b(state_62ch[:30].tobytes(), digest_size=16).digest()


def _merge_blunder_split(
    src_npzs: List[str],
    out_npz: str,
    forbid_digests: Optional[Set[bytes]] = None,
) -> Tuple[int, Set[bytes]]:
    arrays_by_key: Dict[str, List[np.ndarray]] = {k: [] for k in NPZ_KEYS}
    seen_digests: Set[bytes] = set()
    forbid = forbid_digests or set()

    for path in src_npzs:
        if not os.path.isfile(path):
            continue
        with np.load(path) as d:
            st = d["states"]
            assert float(np.abs(st[:, 35]).max()) == 0.0, f"致命违规：{path} ch35 != 0"
            keep_idx: List[int] = []
            for i in range(len(st)):
                dg = _board_digest(st[i])
                if dg in seen_digests or dg in forbid:
                    continue
                seen_digests.add(dg)
                keep_idx.append(i)
            if not keep_idx:
                continue
            idx_arr = np.array(keep_idx, dtype=np.int64)
            for k in NPZ_KEYS:
                arrays_by_key[k].append(d[k][idx_arr].copy())

    if not arrays_by_key["states"]:
        return 0, seen_digests

    merged = {k: np.concatenate(arrays_by_key[k], axis=0) for k in NPZ_KEYS}
    assert float(np.abs(merged["states"][:, 35]).max()) == 0.0
    os.makedirs(os.path.dirname(out_npz) or ".", exist_ok=True)
    np.savez_compressed(out_npz, **merged)
    return int(len(merged["states"])), seen_digests


def mine_and_build_blunder_bank(
    *,
    wave: int,
    games_dir: str,
    prev_bank_dir: str,
    out_bank_dir: str,
    v4_model_path: str,
    nnue_path: str,
    workers: int = 8,
) -> Dict[str, Any]:
    meta_path = os.path.join(out_bank_dir, "meta.json")
    if os.path.isfile(meta_path) and os.path.isfile(os.path.join(out_bank_dir, "train.npz")):
        print(f"[Wave {wave} | Step 2] 检测到已完成错题库 {out_bank_dir}，直接复用。", flush=True)
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)

    raw_mine_dir = f"{out_bank_dir}_raw_new"
    rep_json = f"reports/blunder_mine_w{wave}.json"
    rep_md = f"reports/blunder_mine_w{wave}.md"

    # 同时纳入历史实战库 games（仅 Wave 1 补挖未覆盖高疑难步）与本轮异构新局，确保错题库规模 >= 2,500+
    scan_dirs = f"{games_dir},games" if wave == 1 else games_dir
    max_cands = 2600 if wave == 1 else 2200

    print(
        f"[Wave {wave} | Step 2] 启动反事实深搜错题挖掘 (scan={scan_dirs}, max_cands={max_cands}, "
        f"d=4->7, 550ms, NNUE={os.path.basename(nnue_path)}) ...",
        flush=True,
    )
    mine_res = run_games_blunder_pipeline(
        games_dir=scan_dirs,
        out_json_path=rep_json,
        out_md_path=rep_md,
        out_dataset_dir=raw_mine_dir,
        model_path=v4_model_path,
        min_plies=10,
        max_candidates=max_cands,
        regret_threshold=12.0,
        depth=4,
        endgame_max_depth=7,
        time_limit_ms=550,
        teacher_nnue_weight=0.40,
        teacher_nnue_path=nnue_path,
        workers=workers,
        in_channels=62,
        device="cuda",
        seed=2026 + wave,
    )

    # 先构建 val 集合，再将其全部棋盘摘要作为 forbid_digests 传入 train，保证 train/val 100% 零重叠！
    os.makedirs(out_bank_dir, exist_ok=True)
    n_val, val_digests = _merge_blunder_split(
        [os.path.join(prev_bank_dir, "val.npz"), os.path.join(raw_mine_dir, "val.npz")],
        os.path.join(out_bank_dir, "val.npz"),
        forbid_digests=None,
    )
    n_train, _ = _merge_blunder_split(
        [os.path.join(prev_bank_dir, "train.npz"), os.path.join(raw_mine_dir, "train.npz")],
        os.path.join(out_bank_dir, "train.npz"),
        forbid_digests=val_digests,
    )
    meta = {
        "wave": wave,
        "prev_bank_dir": prev_bank_dir,
        "raw_mine_summary": mine_res,
        "train_samples": n_train,
        "val_samples": n_val,
        "total_samples": n_train + n_val,
        "zero_overlap_verified": True,
    }
    with open(os.path.join(out_bank_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(
        f"[Wave {wave} | Step 2] 零泄漏错题库合并完成 -> {out_bank_dir}: "
        f"train={n_train:,} + val={n_val:,} = {n_train + n_val:,} 题",
        flush=True,
    )
    return meta


# =====================================================================
# Step 3: V4.{wave} 解耦蒸馏 + Gumbel Stochastic MCTS 联盟强化精炼
# =====================================================================

def evaluate_v4_candidate_quick(
    model_path: str,
    p1_test: Dict[str, np.ndarray],
    pzs,
    omap,
    seed: int = 2026,
) -> Dict[str, Any]:
    net = JunqiNet.load_from_file(model_path, device="cuda")
    vh = evaluate_value_health(net, p1_test["x"], p1_test["y"], p1_test["v"], device="cuda")
    del net
    torch.cuda.empty_cache()

    from junqi.jbs_suite import make_jbs_agent
    l1_pol = evaluate_jbs_l1(make_jbs_agent("nn_policy", model_path=model_path, seed=seed), pzs, omap)
    l1_gum = evaluate_jbs_l1(make_jbs_agent("gumbel_mcts_48", model_path=model_path, seed=seed), pzs, omap)
    l2_rep = run_jbs_l2_duplicate(
        "p4_hybrid",
        "expert2",
        boards_per_track=4,  # 32 局快速实力鉴别
        model_a=model_path,
        time_limit_ms=320,
        seed=seed + 100,
    )
    v_healthy = (
        not vh["collapse_warning"]
        and float(vh["balanced_acc"]) >= 0.45
        and float(vh["mae"]) < 0.55
        and float(vh["auc"]) >= 0.77
    )
    # 综合择优指标（以 JBS-L2 实战对局胜率为主，兼顾裸网策略、Gumbel 48 与 Value AUC）
    l2_wr = float(l2_rep["score_rate_a"])
    composite = (
        100.0 * l2_wr
        + 0.25 * float(l1_pol["overall_score_100"])
        + 0.25 * float(l1_gum["overall_score_100"])
        + 20.0 * float(vh["auc"])
    )
    return {
        "model_path": model_path,
        "value_healthy": v_healthy,
        "p1_test": {
            "balanced_acc": round(float(vh["balanced_acc"]), 4),
            "mae": round(float(vh["mae"]), 4),
            "auc": round(float(vh["auc"]), 4),
            "collapse": bool(vh["collapse_warning"]),
        },
        "jbs_l1_policy": l1_pol["overall_score_100"],
        "jbs_l1_gumbel48": l1_gum["overall_score_100"],
        "jbs_l2_32g_vs_expert2": l2_wr,
        "composite_score": round(composite, 3),
    }


def distill_and_gumbel_rl_v4(
    *,
    wave: int,
    in_v4_model: str,
    blunder_dir: str,
    rl_epochs: int = 11,
    rl_games_per_epoch: int = 44,
    workers: int = 6,
) -> Dict[str, Any]:
    distill_cand = f"models/v4_{wave}_distill_cand.pt"
    final_v4_out = f"models/v4_{wave}_62ch_rail_attn.pt"
    _assert_not_protected(distill_cand)
    _assert_not_protected(final_v4_out)

    distill_rep_path = f"reports/v4_{wave}_distill_train.json"
    if os.path.isfile(distill_cand) and os.path.isfile(distill_rep_path):
        print(f"[Wave {wave} | Step 3A] 检测到已完成蒸馏产物 {distill_cand}，直接复用。", flush=True)
        with open(distill_rep_path, encoding="utf-8") as f:
            distill_rep = json.load(f)
    else:
        print(f"[Wave {wave} | Step 3A] 两阶段解耦蒸馏热启动: {in_v4_model} -> {distill_cand}", flush=True)
        distill_rep = train_v4_rail_attention(
            base_model=in_v4_model,
            out_path=distill_cand,
            anchor_dir="datasets/p2_teacher_v5_breakout_62ch",
            blunder_dir=blunder_dir,
            p1_dir="datasets/p1_v6_62ch",
            report_path=distill_rep_path,
            attn_blocks=3,
            warmup_epochs=2,
            coadapt_epochs=6,
            value_cal_epochs=4,
            batch_size=256,
            blunder_share=0.18,
            attn_lr_warmup=1.2e-4,
            attn_lr_coadapt=7.5e-5,
            backbone_lr=1.5e-5,
            policy_lr=4.0e-5,
            value_lr=2.0e-5,
            seed=2026 + wave * 10,
        )

    rl_dir = f"models/rl_w{wave}_v4_{wave}"
    pool_dir = os.path.join(rl_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)
    for hist_m in ("models/v3_2_62ch_breakout_best.pt", "models/v4_0_62ch_rail_attn.pt", in_v4_model):
        if os.path.isfile(hist_m):
            shutil.copy2(hist_m, os.path.join(pool_dir, os.path.basename(hist_m)))
    rl_local_best = os.path.join(rl_dir, "best.pt")
    if not os.path.isfile(rl_local_best):
        shutil.copy2(distill_cand, rl_local_best)

    rl_final_cand = os.path.join(rl_dir, f"v4_{wave}_rl_final.pt")
    if os.path.isfile(rl_final_cand):
        print(f"[Wave {wave} | Step 3B] 检测到已完成 Gumbel RL 终态权重 {rl_final_cand}，直接进入候选审定。", flush=True)
    else:
        print(
            f"[Wave {wave} | Step 3B] 启动 Gumbel Stochastic MCTS 联盟强化训练 "
            f"(epochs={rl_epochs}, games/ep={rl_games_per_epoch}, sims=48->80, micro_prob=0.55) -> {rl_dir}",
            flush=True,
        )
        rl_net = run_training(
            epochs=rl_epochs,
            games_per_epoch=rl_games_per_epoch,
            sims=48,
            eval_games=6,
            ref_games=0,
            workers=workers,
            curriculum_prob=0.15,
            midgame_prob=0.15,
            micro_prob=0.55,
            batch_size=128,
            lr=3e-5,
            buffer_size=160_000,
            out_dir=rl_dir,
            seed=4200 + wave * 100,
            device="cuda",
            fresh=True,
            resign_enabled=False,
            reanchor_enabled=True,
            anchor_p1_ratio=0.35,
            pool_weights="adaptive",
            opp_preset="diverse",
            inloop_gate_promote=True,
            buffer_save_every=rl_epochs + 5,
            lr_schedule="cosine",
            base=distill_cand,
            mcts_batch_size=8,
            gpu_selfplay=True,
            policy_kl_weight=0.30,
            gate_sims=32,
            circuit_breaker=True,
            contempt=0.18,
            focal_sims=80,
            focal_prob=0.25,
            draw_policy_max_quiet=20,
            asym_prob=0.30,
            early_dead_draw=True,
            use_gumbel=True,
        )
        rl_net.save(rl_final_cand)
        del rl_net
        torch.cuda.empty_cache()

    # 多候选硬核比选（distill_cand vs rl_local_best vs rl_final_cand）
    p1_test = load_p1_arrays("datasets/p1_v6_62ch", "test")
    pzs = build_jbs_l1_puzzles()
    omap = _compute_oracle_scores(pzs)

    cand_paths = []
    for cp in (distill_cand, rl_local_best, rl_final_cand):
        if os.path.isfile(cp) and cp not in cand_paths:
            cand_paths.append(cp)

    eval_rows = []
    for cp in cand_paths:
        ev = evaluate_v4_candidate_quick(cp, p1_test, pzs, omap, seed=2026 + wave)
        eval_rows.append(ev)
        print(
            f"[Wave {wave} | 候选审定] {cp}: healthy={ev['value_healthy']} | "
            f"p1_test(AUC={ev['p1_test']['auc']}, BalAcc={ev['p1_test']['balanced_acc']}, MAE={ev['p1_test']['mae']}) | "
            f"L1_pol={ev['jbs_l1_policy']} L1_gum={ev['jbs_l1_gumbel48']} | L2_32g={ev['jbs_l2_32g_vs_expert2']:.2%} | "
            f"comp={ev['composite_score']}",
            flush=True,
        )

    healthy_rows = [r for r in eval_rows if r["value_healthy"]]
    chosen_row = max(healthy_rows or eval_rows, key=lambda r: r["composite_score"])
    shutil.copy2(chosen_row["model_path"], final_v4_out)
    print(f"[Wave {wave} | Step 3 完成] 择优胜出 -> {final_v4_out} (源自 {chosen_row['model_path']})", flush=True)
    return {
        "distill_summary": {
            "blunder_val_before": distill_rep["blunder_val_before"],
            "blunder_val_after": distill_rep["blunder_val_after"],
            "normal_val_after": distill_rep["normal_val_after"],
        },
        "candidates_evaluated": eval_rows,
        "selected_v4_path": final_v4_out,
        "selected_source": chosen_row["model_path"],
        "selected_metrics": chosen_row,
    }


# =====================================================================
# Step 4: 双向反哺 QAT-STE 蒸馏产出 NNUE v{wave+1}
# =====================================================================

def _live_eval_nnue_file(nnue_path: str) -> Dict[str, float]:
    from junqi.nnue import QuantizedNNUE, extract_nnue_dense_from_62ch
    from scripts.train_nnue import eval_expert_from_62ch_batch, _compute_quiet_damp, _eval_split_metrics

    def _qdel(q: QuantizedNNUE, xu: np.ndarray, xt: np.ndarray) -> np.ndarray:
        au = np.clip(q.b1.astype(np.int32)[None, :] + xu.astype(np.int32) @ q.w1.astype(np.int32), 0, 256)
        at = np.clip(q.b1.astype(np.int32)[None, :] + xt.astype(np.int32) @ q.w1.astype(np.int32), 0, 256)
        wt = q.w2.astype(np.int32).T
        zu = np.clip(np.right_shift(q.b2[None, :] + np.concatenate([au, at], axis=1) @ wt, 6), 0, 256)
        zt = np.clip(np.right_shift(q.b2[None, :] + np.concatenate([at, au], axis=1) @ wt, 6), 0, 256)
        return np.clip(((zu - zt) @ q.w_out.astype(np.int32)).astype(np.float64) / 16384.0, -80.0, 80.0).astype(np.float32)

    q = QuantizedNNUE.load(nnue_path)
    with np.load("datasets/p2_teacher_v5_breakout_62ch/val.npz") as d_vt:
        st = d_vt["states"]
        vm = (st[:, 0:24].sum(axis=(1, 2, 3)) > 0.5)
        st = st[vm]
        xu, xt = extract_nnue_dense_from_62ch(st, True)
        exp = eval_expert_from_62ch_batch(st)
        qd = _compute_quiet_damp(st)
        tb = np.clip(d_vt["teacher_best_score"].astype(np.float32)[vm] - 9.65, -400.0, 400.0)
        hs = (~d_vt["teacher_degraded"].astype(bool)[vm]) & (np.abs(tb - exp) <= 85.0)
        hv = d_vt["has_values"].astype(bool)[vm]
        vz = d_vt["values"].astype(np.float32)[vm]
    with np.load("datasets/p1_v6_62ch/test.npz") as d_te:
        ste = d_te["states"]
        vme = (ste[:, 0:24].sum(axis=(1, 2, 3)) > 0.5)
        ste = ste[vme]
        xue, xte = extract_nnue_dense_from_62ch(ste, True)
        expe = eval_expert_from_62ch_batch(ste)
        qde = _compute_quiet_damp(ste)
        hve = d_te["has_values"].astype(bool)[vme]
        vze = d_te["values"].astype(np.float32)[vme]

    dl = _qdel(q, xu, xt)
    dle = _qdel(q, xue, xte)
    m40 = _eval_split_metrics(exp, dl, qd, has_val=hv, val_z=vz, has_search=hs, search_sc=tb, blend=0.40)
    m100 = _eval_split_metrics(exp, dl, qd, has_val=hv, val_z=vz, has_search=hs, search_sc=tb, blend=1.00)
    mte = _eval_split_metrics(
        expe, dle, qde, has_val=hve, val_z=vze,
        has_search=np.zeros(len(ste), dtype=bool), search_sc=np.zeros(len(ste), dtype=np.float32), blend=1.00,
    )
    return {
        "mae_040": float(m40["search_mae_nnue"]),
        "mae_100": float(m100["search_mae_nnue"]),
        "p1_test_auc": float(mte["decisive_auc_nnue"]),
    }


def distill_and_select_nnue(
    *,
    wave: int,
    v4_teacher_path: str,
    blunder_train_npz: str,
    prev_nnue_path: str,
    prev_nnue_report: str,
) -> Dict[str, Any]:
    out_nnue = f"models/nnue_v{wave + 1}.jnnue"
    _assert_not_protected(out_nnue)
    rep_path = f"reports/nnue_v{wave + 1}_train_eval.json"

    extra_list = [blunder_train_npz]
    if wave >= 2 and os.path.isfile("datasets/blunder_bank_w1_62ch/train.npz"):
        extra_list.insert(0, "datasets/blunder_bank_w1_62ch/train.npz")

    print(f"[Wave {wave} | Step 4] QAT-STE 双向反哺蒸馏: {v4_teacher_path} -> {out_nnue}", flush=True)
    nnue_rep = train_nnue_pipeline(
        out_path=out_nnue,
        v4_teacher_path=v4_teacher_path,
        report_path=rep_path,
        extra_teacher_npzs=extra_list,
        epochs=20,
        batch_size=512,
        lr=2.4e-3,
        seed=2026 + wave * 33,
    )

    live_new = _live_eval_nnue_file(out_nnue)
    live_prev = _live_eval_nnue_file(prev_nnue_path) if os.path.isfile(prev_nnue_path) else {
        "mae_040": 999.0, "mae_100": 999.0, "p1_test_auc": 0.0
    }
    new_mae = live_new["mae_040"]
    prev_mae = live_prev["mae_040"]
    new_auc = live_new["p1_test_auc"]
    prev_auc = live_prev["p1_test_auc"]

    # 同基线同实盘权重(0.40) SearchMAE 更优或持平，且冻结测试集 AUC 不退化则切换采用新 NNUE
    adopt_new = (new_mae <= prev_mae + 0.10) and (new_auc >= prev_auc - 0.0010)
    active_nnue = out_nnue if adopt_new else prev_nnue_path
    active_rep = rep_path if adopt_new else prev_nnue_report
    load_global_nnue_dual(active_nnue)
    print(
        f"[Wave {wave} | Step 4 完成] {out_nnue}: SearchMAE@0.4={new_mae:.3f} (prev={prev_mae:.3f}), "
        f"p1_test AUC={new_auc:.4f} (prev={prev_auc:.4f}) -> 采用 {active_nnue}",
        flush=True,
    )
    return {
        "produced_nnue": out_nnue,
        "adopted_new": adopt_new,
        "active_nnue": active_nnue,
        "active_nnue_report": active_rep,
        "new_search_mae_040": new_mae,
        "prev_search_mae_040": prev_mae,
        "new_search_mae_100": live_new["mae_100"],
        "prev_search_mae_100": live_prev["mae_100"],
        "new_test_auc": new_auc,
        "prev_test_auc": prev_auc,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one wave of overnight V4 <-> NNUE + Gumbel RL spiral evolution")
    ap.add_argument("--wave", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--in-v4", type=str, required=True)
    ap.add_argument("--in-nnue", type=str, required=True)
    ap.add_argument("--in-nnue-report", type=str, default="reports/nnue_v1_train_eval.json")
    ap.add_argument("--prev-blunder-dir", type=str, required=True)
    ap.add_argument("--pairs", type=int, default=130, help="每对同牌先后手各1局，130对=260局")
    ap.add_argument("--rl-epochs", type=int, default=11)
    ap.add_argument("--rl-games", type=int, default=44)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    w = args.wave
    t_wave = time.perf_counter()
    games_dir = f"games/overnight_w{w}"
    blunder_dir = f"datasets/blunder_bank_w{w}_62ch"
    wave_report_path = f"reports/spiral_wave_{w}_summary.json"

    s1 = generate_heterogeneous_games(
        wave=w,
        v4_model_path=args.in_v4,
        nnue_path=args.in_nnue,
        out_games_dir=games_dir,
        total_pairs=args.pairs,
        workers=args.workers,
    )
    s2 = mine_and_build_blunder_bank(
        wave=w,
        games_dir=games_dir,
        prev_bank_dir=args.prev_blunder_dir,
        out_bank_dir=blunder_dir,
        v4_model_path=args.in_v4,
        nnue_path=args.in_nnue,
        workers=max(6, args.workers),
    )
    s3 = distill_and_gumbel_rl_v4(
        wave=w,
        in_v4_model=args.in_v4,
        blunder_dir=blunder_dir,
        rl_epochs=args.rl_epochs,
        rl_games_per_epoch=args.rl_games,
        workers=args.workers,
    )
    s4 = distill_and_select_nnue(
        wave=w,
        v4_teacher_path=s3["selected_v4_path"],
        blunder_train_npz=os.path.join(blunder_dir, "train.npz"),
        prev_nnue_path=args.in_nnue,
        prev_nnue_report=args.in_nnue_report,
    )

    wave_summary = {
        "wave": w,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_min": round((time.perf_counter() - t_wave) / 60.0, 2),
        "step1_hetero_games": s1,
        "step2_blunder_bank": s2,
        "step3_v4_evolution": s3,
        "step4_nnue_coevolution": s4,
    }
    os.makedirs("reports", exist_ok=True)
    with open(wave_report_path, "w", encoding="utf-8") as f:
        json.dump(wave_summary, f, ensure_ascii=False, indent=2)
    print(f"\n✅ [Wave {w} 闭环圆满收官] 总耗时 {wave_summary['elapsed_min']} 分钟 -> {wave_report_path}", flush=True)


if __name__ == "__main__":
    main()
