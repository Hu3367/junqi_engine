"""Batch 77 — 构建零泄漏 `p4_hybrid` C++ 根搜+NNUE 协同策略教师集 (`datasets/p2_teacher_v8_hybrid_74ch/{train,val}.npz`)。

阶段归属：P2 / P4（V8.0 动态边图神经网络协同蒸馏底座）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §5 P2

核心设计：
1. 严格零泄漏（与 canonical_test 与 JBS-v3 独立测试局物理隔离）：
   - 仅从 `datasets/p1_v7_74ch/{train,val}`、引擎对局库 MD5 9:1 切分、`datasets/v7_2_real_midgame_forks.jsonl`（仅 train）、
     全 7 赛道微残局、70 步/复步边界局、开中局真实全盘随机展开采样；
   - 先采 `val` 再采 `train`，跨 split 强制 64-bit 公开 Zobrist 零重叠，严禁触碰 `p1_v7_74ch/test` 及 `games/game_2026*.json`；
   - 100% 纯公共态 `scrub_public_state` + `world=None`，强制断言 `ch35 == 0.0`。
2. `p4_hybrid`（V7.5 + 现役最优 NNUE + C++ d=4..5 走廊精确根搜）多进程冷启动打标：
   - 每局冷重置 `hyb.reset()` 与 C++ TT/启发式表，杜绝跨局置换表污染；
   - 记录 10 槽动作评分：**Top-7 最优候选 + Bottom-3 最劣恶手候选**（去重合并），
     同时为 V8.0 提供高分辨率 Top-K 软策略分布（CE/KL）与真恶手对比负样本（Listwise Margin DPO）；
   - 直接导出 74ch 张量 + 合法掩码 + 人类高手着法（如有）+ 官方 `list.cfg` 终局真值 + `p4_hybrid` 根搜 WDL，供 `train_v8_0_hybrid_distill.py` 零转换直读。
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.analysis import detect_phase
from junqi.config import EvalWeights, RuleConfig
from junqi.encoder import NUM_CHANNELS_V6, action_to_index, encode_state_np, legal_action_mask
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.nnue import DEFAULT_NNUE_PATH, load_global_nnue_dual
from junqi.p2_dual_distill import (
    extract_split_positions,
    generate_micro_teacher_positions,
    scrub_public_state,
)
from junqi.state import GameState, deal, position_key
from junqi.zobrist import compute_zobrist
from scripts.label_nnue_v8_teacher import (
    _dedup_records,
    _extract_engine_game_positions,
    _generate_clock_and_rep_edge_positions,
    _load_midgame_forks_jsonl,
    _reset_engine_cold,
)

TOP_K_SLOTS = 10


def _generate_fullboard_opening_midgame(
    n_positions: int,
    seen_zobrist: Set[int],
    seed: int,
) -> List[dict]:
    """从真实 25v25 全盘随机展开采样开中局公开态（补足开局翻棋+中局阵型推进覆盖）。"""
    if n_positions <= 0:
        return []
    rng = random.Random(seed)
    cfg = RuleConfig()
    out: List[dict] = []
    attempts = 0
    max_attempts = max(400, n_positions * 8)
    while len(out) < n_positions and attempts < max_attempts:
        attempts += 1
        st = deal(rng, cfg)
        steps = rng.randint(10, 72)
        hc = {position_key(st): 1}
        for _ in range(steps):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            st = st.apply(rng.choice(acts))
            pk = position_key(st)
            hc[pk] = hc.get(pk, 0) + 1
        if st.is_terminal() or st.my_color() is None or len(st.legal_actions()) < 2:
            continue
        pub_st = scrub_public_state(st)
        zk = compute_zobrist(pub_st)
        if zk in seen_zobrist:
            continue
        seen_zobrist.add(zk)
        out.append({
            "state": pub_st,
            "history_counts": hc,
            "human_action": -1,
            "phase": detect_phase(pub_st),
            "value": 0.0,
            "val_class": -1,
            "has_value": False,
        })
    return out


# ---------------- 多进程 p4_hybrid 根搜教师打标 ----------------

_W_HYB: HybridDecisionEngine | None = None
_W_BASE_D: int = 4
_W_EG_D: int = 5
_W_BASE_MS: int = 140


def _init_hybrid_worker(
    model_path: str,
    nnue_path: str,
    base_depth: int,
    eg_depth: int,
    time_limit_ms: int,
    base_seed: int,
) -> None:
    global _W_HYB, _W_BASE_D, _W_EG_D, _W_BASE_MS
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    _W_BASE_D = int(base_depth)
    _W_EG_D = max(int(base_depth), int(eg_depth))
    _W_BASE_MS = int(time_limit_ms)
    pid_seed = (base_seed + (os.getpid() * 1315423911)) & 0x7FFFFFFF

    nnue_ok = bool(nnue_path and os.path.isfile(nnue_path) and load_global_nnue_dual(nnue_path))
    w = EvalWeights(nnue_weight=0.40 if nnue_ok else 0.0)
    _W_HYB = HybridDecisionEngine(
        model_path=model_path,
        tactical_depth=_W_BASE_D,
        time_limit_ms=_W_BASE_MS,
        weights=w,
        device="cpu",
        seed=pid_seed,
        search_threads=1,
        use_corridor_gumbel=True,
    )


def _label_one_hybrid(
    payload: Tuple[str, list],
) -> Tuple[List[int], List[float], float, Tuple[float, float, float], int, bool]:
    global _W_HYB, _W_BASE_D, _W_EG_D, _W_BASE_MS
    assert _W_HYB is not None
    state_json, avoid_list = payload
    st = GameState.from_json(state_json)

    _W_HYB.reset()
    _reset_engine_cold(_W_HYB.engine)

    h_cnt = st.remaining_hidden_count()
    if h_cnt <= 2:
        _W_HYB.tactical_depth = _W_EG_D
        _W_HYB.time_limit_ms = int(_W_BASE_MS * 1.30)
    elif h_cnt <= 14:
        _W_HYB.tactical_depth = _W_BASE_D
        _W_HYB.time_limit_ms = int(_W_BASE_MS * 1.10)
    else:
        _W_HYB.tactical_depth = _W_BASE_D
        _W_HYB.time_limit_ms = _W_BASE_MS

    avoid_set = set(avoid_list) if avoid_list else None
    ev = _W_HYB.evaluate_position(st, avoid=avoid_set)
    scored = ev.get("action_scores") or []
    if not scored:
        acts = st.legal_actions()
        scored = [(a, 0.0) for a in acts[:TOP_K_SLOTS]]

    # 精选 Top-7 最优候选 + Bottom-3 最劣恶手候选（保证软策略分布与 Listwise DPO 负例双丰收）
    if len(scored) <= TOP_K_SLOTS:
        picked = scored
    else:
        picked = list(scored[:7]) + list(scored[-3:])

    idx_list: List[int] = []
    sc_list: List[float] = []
    seen_ai: Set[int] = set()
    for act, sc in picked:
        ai = int(action_to_index(act))
        if ai in seen_ai:
            continue
        seen_ai.add(ai)
        idx_list.append(ai)
        sc_list.append(float(sc))
        if len(idx_list) >= TOP_K_SLOTS:
            break

    best_sc = float(scored[0][1]) if scored else 0.0
    wdl = (float(ev.get("win", 0.33)), float(ev.get("draw", 0.34)), float(ev.get("loss", 0.33)))
    depth_reached = int(getattr(_W_HYB, "last_completed_depth", 0))
    degraded = depth_reached < 2 and st.remaining_hidden_count() > 0
    return idx_list, sc_list, best_sc, wdl, depth_reached, degraded


def label_and_save_hybrid_split(
    records: List[dict],
    out_npz_path: str,
    *,
    model_path: str,
    nnue_path: str,
    base_depth: int = 4,
    eg_depth: int = 5,
    time_limit_ms: int = 140,
    workers: int = 12,
    seed: int = 20261205,
    log_every: int = 1000,
) -> Dict[str, Any]:
    n = len(records)
    t0 = time.perf_counter()

    def _extract_avoid(rec: dict) -> list:
        hc = rec.get("history_counts") or {}
        rep_lim = getattr(rec["state"].cfg, "repetition_draw_count", 3)
        if rep_lim <= 1 or not hc:
            return []
        return [k for k, cnt in hc.items() if cnt >= rep_lim - 1]

    payloads = [(rec["state"].to_json(), _extract_avoid(rec)) for rec in records]
    results = []
    chunksize = max(1, min(16, n // (max(1, workers) * 5) or 1))
    print(
        f"[V8-HybridLabel] 启动 {workers} 进程 p4_hybrid({os.path.basename(model_path)} + {os.path.basename(nnue_path)}) "
        f"根搜打标 {n:,} 局 (d={base_depth}..{eg_depth}, ms={time_limit_ms}) ...",
        flush=True,
    )
    with mp.Pool(
        processes=workers,
        initializer=_init_hybrid_worker,
        initargs=(model_path, nnue_path, base_depth, eg_depth, time_limit_ms, seed),
    ) as pool:
        for idx, res in enumerate(pool.imap(_label_one_hybrid, payloads, chunksize=chunksize), 1):
            results.append(res)
            if log_every > 0 and (idx % log_every == 0 or idx == n):
                el = time.perf_counter() - t0
                rate = idx / max(el, 1e-6)
                eta = (n - idx) / max(rate, 1e-6)
                print(
                    f"[V8-HybridLabel] 进度 {idx:,}/{n:,} ({idx/n:.1%}) | 速率 {rate:.1f} 局/s | 剩余 {eta:.0f}s",
                    flush=True,
                )

    states_arr = np.empty((n, NUM_CHANNELS_V6, 12, 5), dtype=np.float32)
    masks_arr = np.empty((n, 3650), dtype=bool)
    human_acts = np.full(n, -1, dtype=np.int64)
    phases_arr = np.empty(n, dtype=np.int8)
    values_arr = np.empty(n, dtype=np.float32)
    val_cls_arr = np.empty(n, dtype=np.int8)
    has_val_arr = np.empty(n, dtype=bool)
    t_idx_arr = np.full((n, TOP_K_SLOTS), -1, dtype=np.int64)
    t_sc_arr = np.full((n, TOP_K_SLOTS), -1e9, dtype=np.float32)
    t_best_arr = np.empty(n, dtype=np.float32)
    t_wdl_arr = np.empty((n, 3), dtype=np.float32)
    t_depth_arr = np.empty(n, dtype=np.int8)
    t_deg_arr = np.empty(n, dtype=bool)

    for i, (rec, (ia, sa, bs, wdl, dr, deg)) in enumerate(zip(records, results)):
        st = rec["state"]
        hc = rec.get("history_counts") or {}
        states_arr[i] = encode_state_np(
            st, seat=st.turn, world=None, history_counts=hc, in_channels=NUM_CHANNELS_V6
        )
        masks_arr[i] = legal_action_mask(st)
        ha_raw = rec.get("human_action", -1)
        if ha_raw is None:
            human_acts[i] = -1
        elif isinstance(ha_raw, (int, np.integer)):
            human_acts[i] = int(ha_raw)
        else:
            human_acts[i] = int(action_to_index(ha_raw))
        phases_arr[i] = int(rec["phase"])
        values_arr[i] = float(rec["value"])
        val_cls_arr[i] = int(rec["val_class"])
        has_val_arr[i] = bool(rec["has_value"])
        k_len = min(TOP_K_SLOTS, len(ia))
        if k_len > 0:
            t_idx_arr[i, :k_len] = ia[:k_len]
            t_sc_arr[i, :k_len] = sa[:k_len]
        t_best_arr[i] = float(bs)
        t_wdl_arr[i] = np.asarray(wdl, dtype=np.float32)
        t_depth_arr[i] = int(dr)
        t_deg_arr[i] = bool(deg)

    assert float(np.abs(states_arr[:, 35]).max()) == 0.0, "致命违规：ch35 != 0.0！"

    os.makedirs(os.path.dirname(out_npz_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        states=states_arr,
        masks=masks_arr,
        human_actions=human_acts,
        phases=phases_arr,
        values=values_arr,
        val_classes=val_cls_arr,
        has_values=has_val_arr,
        teacher_act_indices=t_idx_arr,
        teacher_act_scores=t_sc_arr,
        teacher_best_score=t_best_arr,
        teacher_root_wdl=t_wdl_arr,
        teacher_depth_reached=t_depth_arr,
        teacher_degraded=t_deg_arr,
    )

    with open(out_npz_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    el_total = time.perf_counter() - t0
    ph_counts = {
        "opening": int((phases_arr == 0).sum()),
        "midgame": int((phases_arr == 1).sum()),
        "endgame": int((phases_arr == 2).sum()),
    }
    summary = {
        "samples": int(n),
        "degraded_count": int(t_deg_arr.sum()),
        "degraded_rate": round(float(t_deg_arr.mean()), 4),
        "labeled_value_count": int(has_val_arr.sum()),
        "human_action_count": int((human_acts >= 0).sum()),
        "phase_counts": ph_counts,
        "mean_depth_reached": round(float(t_depth_arr.mean()), 2),
        "depth_ge4_rate": round(float((t_depth_arr >= 4).mean()), 4),
        "elapsed_sec": round(el_total, 2),
        "sha256": sha256,
        "npz_path": out_npz_path,
    }
    print(
        f"[V8-HybridLabel] 完成 -> {out_npz_path} | N={n:,} | 耗时 {el_total:.1f}s | "
        f"mean_d={summary['mean_depth_reached']:.2f} (d>=4:{summary['depth_ge4_rate']:.1%}) | "
        f"degraded={summary['degraded_rate']:.2%} | phases={ph_counts}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage p4_hybrid root-search teacher dataset for V8.0")
    ap.add_argument("--out-dir", default="datasets/p2_teacher_v8_hybrid_74ch")
    ap.add_argument("--p1-dir", default="datasets/p1_v7_74ch")
    ap.add_argument("--model", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--nnue", default=DEFAULT_NNUE_PATH)
    ap.add_argument("--train-total", type=int, default=14000)
    ap.add_argument("--val-total", type=int, default=1400)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--endgame-depth", type=int, default=5)
    ap.add_argument("--time-limit-ms", type=int, default=140)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    t0 = time.perf_counter()
    global_seen: Set[int] = set()

    game_dirs = ["games/overnight_w1", "games/overnight_w2", "games/vs_apk_master_120g"]
    all_game_files: List[str] = []
    for gd in game_dirs:
        if os.path.isdir(gd):
            all_game_files.extend(sorted(glob.glob(os.path.join(gd, "*.json"))))
    train_g_files, val_g_files = [], []
    for gf in all_game_files:
        hv = int(hashlib.md5(os.path.basename(gf).encode("utf-8")).hexdigest()[:8], 16)
        if hv % 10 == 0:
            val_g_files.append(gf)
        else:
            train_g_files.append(gf)

    def _assemble(split: str, total: int, sp_seed: int, g_files: List[str], include_forks: bool) -> List[dict]:
        q_human = int(round(total * 0.42))
        q_micro = int(round(total * 0.24))
        q_games = int(round(total * 0.14))
        q_full = int(round(total * 0.10))
        q_clock = max(0, total - q_human - q_micro - q_games - q_full)

        r_forks: List[dict] = []
        if include_forks:
            r_forks = _load_midgame_forks_jsonl("datasets/v7_2_real_midgame_forks.jsonl", global_seen)
            q_micro = max(0, q_micro - len(r_forks))

        r_human = _dedup_records(
            extract_split_positions(
                p1_dir=args.p1_dir,
                split=split,
                max_positions=int(q_human * 1.15),
                seed=sp_seed,
                phase_quotas=(0.28, 0.42, 0.30),
                min_plies=14,
            ),
            global_seen,
        )[:q_human]

        local_seen = set(global_seen)
        r_games = _extract_engine_game_positions(g_files, max_positions=q_games, seen_zobrist=local_seen, seed=sp_seed + 101)
        global_seen.update(local_seen)

        r_full = _generate_fullboard_opening_midgame(q_full, seen_zobrist=global_seen, seed=sp_seed + 151)
        r_clock = _generate_clock_and_rep_edge_positions(q_clock, seen_zobrist=global_seen, seed=sp_seed + 202)

        rem = max(0, total - len(r_human) - len(r_games) - len(r_full) - len(r_clock) - len(r_forks))
        r_micro_raw = generate_micro_teacher_positions(int(rem * 1.25) + 64, seed=sp_seed + 303, rollout_max_plies=10)
        r_micro = _dedup_records(r_micro_raw, global_seen)[:rem]

        comb = r_human + r_games + r_full + r_clock + r_forks + r_micro
        if len(comb) < total:
            comb.extend(_generate_clock_and_rep_edge_positions(total - len(comb), seen_zobrist=global_seen, seed=sp_seed + 999))
        rng = random.Random(sp_seed + 777)
        rng.shuffle(comb)
        print(
            f"[V8-HybridBuild] {split} 组装完成: 合计={len(comb):,} "
            f"(human={len(r_human)}, micro={len(r_micro)}, games={len(r_games)}, full={len(r_full)}, clock={len(r_clock)}, forks={len(r_forks)})",
            flush=True,
        )
        return comb[:total]

    # 先采 val 再采 train，保证跨 split 严格零重叠
    val_recs = _assemble("val", args.val_total, args.seed + 5000, val_g_files, include_forks=False)
    train_recs = _assemble("train", args.train_total, args.seed, train_g_files, include_forks=True)

    os.makedirs(args.out_dir, exist_ok=True)
    val_sum = label_and_save_hybrid_split(
        val_recs,
        os.path.join(args.out_dir, "val.npz"),
        model_path=args.model,
        nnue_path=args.nnue,
        base_depth=args.depth,
        eg_depth=args.endgame_depth,
        time_limit_ms=args.time_limit_ms,
        workers=args.workers,
        seed=args.seed + 5000,
        log_every=400,
    )
    train_sum = label_and_save_hybrid_split(
        train_recs,
        os.path.join(args.out_dir, "train.npz"),
        model_path=args.model,
        nnue_path=args.nnue,
        base_depth=args.depth,
        eg_depth=args.endgame_depth,
        time_limit_ms=args.time_limit_ms,
        workers=args.workers,
        seed=args.seed,
        log_every=1500,
    )

    meta = {
        "schema_version": "p2_teacher_v8_hybrid_1.0",
        "stage": "Batch 77 — P2/P4 p4_hybrid Root-Search Soft-Policy & WDL Teacher Dataset",
        "source_p1_dir": args.p1_dir,
        "teacher_model": args.model,
        "teacher_nnue": args.nnue,
        "in_channels": NUM_CHANNELS_V6,
        "top_k_slots": TOP_K_SLOTS,
        "public_state_scrubbed": True,
        "leak_free_canonical_test": True,
        "zero_train_val_zobrist_overlap": True,
        "teacher_base_depth": args.depth,
        "teacher_endgame_depth": args.endgame_depth,
        "teacher_time_limit_ms": args.time_limit_ms,
        "seed": args.seed,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "train": train_sum,
        "val": val_sum,
    }
    meta_path = os.path.join(args.out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[V8-HybridBuild] 全部完成! 总耗时 {meta['total_elapsed_sec']:.1f}s -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
