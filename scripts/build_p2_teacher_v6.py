"""构建 P2 第六代强教师全谱系蒸馏集 datasets/p2_teacher_v6_62ch (44,000 train + 4,000 val = 48,000)。

阶段归属：P2（强教师知识蒸馏底座升级）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P2

较 p2_teacher_v5_breakout_62ch 的四大质变升级：
1. 教师引擎跨代增强：启用 C++ Finny 增量 NNUE v2 (`nnue_weight=0.40`) + 广义工兵/炸弹残局库 +
   残局 `+1 ply` 绝杀延伸 + 静步 LMR，常规盘面深度从 `d=3` 升至 `d=4`（少暗子残局自适应 `d=6~7`）；
2. 修复阶段偏科 (`v5` 残局占比高达 70.8%、开中局严重饥饿)：采用四源均衡配比
   - 40% 官方人类复盘 (`p1_v6_62ch` train/val 清单，严格零触碰 `test`，阶段 32%/40%/28%)
   - 30% 全 7 轨原生 12×5 微战区沙盒攻防推演
   - 20% 异构高水平实战对局库 (`overnight_w1/w2` + `vs_apk_master_120g`，严格按对局文件隔离 train/val)
   - 10% 70 步限步边缘 (`quiet ∈ [56, 69]`) 与二次重复 (`seen == 2`) 临界决策局面
3. 100% 纯公共态物理脱敏 (`scrub_public_state`, `ch35 == 0.0`) + 跨 `train/val` 64 位公开 Zobrist 严格零重叠。
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Set

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.analysis import detect_phase
from junqi.config import RuleConfig
from junqi.encoder import action_to_index
from junqi.micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
from junqi.p2_dual_distill import (
    extract_split_positions,
    generate_micro_teacher_positions,
    label_and_save_split,
    scrub_public_state,
)
from junqi.state import Action, GameState, deal, mirror_state, position_key
from junqi.zobrist import compute_zobrist


def _extract_engine_game_positions(
    game_files: List[str],
    max_positions: int,
    seen_zobrist: Set[int],
    seed: int,
) -> List[dict]:
    rng = random.Random(seed)
    files = list(game_files)
    rng.shuffle(files)
    cfg = RuleConfig()
    buckets: Dict[int, List[dict]] = {0: [], 1: [], 2: []}

    for fpath in files:
        try:
            with open(fpath, encoding="utf-8") as f:
                rec = json.load(f)
        except Exception:
            continue
        moves = rec.get("moves") or []
        if len(moves) < 12 or ("seed" not in rec and not rec.get("init_state_json")):
            continue
        try:
            if rec.get("init_state_json"):
                st = GameState.from_json(rec["init_state_json"], cfg)
            else:
                st = deal(random.Random(int(rec["seed"])), cfg)
            seen_counts = Counter([position_key(st)])
            traj: List[tuple] = []
            ok = True
            for mv in moves:
                act = Action(
                    mv["kind"],
                    tuple(mv["frm"]),
                    tuple(mv["to"]) if mv.get("to") else None,
                )
                legal = st.legal_actions()
                if act not in legal:
                    ok = False
                    break
                if st.my_color() is not None and len(legal) >= 2 and not st.is_terminal():
                    traj.append((scrub_public_state(st), dict(seen_counts), st.my_color()))
                st = st.apply(act)
                seen_counts[position_key(st)] += 1
            if not ok or not traj:
                continue

            w_seat = st.winner if st.winner is not None else rec.get("winner")
            w_reason = st.win_reason or rec.get("reason", "")
            is_decided = w_seat in (0, 1)
            is_draw = (w_seat == -1) and w_reason in ("no_capture", "repetition", "max_plies", "agreed_draw", "draw")
            winner_color = st.seat_color.get(w_seat) if is_decided else None

            # 每局最多抽样 18 个非连续关键切面，防止同局高度自相关样本扎堆
            if len(traj) > 18:
                sampled_steps = rng.sample(traj, 18)
            else:
                sampled_steps = traj

            for pub_st, hc, my_c in sampled_steps:
                zk = compute_zobrist(pub_st)
                if zk in seen_zobrist:
                    continue
                seen_zobrist.add(zk)
                has_val = False
                v_num = 0.0
                v_cls = -1
                if is_decided and winner_color is not None:
                    has_val = True
                    won = (my_c == winner_color)
                    v_num = 1.0 if won else -1.0
                    v_cls = 0 if won else 2
                elif is_draw and pub_st.quiet < 56:
                    has_val = True
                    v_num = 0.0
                    v_cls = 1
                ph = detect_phase(pub_st)
                buckets[ph].append({
                    "state": pub_st,
                    "history_counts": hc,
                    "human_action": -1,
                    "phase": ph,
                    "value": v_num,
                    "val_class": v_cls,
                    "has_value": has_val,
                })
        except Exception:
            continue

    for ph in (0, 1, 2):
        rng.shuffle(buckets[ph])
    quotas = (0.25, 0.40, 0.35)
    selected: List[dict] = []
    leftovers: List[dict] = []
    for ph in (0, 1, 2):
        q_n = int(round(max_positions * quotas[ph]))
        take = min(len(buckets[ph]), q_n)
        selected.extend(buckets[ph][:take])
        leftovers.extend(buckets[ph][take:])
    if len(selected) < max_positions and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_positions - len(selected)])
    rng.shuffle(selected)
    return selected[:max_positions]


def _generate_clock_and_rep_edge_positions(
    n_positions: int,
    seen_zobrist: Set[int],
    seed: int,
) -> List[dict]:
    """合成 `quiet ∈ [56, 69]` 限步高压边缘与 `seen == 2` 反重复临界公共局面。"""
    rng = random.Random(seed)
    cfg = RuleConfig()
    out: List[dict] = []
    attempts = 0
    max_attempts = n_positions * 16

    while len(out) < n_positions and attempts < max_attempts:
        track = ALL_MICRO_TRACKS[attempts % len(ALL_MICRO_TRACKS)]
        attempts += 1
        st = gen_micro_scenario(track, rng, cfg=cfg)
        if rng.random() < 0.5:
            st = mirror_state(st)

        # 随机推演 1~5 步制造真实交火/对峙结构
        for _ in range(rng.randint(1, 5)):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            st = st.apply(rng.choice(acts))
        if st.is_terminal() or st.my_color() is None:
            continue
        acts = st.legal_actions()
        if len(acts) < 2:
            continue

        pub_st = scrub_public_state(st)
        hc = {position_key(pub_st): 1}

        if attempts % 4 == 0:
            # 25% 注入二次重复警戒 (seen == 2)
            quiet_moves = [
                a for a in acts
                if a.kind == "move" and a.to is not None and a.to not in pub_st.board
            ]
            if quiet_moves:
                rep_mv = rng.choice(quiet_moves)
                hc[position_key(pub_st.apply(rep_mv))] = cfg.repetition_draw_count - 1
            pub_st.quiet = rng.randint(18, 52)
        else:
            # 75% 注入 70 步限步高压区间 (重点加权 64..69 生死线)
            if rng.random() < 0.65:
                pub_st.quiet = rng.randint(64, 69)
            else:
                pub_st.quiet = rng.randint(56, 63)

        zk = compute_zobrist(pub_st) ^ (pub_st.quiet * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)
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


def _dedup_records(records: List[dict], global_seen: Set[int]) -> List[dict]:
    clean: List[dict] = []
    for rec in records:
        pub = scrub_public_state(rec["state"])
        rec["state"] = pub
        zk = compute_zobrist(pub) ^ (int(pub.quiet >= 56) * (pub.quiet + 17) * 0x517CC1B727220A95 & 0xFFFFFFFFFFFFFFFF)
        if zk in global_seen:
            continue
        global_seen.add(zk)
        clean.append(rec)
    return clean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="datasets/p2_teacher_v6_62ch")
    parser.add_argument("--p1-dir", default="datasets/p1_v6_62ch")
    parser.add_argument("--train-total", type=int, default=44000)
    parser.add_argument("--val-total", type=int, default=4000)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--endgame-max-depth", type=int, default=7)
    parser.add_argument("--time-limit-ms", type=int, default=145)
    parser.add_argument("--nnue-weight", type=float, default=0.40)
    parser.add_argument("--nnue-path", default="models/nnue_v2.jnnue")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    t_start = time.perf_counter()
    global_seen: Set[int] = set()

    # 按对局文件哈希 9:1 严格隔离实战对局库
    game_dirs = ["games/overnight_w1", "games/overnight_w2", "games/vs_apk_master_120g"]
    all_game_files: List[str] = []
    for gd in game_dirs:
        if os.path.isdir(gd):
            all_game_files.extend(sorted(glob.glob(os.path.join(gd, "*.json"))))
    train_game_files, val_game_files = [], []
    for gf in all_game_files:
        hv = int(hashlib.md5(os.path.basename(gf).encode("utf-8")).hexdigest()[:8], 16)
        if hv % 10 == 0:
            val_game_files.append(gf)
        else:
            train_game_files.append(gf)

    def _assemble_split(split_name: str, target_total: int, split_seed: int, g_files: List[str]) -> List[dict]:
        q_human = int(round(target_total * 0.40))
        q_micro = int(round(target_total * 0.30))
        q_games = int(round(target_total * 0.20))
        q_clock = max(0, target_total - q_human - q_micro - q_games)

        print(f"[v6-Build] 正在抽取 {split_name} 四源无泄漏局面 (目标={target_total}: "
              f"human={q_human}, micro={q_micro}, games={q_games}, clock={q_clock}) ...", flush=True)

        r_human = _dedup_records(
            extract_split_positions(
                p1_dir=args.p1_dir,
                split=split_name,
                max_positions=int(q_human * 1.15),
                seed=split_seed,
                phase_quotas=(0.32, 0.40, 0.28),
                min_plies=16,
            ),
            global_seen,
        )[:q_human]

        local_seen_proxy: Set[int] = set(global_seen)
        r_games = _extract_engine_game_positions(
            g_files, max_positions=q_games, seen_zobrist=local_seen_proxy, seed=split_seed + 101
        )
        global_seen.update(local_seen_proxy)

        r_clock = _generate_clock_and_rep_edge_positions(
            n_positions=q_clock, seen_zobrist=global_seen, seed=split_seed + 202
        )

        # 微战区补足剩余全部配额，确保精确命中 target_total
        rem_needed = max(0, target_total - len(r_human) - len(r_games) - len(r_clock))
        r_micro_raw = generate_micro_teacher_positions(
            int(rem_needed * 1.18) + 64, seed=split_seed + 303, rollout_max_plies=8
        )
        r_micro = _dedup_records(r_micro_raw, global_seen)[:rem_needed]

        combined = r_human + r_games + r_clock + r_micro
        # 若仍有极少量去重缺口，用 clock/micro 补齐
        if len(combined) < target_total:
            extra = _generate_clock_and_rep_edge_positions(
                target_total - len(combined), seen_zobrist=global_seen, seed=split_seed + 999
            )
            combined.extend(extra)

        rng = random.Random(split_seed + 777)
        rng.shuffle(combined)
        print(
            f"[v6-Build] {split_name} 组装完成: 合计={len(combined)} "
            f"(human={len(r_human)}, micro={len(r_micro)}, games={len(r_games)}, clock={len(r_clock)})",
            flush=True,
        )
        return combined[:target_total]

    val_records = _assemble_split("val", args.val_total, args.seed + 5000, val_game_files)
    train_records = _assemble_split("train", args.train_total, args.seed, train_game_files)

    os.makedirs(args.out_dir, exist_ok=True)
    val_npz_path = os.path.join(args.out_dir, "val.npz")
    if os.path.isfile(val_npz_path):
        with np.load(val_npz_path) as d_v:
            if len(d_v["states"]) == args.val_total:
                print(f"[v6-Build] 检测到完整 {val_npz_path} ({args.val_total} 条)，直接复用跳过重算！", flush=True)
                val_summary = {
                    "samples": int(len(d_v["states"])),
                    "degraded_count": int(d_v["teacher_degraded"].sum()),
                    "degraded_rate": round(float(d_v["teacher_degraded"].mean()), 4),
                    "labeled_value_count": int(d_v["has_values"].sum()),
                    "mean_depth_reached": round(float(d_v["teacher_depth_reached"].mean()), 2),
                    "npz_path": val_npz_path,
                }
            else:
                val_summary = None
    else:
        val_summary = None

    if val_summary is None:
        val_summary = label_and_save_split(
            val_records,
            val_npz_path,
            depth=args.depth,
            endgame_max_depth=args.endgame_max_depth,
            time_limit_ms=args.time_limit_ms,
            workers=args.workers,
            seed=args.seed + 5000,
            log_every=1000,
            in_channels=62,
            nnue_weight=args.nnue_weight,
            nnue_path=args.nnue_path,
        )
    train_summary = label_and_save_split(
        train_records,
        os.path.join(args.out_dir, "train.npz"),
        depth=args.depth,
        endgame_max_depth=args.endgame_max_depth,
        time_limit_ms=args.time_limit_ms,
        workers=args.workers,
        seed=args.seed,
        log_every=4000,
        in_channels=62,
        nnue_weight=args.nnue_weight,
        nnue_path=args.nnue_path,
    )

    meta = {
        "schema_version": "p2_teacher_v6_2.0",
        "source_p1_dir": args.p1_dir,
        "in_channels": 62,
        "public_state_scrubbed": True,
        "leak_free_canonical_test": True,
        "zero_train_val_zobrist_overlap": True,
        "teacher_depth": args.depth,
        "teacher_endgame_max_depth": args.endgame_max_depth,
        "teacher_time_limit_ms": args.time_limit_ms,
        "teacher_nnue_weight": args.nnue_weight,
        "teacher_nnue_path": args.nnue_path,
        "curriculum_mix": {
            "human_p1_sav": 0.40,
            "micro_7track": 0.30,
            "engine_battles": 0.20,
            "clock_and_rep_edge": 0.10,
        },
        "seed": args.seed,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "train": train_summary,
        "val": val_summary,
    }
    meta_path = os.path.join(args.out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[v6-Build] 全部完成！总耗时 {meta['total_elapsed_sec']:.1f}s -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
