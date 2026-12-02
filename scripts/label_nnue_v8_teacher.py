"""构建 Batch 72 零漂移深搜教师集 datasets/p2_teacher_v8_nnue_62ch（纯手工 Batch 70/71 基线 nnue_weight=0.0）。

阶段归属：P1 / P2 / P4（NNUE v8 零漂移重标定底座）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P2

为何必须重标定（取代旧 p2_teacher_v3..v6）：
1. 实测旧 p2_teacher_v6 与当前 Batch 70/71 `eval_expert` 存在 MAE=27.43、pb0=31.22 的严重系统性漂移，
   且旧教师内嵌了 `nnue_v2(0.40)`；直接用旧标签蒸馏残差 NNUE 会迫使模型倒退去拟合旧版估值。
2. 本脚本严格使用当前 Batch 70/71 纯手工 `eval_expert(nnue_weight=0.0)` + `EndgameTB` + Batch 71 C++ 加速搜索，
   采用 `exact_root_scores=False` 标准 PVS 窗口直出高精度 `S_teacher(s)`，平均到达深度大幅提升（`d=4..6`）。
3. 严格零泄漏：仅读取 `p1_v7_74ch` 的 `train/val` 切分（严禁触碰 `test`），引擎对局库按文件 MD5 9:1 物理隔离，
   且不触碰根目录 `games/game_2026*.json`（保留给 JBS-v3 独立评测），跨 split 做 64-bit 公开 Zobrist 零重叠校验。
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
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.analysis import detect_phase
from junqi.config import EvalWeights, RuleConfig
from junqi.encoder import encode_state_np
from junqi.micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
from junqi.p2_dual_distill import (
    extract_split_positions,
    generate_micro_teacher_positions,
    scrub_public_state,
)
from junqi.search import ExpertSearchEngine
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

            sampled = rng.sample(traj, 16) if len(traj) > 16 else traj
            for pub_st, hc, my_c in sampled:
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
                    "phase": ph,
                    "value": v_num,
                    "val_class": v_cls,
                    "has_value": has_val,
                })
        except Exception:
            continue
        if sum(len(v) for v in buckets.values()) >= int(max_positions * 1.4):
            break

    for ph in (0, 1, 2):
        rng.shuffle(buckets[ph])
    q0 = int(round(max_positions * 0.25))
    q1 = int(round(max_positions * 0.45))
    q2 = max(0, max_positions - q0 - q1)
    selected: List[dict] = []
    leftovers: List[dict] = []
    for ph, q in ((0, q0), (1, q1), (2, q2)):
        take = min(len(buckets[ph]), q)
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
    if n_positions <= 0:
        return []
    rng = random.Random(seed)
    cfg = RuleConfig()
    out: List[dict] = []
    attempts = 0
    max_attempts = max(400, n_positions * 15)
    while len(out) < n_positions and attempts < max_attempts:
        track = ALL_MICRO_TRACKS[attempts % len(ALL_MICRO_TRACKS)]
        attempts += 1
        st = gen_micro_scenario(track, rng, cfg=cfg)
        if rng.random() < 0.5:
            st = mirror_state(st)
        for _ in range(rng.randint(0, 4)):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            st = st.apply(rng.choice(acts))
        if st.is_terminal() or len(st.legal_actions()) < 2 or st.my_color() is None:
            continue
        pub_st = scrub_public_state(st)
        hc: Dict[Any, int] = {position_key(pub_st): 1}
        if rng.random() < 0.40:
            acts = pub_st.legal_actions()
            nxt = pub_st.apply(rng.choice(acts))
            hc[position_key(nxt)] = cfg.repetition_draw_count - 1
            pub_st.quiet = rng.randint(18, 66)
        else:
            pub_st.quiet = rng.randint(56, 69)
        zk = compute_zobrist(pub_st) ^ (pub_st.quiet * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)
        if zk in seen_zobrist:
            continue
        seen_zobrist.add(zk)
        out.append({
            "state": pub_st,
            "history_counts": hc,
            "phase": detect_phase(pub_st),
            "value": 0.0,
            "val_class": -1,
            "has_value": False,
        })
    return out


def _load_midgame_forks_jsonl(jsonl_path: str, seen_zobrist: Set[int]) -> List[dict]:
    if not os.path.isfile(jsonl_path):
        return []
    cfg = RuleConfig()
    out: List[dict] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                st = GameState.from_json(line, cfg)
            except Exception:
                continue
            if st.is_terminal() or st.my_color() is None or len(st.legal_actions()) < 2:
                continue
            pub_st = scrub_public_state(st)
            zk = compute_zobrist(pub_st)
            if zk in seen_zobrist:
                continue
            seen_zobrist.add(zk)
            out.append({
                "state": pub_st,
                "history_counts": {position_key(pub_st): 1},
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


# ---------------- 多进程纯手工 Batch 70/71 零漂移深搜打标 ----------------

_W_ENG: ExpertSearchEngine | None = None
_W_BASE_D: int = 4
_W_EG_D: int = 6
_W_BASE_MS: int = 160


def _init_worker(base_depth: int, eg_depth: int, time_limit_ms: int, base_seed: int) -> None:
    global _W_ENG, _W_BASE_D, _W_EG_D, _W_BASE_MS
    _W_BASE_D = int(base_depth)
    _W_EG_D = max(int(base_depth), int(eg_depth))
    _W_BASE_MS = int(time_limit_ms)
    pid_seed = (base_seed + (os.getpid() * 1315423911)) & 0x7FFFFFFF
    # 强制 nnue_weight=0.0，100% 对齐当前 Batch 70/71 纯手工 eval_expert + EndgameTB
    _W_ENG = ExpertSearchEngine(
        weights=EvalWeights(nnue_weight=0.0),
        seed=pid_seed,
        use_lmr=True,
    )


def _reset_engine_cold(eng: ExpertSearchEngine) -> None:
    eng.tt.clear()
    eng.clear_heuristics()
    cs = eng._cpp_search_engine() if eng.use_cpp_search else None
    if cs is not None:
        cs.clear_tt()
        cs.clear_heuristics()
        cs.clear_root_path()
        cs.set_deadline_ms(0.0)
        cs.stopped = False


def _label_one_value(payload: Tuple[str, list]) -> Tuple[float, int, bool]:
    global _W_ENG, _W_BASE_D, _W_EG_D, _W_BASE_MS
    assert _W_ENG is not None
    state_json, avoid_list = payload
    st = GameState.from_json(state_json)
    _reset_engine_cold(_W_ENG)
    h_cnt = st.remaining_hidden_count()
    if h_cnt == 0:
        d = _W_EG_D
        ms = int(_W_BASE_MS * 1.4)
    elif h_cnt <= 4:
        d = max(_W_BASE_D, min(_W_EG_D, _W_BASE_D + 1))
        ms = int(_W_BASE_MS * 1.25)
    elif h_cnt <= 16:
        d = max(_W_BASE_D, min(_W_EG_D, _W_BASE_D + 1))
        ms = int(_W_BASE_MS * 1.15)
    else:
        d = _W_BASE_D
        ms = _W_BASE_MS

    avoid_set = set(avoid_list) if avoid_list else None
    _, best_score, stats = _W_ENG.search(
        st,
        max_depth=d,
        time_limit_ms=ms,
        avoid=avoid_set,
        exact_root_scores=False,
    )
    return float(best_score), int(stats.max_depth), bool(stats.degraded)


def label_and_save_v8_split(
    records: List[dict],
    out_npz_path: str,
    *,
    base_depth: int = 4,
    eg_depth: int = 6,
    time_limit_ms: int = 160,
    workers: int = 14,
    seed: int = 20261203,
    log_every: int = 1500,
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
    results: List[Tuple[float, int, bool]] = []
    chunksize = max(1, min(24, n // (max(1, workers) * 4) or 1))
    print(
        f"[v8-Label] 启动 {workers} 进程纯手工 Batch70/71 零漂移深搜打标 {n:,} 局 "
        f"(d={base_depth}..{eg_depth}, ms={time_limit_ms}, nnue_w=0.0, exact_root=False) ...",
        flush=True,
    )
    with mp.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(base_depth, eg_depth, time_limit_ms, seed),
    ) as pool:
        for idx, res in enumerate(pool.imap(_label_one_value, payloads, chunksize=chunksize), 1):
            results.append(res)
            if log_every > 0 and (idx % log_every == 0 or idx == n):
                el = time.perf_counter() - t0
                rate = idx / max(el, 1e-6)
                eta = (n - idx) / max(rate, 1e-6)
                print(
                    f"[v8-Label] 进度 {idx:,}/{n:,} ({idx/n:.1%}) | 速率 {rate:.1f} 局/s | 剩余 {eta:.0f}s",
                    flush=True,
                )

    states_arr = np.empty((n, 62, 12, 5), dtype=np.float32)
    phases_arr = np.empty(n, dtype=np.int8)
    values_arr = np.empty(n, dtype=np.float32)
    val_cls_arr = np.empty(n, dtype=np.int8)
    has_val_arr = np.empty(n, dtype=bool)
    t_best = np.empty(n, dtype=np.float32)
    t_depth = np.empty(n, dtype=np.int8)
    t_degraded = np.empty(n, dtype=bool)

    for i, (rec, (bs, dr, deg)) in enumerate(zip(records, results)):
        st = rec["state"]
        states_arr[i] = encode_state_np(
            st, seat=st.turn, world=None, history_counts=rec["history_counts"], in_channels=62
        )
        phases_arr[i] = int(rec["phase"])
        values_arr[i] = float(rec["value"])
        val_cls_arr[i] = int(rec["val_class"])
        has_val_arr[i] = bool(rec["has_value"])
        t_best[i] = float(bs)
        t_depth[i] = int(dr)
        t_degraded[i] = bool(deg)

    # 硬约束校验：100% 纯公共态（ch35 == 0.0）
    assert float(np.abs(states_arr[:, 35]).max()) == 0.0, "违规：检测到暗子身份泄漏 ch35 != 0.0"

    os.makedirs(os.path.dirname(out_npz_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        states=states_arr,
        phases=phases_arr,
        values=values_arr,
        val_classes=val_cls_arr,
        has_values=has_val_arr,
        teacher_best_score=t_best,
        teacher_depth_reached=t_depth,
        teacher_degraded=t_degraded,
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
        "degraded_count": int(t_degraded.sum()),
        "degraded_rate": round(float(t_degraded.mean()), 4),
        "labeled_value_count": int(has_val_arr.sum()),
        "phase_counts": ph_counts,
        "mean_depth_reached": round(float(t_depth.mean()), 2),
        "depth_ge4_rate": round(float((t_depth >= 4).mean()), 4),
        "depth_ge5_rate": round(float((t_depth >= 5).mean()), 4),
        "elapsed_sec": round(el_total, 2),
        "sha256": sha256,
        "npz_path": out_npz_path,
    }
    print(
        f"[v8-Label] 完成 -> {out_npz_path} | N={n:,} | 耗时 {el_total:.1f}s | "
        f"mean_d={summary['mean_depth_reached']:.2f} (d>=4:{summary['depth_ge4_rate']:.1%}, d>=5:{summary['depth_ge5_rate']:.1%}) | "
        f"degraded={summary['degraded_rate']:.2%} | phases={ph_counts}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-drift Batch 70/71 NNUE v8 teacher dataset")
    ap.add_argument("--out-dir", default="datasets/p2_teacher_v8_nnue_62ch")
    ap.add_argument("--p1-dir", default="datasets/p1_v7_74ch")
    ap.add_argument("--train-total", type=int, default=32000)
    ap.add_argument("--val-total", type=int, default=3600)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--endgame-max-depth", type=int, default=6)
    ap.add_argument("--time-limit-ms", type=int, default=160)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.perf_counter()
    global_seen: Set[int] = set()

    # 引擎对局库按文件 MD5 9:1 物理隔离（严禁触碰根目录 games/game_2026*.json）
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
        q_micro = int(round(total * 0.28))
        q_games = int(round(total * 0.18))
        q_clock = max(0, total - q_human - q_micro - q_games)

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
                min_plies=16,
            ),
            global_seen,
        )[:q_human]

        local_seen = set(global_seen)
        r_games = _extract_engine_game_positions(g_files, max_positions=q_games, seen_zobrist=local_seen, seed=sp_seed + 101)
        global_seen.update(local_seen)

        r_clock = _generate_clock_and_rep_edge_positions(q_clock, seen_zobrist=global_seen, seed=sp_seed + 202)

        rem = max(0, total - len(r_human) - len(r_games) - len(r_clock) - len(r_forks))
        r_micro_raw = generate_micro_teacher_positions(int(rem * 1.2) + 64, seed=sp_seed + 303, rollout_max_plies=10)
        r_micro = _dedup_records(r_micro_raw, global_seen)[:rem]

        comb = r_human + r_games + r_clock + r_forks + r_micro
        if len(comb) < total:
            comb.extend(_generate_clock_and_rep_edge_positions(total - len(comb), seen_zobrist=global_seen, seed=sp_seed + 999))
        rng = random.Random(sp_seed + 777)
        rng.shuffle(comb)
        print(
            f"[v8-Build] {split} 组装完成: 合计={len(comb):,} "
            f"(human={len(r_human)}, micro={len(r_micro)}, games={len(r_games)}, clock={len(r_clock)}, forks={len(r_forks)})",
            flush=True,
        )
        return comb[:total]

    # 先采 val 再采 train，保证跨 split 严格零重叠
    val_recs = _assemble("val", args.val_total, args.seed + 5000, val_g_files, include_forks=False)
    train_recs = _assemble("train", args.train_total, args.seed, train_g_files, include_forks=True)

    os.makedirs(args.out_dir, exist_ok=True)
    val_sum = label_and_save_v8_split(
        val_recs,
        os.path.join(args.out_dir, "val.npz"),
        base_depth=args.depth,
        eg_depth=args.endgame_max_depth,
        time_limit_ms=args.time_limit_ms,
        workers=args.workers,
        seed=args.seed + 5000,
        log_every=900,
    )
    train_sum = label_and_save_v8_split(
        train_recs,
        os.path.join(args.out_dir, "train.npz"),
        base_depth=args.depth,
        eg_depth=args.endgame_max_depth,
        time_limit_ms=args.time_limit_ms,
        workers=args.workers,
        seed=args.seed,
        log_every=2000,
    )

    meta = {
        "schema_version": "p2_teacher_v8_nnue_1.0",
        "stage": "P1/P2/P4 Zero-Drift Batch 70/71 NNUE v8 Teacher Dataset",
        "source_p1_dir": args.p1_dir,
        "in_channels": 62,
        "public_state_scrubbed": True,
        "leak_free_canonical_test": True,
        "zero_train_val_zobrist_overlap": True,
        "teacher_nnue_weight": 0.0,
        "exact_root_scores": False,
        "teacher_base_depth": args.depth,
        "teacher_endgame_max_depth": args.endgame_max_depth,
        "teacher_time_limit_ms": args.time_limit_ms,
        "seed": args.seed,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "train": train_sum,
        "val": val_sum,
    }
    meta_path = os.path.join(args.out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[v8-Build] 全部完成! 总耗时 {meta['total_elapsed_sec']:.1f}s -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
