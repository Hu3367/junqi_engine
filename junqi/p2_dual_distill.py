"""P2 方案 B 校准版：C++ 专家教师离线打标落盘与 Policy-Value 双头协同蒸馏管线。

阶段归属：P2（行为克隆与搜索/价值双头蒸馏）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P2 / §6

核心设计（解决旧版 train_search_distill 的四大结构性缺陷）：
1. 严格数据切分与物理级公共信息隔离（零泄漏）：
   - 仅从 `datasets/p1_v5` 的 `split_files["train"]` 与 `split_files["val"]` 提取实战局面，
     硬拒绝触碰冻结测试集 `test`；
   - 提取后立即调用 `scrub_public_state` 物理抹除棋盘所有未翻暗子的真实底牌（统一替换为占位符），
     从根源上保证教师搜索与学生编码 100% 仅依赖公共信息（`world=None`，channel 35 恒为 0.0）。
2. 离线打标与训练解耦（温度无关原始分持久化）：
   - 按公开 Zobrist 去重并按开/中/残局（30%/35%/35%）均衡分层抽样，避免开局重复盘面浪费算力；
   - 多进程 Worker 常驻复用 C++ `ExpertAgent` 内存并在每局面前执行 Python+C++ 双端冷 TT 清空，
     将精确根动作原始分 `teacher_act_scores` 一次性压缩落盘为 `.npz`，后续调参无需重跑搜索。
3. 方案 B 温度校准与防败着人类锚定：
   - 针对方案 B 百元分制（排长 18 / 连长 24 / 工兵 43 / 司令 140），默认温度校准为 `T=20.0`；
   - 仅当人类实战着法未发生严重战术漏算（距教师最优分 `<= blunder_margin`）时融合 `human_blend`，
     既保留人类开中局布局多样性，又绝不强化人类实战败着。
4. 保持 17 维全局标量旁路锚定 + 解冻主干与空间 Value 残差协同训练：
   - 从 `models/value_v5_scalar.pt` 热启动，若 `value_head[-1]` 为全零则注入 `1e-3` 微小初始化以打通空间梯度；
   - 联合监督 Policy（教师软分布 + 基座 KL 信任域）与 Value（`p1_v5` 官方终局标签 + 教师战术估值 `tanh(score/S)`），
     每轮同时在教师验证集与全量 `p1_v5/val` 上校验，硬防 Value 塌缩或 AUC 退化。
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .analysis import detect_phase
from .config import RuleConfig, SearchConfig
from .dataset import (DEFAULT_P1_DIR, WINNER_CODE_TO_COLOR, check_p1_version,
                      load_list_cfg_metadata, terminal_label_from_meta)
from .encoder import (ACTION_SPACE_SIZE, NUM_CHANNELS, action_to_index,
                      encode_state_np, legal_action_mask)
from .net import JunqiNet
from .replay import SPECIAL_EVENT, board_from_table, cell_rc, parse_sav, replay_sav
from .rules import Rank
from .state import WIN_SCORE, Action, GameState, Piece, position_key
from .train_value_distill import evaluate_value_health, load_p1_arrays
from .zobrist import compute_zobrist

MAX_LEGAL_ACTIONS = 96
DEFAULT_SCHEME_B_TEMPERATURE = 20.0
DEFAULT_TEACHER_VAL_SCALE = 180.0


# ---------------------------------------------------------------- 公共态物理脱敏与冷 TT

def scrub_public_state(state: GameState) -> GameState:
    """物理抹除未翻暗子的真实底牌身份，构造纯公共态副本。

    对 `not pc.revealed` 的格点统一写入占位符 `Piece("r", Rank.GONG, revealed=False)`：
    - `state.remaining_types()` 仅由 `COMPOSITION - 明子 - 阵亡子` 决定，完全不受影响；
    - `legal_actions()`、`encode_state_np(..., world=None)` 与 C++ `ExpertSearch`
      均只读取暗格的位置与 `revealed=False` 标志，完全兼容；
    - 从内存层面彻底阻断任何下游代码意外读取 `.sav` 真实底牌的可能。
    """
    clean_board = {}
    for pos, pc in state.board.items():
        if pc.revealed:
            clean_board[pos] = Piece(pc.color, pc.rank, True)
        else:
            clean_board[pos] = Piece("r", Rank.GONG, False)
    clean_dead = tuple(Piece(pc.color, pc.rank, True) for pc in state.dead)
    out = GameState(
        board=clean_board,
        dead=clean_dead,
        seat_color=dict(state.seat_color),
        turn=state.turn,
        first_flip_done=state.first_flip_done,
        ply=state.ply,
        winner=state.winner,
        win_reason=state.win_reason,
        cfg=state.cfg,
        quiet=state.quiet,
    )
    # 强制重算缓存以防引用源对象缓存
    out._rem_cache = None
    return out


def reset_cold_teacher(agent) -> None:
    """彻底清空 Python 与 C++ 双端置换表及杀手/历史启发式表，确保单局面冷启动可复现。"""
    eng = agent.engine
    eng.tt.clear()
    eng.clear_heuristics()
    cs = eng._cpp_search_engine() if eng.use_cpp_search else None
    if cs is not None:
        cs.clear_tt()
        cs.clear_heuristics()
        cs.clear_root_path()
        cs.set_deadline_ms(0.0)
        cs.stopped = False


# ---------------------------------------------------------------- 从 p1_v5 提取去重分层局面

def _resolve_sav_dir(sav_dir: Optional[str] = None) -> str:
    for cand in (sav_dir, "军旗复盘", "../军旗复盘"):
        if cand and os.path.isdir(cand):
            return cand
    raise FileNotFoundError("未找到 .sav 复盘目录（军旗复盘）")


def extract_split_positions(
    p1_dir: str = DEFAULT_P1_DIR,
    sav_dir: Optional[str] = None,
    split: str = "train",
    max_positions: int = 15000,
    seed: int = 2026,
    phase_quotas: Tuple[float, float, float] = (0.30, 0.35, 0.35),
    min_plies: int = 20,
    max_games: Optional[int] = None,
) -> List[dict]:
    """严格按 `p1_v5/metadata.json` 的对局划分重演 `.sav` 并分层抽取去重公共局面。

    硬约束：严禁传入 `split="test"`，确保冻结测试集零触碰。
    """
    if split not in ("train", "val"):
        raise ValueError(f"严禁从 {split!r} 划分抽取蒸馏样本（仅允许 'train' 或 'val'）")

    meta_path = os.path.join(p1_dir, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"缺少 {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        p1_meta = json.load(f)
    ok, msg = check_p1_version(p1_meta)
    if not ok:
        raise ValueError(msg)

    split_files = (p1_meta.get("split_files") or {}).get(split)
    if not split_files:
        raise ValueError(f"{meta_path} 缺少 split_files[{split!r}] 清单")

    # 额外防泄漏断言：确保与 canonical test 零交集
    test_files = set((p1_meta.get("split_files") or {}).get("test") or [])
    overlap = set(split_files) & test_files
    if overlap:
        raise RuntimeError(f"检测到严重划分泄漏：{split} 与 test 重叠 {len(overlap)} 局！")

    sav_root = _resolve_sav_dir(sav_dir)
    list_cfg_path = os.path.join(sav_root, "list.cfg")
    list_meta_map = load_list_cfg_metadata(list_cfg_path) if os.path.exists(list_cfg_path) else {}

    all_sav_paths = glob.glob(os.path.join(sav_root, "*.sav")) + glob.glob(
        os.path.join(sav_root, "**", "*.sav"), recursive=True
    )
    by_basename = {os.path.basename(p): p for p in sorted(set(all_sav_paths))}

    rng = random.Random(seed)
    ordered_files = list(split_files)
    rng.shuffle(ordered_files)
    if max_games is not None and max_games > 0:
        ordered_files = ordered_files[:max_games]

    cfg = RuleConfig()
    buckets: Dict[int, List[dict]] = {0: [], 1: [], 2: []}
    seen_zobrist: set[int] = set()

    for fname in ordered_files:
        fpath = by_basename.get(fname)
        if fpath is None:
            continue
        try:
            g = parse_sav(fpath)
            g = replay_sav(g, cfg=cfg, check=True)
        except Exception:
            continue
        if not g.replay_ok or len(g.moves) < min_plies:
            continue

        rec_meta = list_meta_map.get(fname)
        if rec_meta is None and fname.endswith(".sav"):
            rec_meta = list_meta_map.get(fname[:-4])

        is_decided = False
        is_draw = False
        final_winner_color: Optional[str] = None
        if rec_meta is not None:
            kind, _ = terminal_label_from_meta(
                int(rec_meta.get("reason_code", 0)),
                int(rec_meta.get("winner", 3)),
            )
            is_decided = kind == "decided"
            is_draw = kind == "draw"
            if is_decided:
                final_winner_color = WINNER_CODE_TO_COLOR.get(int(rec_meta.get("winner", 3)))
        else:
            is_decided = g.winner in (0, 1) and not g.stopped_on_event
            is_draw = g.winner == -1 and not g.stopped_on_event
            if is_decided and g.final_state is not None:
                final_winner_color = g.final_state.seat_color.get(g.winner)

        try:
            board = board_from_table(g.table)
        except Exception:
            continue
        st = GameState(board=board, cfg=cfg)
        seen_counts = Counter([position_key(st)])

        for a, b, c in g.moves:
            if (a, b, c) == SPECIAL_EVENT:
                break
            if a == b and c == 1:
                act = Action("flip", cell_rc(a))
            elif a != b and c in (1, 3):
                act = Action("move", cell_rc(a), cell_rc(b))
            else:
                break

            legal_acts = st.legal_actions()
            if act not in legal_acts:
                break

            # 跳过 ply=0 未定色对称初盘（所有对局全同且无确定阵营归属）及单合法动作强制步
            my_color = st.my_color()
            if my_color is not None and len(legal_acts) >= 2 and not st.is_terminal():
                pub_st = scrub_public_state(st)
                z_key = compute_zobrist(pub_st)
                if z_key not in seen_zobrist:
                    seen_zobrist.add(z_key)
                    has_val = False
                    target_val = 0.0
                    val_class = -1
                    if is_decided and final_winner_color is not None:
                        has_val = True
                        won = (my_color == final_winner_color)
                        val_class = 0 if won else 2
                        target_val = 1.0 if won else -1.0
                    elif is_draw:
                        has_val = True
                        val_class = 1
                        target_val = 0.0

                    ph = detect_phase(pub_st)
                    buckets[ph].append({
                        "state": pub_st,
                        "history_counts": dict(seen_counts),
                        "human_action": action_to_index(act),
                        "phase": ph,
                        "value": target_val,
                        "val_class": val_class,
                        "has_value": has_val,
                    })

            st = st.apply(act)
            seen_counts[position_key(st)] += 1

    # 按阶段配额均衡分层采样，若某阶段不足则由其余阶段补齐缺口
    for ph in (0, 1, 2):
        rng.shuffle(buckets[ph])

    targets_n = [
        int(round(max_positions * phase_quotas[0])),
        int(round(max_positions * phase_quotas[1])),
    ]
    targets_n.append(max(0, max_positions - sum(targets_n)))

    selected: List[dict] = []
    leftovers: List[dict] = []
    for ph in (0, 1, 2):
        take = min(len(buckets[ph]), targets_n[ph])
        selected.extend(buckets[ph][:take])
        leftovers.extend(buckets[ph][take:])

    if len(selected) < max_positions and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_positions - len(selected)])

    rng.shuffle(selected)
    return selected


def generate_micro_teacher_positions(
    n_positions: int,
    *,
    seed: int = 2026,
    rollout_max_plies: int = 8,
) -> List[dict]:
    """从原生 12×5 四大微战区沙盒采样并推演去重公共局面（借鉴 CDC 残局真值库蒸馏）。

    50% 样本取微战区起始阵型，50% 样本经 C++ Expert(d=2) 推演 1~8 手进入攻防中段，
    全部经 `scrub_public_state` 脱敏，保证零暗子底牌泄漏与 50 子编制守恒。
    """
    if n_positions <= 0:
        return []
    from .ai import ExpertAgent
    from .micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
    from .state import mirror_state

    rng = random.Random(seed)
    cfg = RuleConfig()
    stepper = ExpertAgent(SearchConfig(depth=2, time_limit_ms=60), seed=seed + 77)
    seen_zobrist: set[int] = set()
    records: List[dict] = []
    attempts = 0
    max_attempts = max(200, n_positions * 12)

    while len(records) < n_positions and attempts < max_attempts:
        track = ALL_MICRO_TRACKS[attempts % len(ALL_MICRO_TRACKS)]
        attempts += 1
        st = gen_micro_scenario(track, rng, cfg=cfg)
        if rng.random() < 0.5:
            st = mirror_state(st)
        seen_counts = Counter([position_key(st)])

        n_steps = 0 if (attempts % 2 == 1) else rng.randint(1, max(1, rollout_max_plies))
        for _ in range(n_steps):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            avoid_set = {k for k, c in seen_counts.items() if c >= cfg.repetition_draw_count - 1}
            if rng.random() < 0.25:
                mv = rng.choice(acts)
            else:
                reset_cold_teacher(stepper)
                mv = stepper.select_action(st, avoid=avoid_set) or acts[0]
            st = st.apply(mv)
            seen_counts[position_key(st)] += 1

        if st.is_terminal() or len(st.legal_actions()) < 2 or st.my_color() is None:
            continue

        pub_st = scrub_public_state(st)
        z_key = compute_zobrist(pub_st)
        if z_key in seen_zobrist:
            continue
        seen_zobrist.add(z_key)
        records.append({
            "state": pub_st,
            "history_counts": dict(seen_counts),
            "human_action": -1,
            "phase": detect_phase(pub_st),
            "value": 0.0,
            "val_class": -1,
            "has_value": False,
        })

    rng.shuffle(records)
    return records


# ---------------------------------------------------------------- 多进程 C++ 教师精确打标

_WORKER_AGENT = None
_WORKER_BASE_DEPTH = 4
_WORKER_ENDGAME_MAX_DEPTH = 4


def _init_label_worker(
    depth: int,
    endgame_max_depth: int,
    time_limit_ms: int,
    base_seed: int,
    nnue_weight: float = 0.0,
    nnue_path: Optional[str] = None,
) -> None:
    global _WORKER_AGENT, _WORKER_BASE_DEPTH, _WORKER_ENDGAME_MAX_DEPTH
    from .ai import ExpertAgent
    from .config import EvalWeights
    _WORKER_BASE_DEPTH = int(depth)
    _WORKER_ENDGAME_MAX_DEPTH = max(int(depth), int(endgame_max_depth))
    if nnue_weight > 0.0:
        from .nnue import ensure_default_nnue_loaded, load_global_nnue_dual
        if nnue_path and os.path.isfile(nnue_path):
            load_global_nnue_dual(nnue_path)
        else:
            ensure_default_nnue_loaded()
    pid_seed = (base_seed + (os.getpid() * 1315423911)) & 0x7FFFFFFF
    eng_w = EvalWeights(nnue_weight=float(nnue_weight)) if nnue_weight > 0.0 else None
    _WORKER_AGENT = ExpertAgent(
        SearchConfig(depth=_WORKER_BASE_DEPTH, time_limit_ms=time_limit_ms),
        weights=eng_w,
        seed=pid_seed,
    )


def _adaptive_teacher_depth(st: GameState, base_depth: int, endgame_max_depth: int) -> int:
    """少暗子/零暗子残局自动加深搜索视界：无机会节点爆炸时 C++ 可在同等毫秒预算内搜穿 6~9 层杀棋。"""
    eg_d = max(base_depth, endgame_max_depth)
    if eg_d <= base_depth:
        return base_depth
    h_cnt = len(st.hidden_positions())
    if h_cnt == 0:
        return eg_d
    if h_cnt <= 2:
        return max(base_depth, min(eg_d, base_depth + 2))
    return base_depth


def _label_one_position(payload) -> Tuple[List[Tuple[int, float]], float, int, bool]:
    """在已脱敏的纯公共局面上运行冷 TT 精确根搜索，返回原始动作分表与统计。"""
    global _WORKER_AGENT, _WORKER_BASE_DEPTH, _WORKER_ENDGAME_MAX_DEPTH
    if isinstance(payload, tuple):
        state_json, avoid_list = payload
        avoid_set = set(avoid_list) if avoid_list else None
    else:
        state_json = payload
        avoid_set = None
    st = GameState.from_json(state_json)
    reset_cold_teacher(_WORKER_AGENT)
    _WORKER_AGENT.cfg.depth = _adaptive_teacher_depth(st, _WORKER_BASE_DEPTH, _WORKER_ENDGAME_MAX_DEPTH)
    acts = st.legal_actions()
    scored, stats = _WORKER_AGENT.choose_actions(st, topn=len(acts), avoid=avoid_set, return_stats=True)
    pairs: List[Tuple[int, float]] = []
    for a, s in scored:
        idx = action_to_index(a)
        if idx >= 0:
            pairs.append((idx, float(s)))
    best_s = float(scored[0][1]) if scored else 0.0
    return pairs, best_s, int(stats.max_depth), bool(stats.degraded)


def label_and_save_split(
    records: List[dict],
    out_npz_path: str,
    *,
    depth: int = 4,
    endgame_max_depth: Optional[int] = None,
    time_limit_ms: int = 400,
    workers: int = 0,
    seed: int = 2026,
    log_every: int = 500,
    in_channels: int = NUM_CHANNELS,
    nnue_weight: float = 0.0,
    nnue_path: Optional[str] = None,
) -> dict:
    """对提取的公共局面列表执行 C++ 教师精确打标并压缩保存为温度无关的 `.npz`。"""
    n = len(records)
    if n == 0:
        raise ValueError("待打标局面列表为空")

    eg_depth = max(int(depth), int(endgame_max_depth)) if endgame_max_depth is not None else int(depth)
    t0 = time.perf_counter()
    results: List[Tuple[List[Tuple[int, float]], float, int, bool]] = []

    def _extract_avoid_list(rec: dict) -> list:
        hc = rec.get("history_counts") or {}
        st_cfg = rec["state"].cfg
        rep_lim = getattr(st_cfg, "repetition_draw_count", 3)
        if rep_lim <= 1 or not hc:
            return []
        return [k for k, cnt in hc.items() if cnt >= rep_lim - 1]

    if workers and workers > 1 and n >= 8:
        import multiprocessing as mp
        payloads = [(rec["state"].to_json(), _extract_avoid_list(rec)) for rec in records]
        chunksize = max(1, min(16, n // (workers * 4) or 1))
        print(f"[P2-Label] 启动 {workers} 个并行 C++ 教师进程打标 {n} 个去重公共局面 "
              f"(depth={depth}, eg_max_d={eg_depth}, budget={time_limit_ms}ms, "
              f"nnue_w={nnue_weight:.2f}, in_ch={in_channels}) ...", flush=True)
        with mp.Pool(
            processes=workers,
            initializer=_init_label_worker,
            initargs=(depth, eg_depth, time_limit_ms, seed, nnue_weight, nnue_path),
        ) as pool:
            for idx, res in enumerate(pool.imap(_label_one_position, payloads, chunksize=chunksize), 1):
                results.append(res)
                if log_every > 0 and (idx % log_every == 0 or idx == n):
                    elapsed = time.perf_counter() - t0
                    rate = idx / max(elapsed, 1e-6)
                    eta = (n - idx) / max(rate, 1e-6)
                    print(f"[P2-Label] 进度 {idx}/{n} ({idx / n:.1%}) | "
                          f"速率 {rate:.1f} 局/s | 预计剩余 {eta:.0f}s", flush=True)
    else:
        from .ai import ExpertAgent
        from .config import EvalWeights
        if nnue_weight > 0.0:
            from .nnue import ensure_default_nnue_loaded, load_global_nnue_dual
            if nnue_path and os.path.isfile(nnue_path):
                load_global_nnue_dual(nnue_path)
            else:
                ensure_default_nnue_loaded()
        eng_w = EvalWeights(nnue_weight=float(nnue_weight)) if nnue_weight > 0.0 else None
        agent = ExpertAgent(SearchConfig(depth=depth, time_limit_ms=time_limit_ms), weights=eng_w, seed=seed)
        for idx, rec in enumerate(records, 1):
            st = rec["state"]
            av_lst = _extract_avoid_list(rec)
            reset_cold_teacher(agent)
            agent.cfg.depth = _adaptive_teacher_depth(st, depth, eg_depth)
            acts = st.legal_actions()
            scored, stats = agent.choose_actions(
                st, topn=len(acts), avoid=set(av_lst) if av_lst else None, return_stats=True
            )
            pairs = [(action_to_index(a), float(s)) for a, s in scored if action_to_index(a) >= 0]
            best_s = float(scored[0][1]) if scored else 0.0
            results.append((pairs, best_s, int(stats.max_depth), bool(stats.degraded)))
            if log_every > 0 and (idx % log_every == 0 or idx == n):
                elapsed = time.perf_counter() - t0
                print(f"[P2-Label] 单进程进度 {idx}/{n} ({elapsed:.1f}s)", flush=True)

    eff_ch = max(int(in_channels), NUM_CHANNELS)
    states_arr = np.empty((n, eff_ch, 12, 5), dtype=np.float32)
    masks_arr = np.zeros((n, ACTION_SPACE_SIZE), dtype=bool)
    human_acts = np.empty(n, dtype=np.int16)
    phases_arr = np.empty(n, dtype=np.int8)
    values_arr = np.empty(n, dtype=np.float32)
    val_cls_arr = np.empty(n, dtype=np.int8)
    has_val_arr = np.empty(n, dtype=bool)

    t_indices = np.full((n, MAX_LEGAL_ACTIONS), -1, dtype=np.int16)
    t_scores = np.zeros((n, MAX_LEGAL_ACTIONS), dtype=np.float32)
    t_best = np.zeros(n, dtype=np.float32)
    t_depth = np.zeros(n, dtype=np.int8)
    t_degraded = np.zeros(n, dtype=bool)
    spreads: List[float] = []

    for i, (rec, (pairs, best_s, d_reach, deg)) in enumerate(zip(records, results)):
        st = rec["state"]
        # 严格编码纯公共态（world=None -> channel 35 == 0.0）
        states_arr[i] = encode_state_np(
            st, seat=st.turn, world=None, history_counts=rec["history_counts"],
            in_channels=eff_ch,
        )
        masks_arr[i] = legal_action_mask(st)
        human_acts[i] = int(rec["human_action"])
        phases_arr[i] = int(rec["phase"])
        values_arr[i] = float(rec["value"])
        val_cls_arr[i] = int(rec["val_class"])
        has_val_arr[i] = bool(rec["has_value"])

        k = min(len(pairs), MAX_LEGAL_ACTIONS)
        for j in range(k):
            t_indices[i, j] = int(pairs[j][0])
            t_scores[i, j] = float(pairs[j][1])
        t_best[i] = float(best_s)
        t_depth[i] = int(d_reach)
        t_degraded[i] = bool(deg)
        if k >= 2:
            clipped = np.clip([p[1] for p in pairs[:k]], -WIN_SCORE, WIN_SCORE)
            spreads.append(float(np.max(clipped) - np.median(clipped)))

    assert float(np.abs(states_arr[:, 35]).max()) == 0.0, "致命违规：蒸馏张量第 35 通道必须恒为 0.0！"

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
        teacher_act_indices=t_indices,
        teacher_act_scores=t_scores,
        teacher_best_score=t_best,
        teacher_depth_reached=t_depth,
        teacher_degraded=t_degraded,
    )

    h = hashlib.sha256()
    with open(out_npz_path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)

    elapsed_total = time.perf_counter() - t0
    phase_cnt = Counter(int(x) for x in phases_arr)
    summary = {
        "samples": n,
        "degraded_count": int(t_degraded.sum()),
        "degraded_rate": round(float(t_degraded.mean()), 4),
        "labeled_value_count": int(has_val_arr.sum()),
        "phase_counts": {
            "opening": phase_cnt.get(0, 0),
            "midgame": phase_cnt.get(1, 0),
            "endgame": phase_cnt.get(2, 0),
        },
        "median_spread": round(float(np.median(spreads)) if spreads else 0.0, 2),
        "mean_depth_reached": round(float(t_depth.mean()), 2),
        "elapsed_sec": round(elapsed_total, 2),
        "sha256": h.hexdigest(),
        "npz_path": out_npz_path,
    }
    return summary


def build_teacher_dataset(
    out_dir: str = "datasets/p2_teacher_v1",
    p1_dir: str = DEFAULT_P1_DIR,
    sav_dir: Optional[str] = None,
    train_states: int = 15000,
    val_states: int = 2000,
    depth: int = 4,
    endgame_max_depth: int = 8,
    micro_ratio: float = 0.0,
    time_limit_ms: int = 400,
    workers: int = 0,
    seed: int = 2026,
    max_games: Optional[int] = None,
    in_channels: int = NUM_CHANNELS,
) -> dict:
    """构建完整的 P2 离线教师打标数据集（train.npz + val.npz + metadata.json）。

    支持 `micro_ratio ∈ [0, 1]` 混合注入原生 12×5 微战区局面，并对少暗子残局启用 `endgame_max_depth` 深搜。
    """
    os.makedirs(out_dir, exist_ok=True)
    mr = max(0.0, min(0.95, float(micro_ratio)))
    tr_micro_n = int(round(train_states * mr))
    tr_real_n = max(0, train_states - tr_micro_n)
    va_micro_n = int(round(val_states * mr))
    va_real_n = max(0, val_states - va_micro_n)

    print(
        f"[P2-Dataset] 构建公共态打标集 (train={tr_real_n}实战+{tr_micro_n}微战区, "
        f"val={va_real_n}实战+{va_micro_n}微战区, d={depth}->{endgame_max_depth}, in_ch={in_channels}) ...",
        flush=True,
    )
    train_recs: List[dict] = []
    val_recs: List[dict] = []
    if tr_real_n > 0:
        train_recs.extend(extract_split_positions(
            p1_dir=p1_dir, sav_dir=sav_dir, split="train",
            max_positions=tr_real_n, seed=seed, max_games=max_games,
        ))
    if tr_micro_n > 0:
        train_recs.extend(generate_micro_teacher_positions(tr_micro_n, seed=seed + 50001))
    random.Random(seed + 11).shuffle(train_recs)

    if va_real_n > 0:
        val_recs.extend(extract_split_positions(
            p1_dir=p1_dir, sav_dir=sav_dir, split="val",
            max_positions=va_real_n, seed=seed + 1, max_games=max_games,
        ))
    if va_micro_n > 0:
        val_recs.extend(generate_micro_teacher_positions(va_micro_n, seed=seed + 90001))
    random.Random(seed + 13).shuffle(val_recs)

    train_info = label_and_save_split(
        train_recs, os.path.join(out_dir, "train.npz"),
        depth=depth, endgame_max_depth=endgame_max_depth,
        time_limit_ms=time_limit_ms, workers=workers, seed=seed,
        in_channels=in_channels,
    )
    val_info = label_and_save_split(
        val_recs, os.path.join(out_dir, "val.npz"),
        depth=depth, endgame_max_depth=endgame_max_depth,
        time_limit_ms=time_limit_ms, workers=workers, seed=seed + 100000,
        in_channels=in_channels,
    )

    meta = {
        "schema_version": "p2_teacher_1.2",
        "source_p1_dir": p1_dir,
        "in_channels": int(in_channels),
        "micro_ratio": mr,
        "public_state_scrubbed": True,
        "leak_free_canonical_test": True,
        "teacher_depth": depth,
        "teacher_endgame_max_depth": endgame_max_depth,
        "teacher_time_limit_ms": time_limit_ms,
        "seed": seed,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train": train_info,
        "val": val_info,
    }
    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[P2-Dataset] 完成！元数据已写入 {meta_path}", flush=True)
    return meta


# ---------------------------------------------------------------- 方案 B 软分布与双头协同训练

def build_soft_policy_targets(
    act_indices: np.ndarray,
    act_scores: np.ndarray,
    masks: np.ndarray,
    human_actions: np.ndarray,
    degraded: np.ndarray,
    *,
    temperature: float = DEFAULT_SCHEME_B_TEMPERATURE,
    tac_min_spread: float = 12.0,
    human_blend: float = 0.20,
    blunder_margin: float = 28.0,
    flat_sample_weight: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """由温度无关的原始根分值构造方案 B 软策略目标与样本置信权重。

    返回: `(pi_targets [N, 3650], sample_weights [N], teacher_top1 [N])`
    - 败着过滤：当人类动作得分低于教师最优分超过 `blunder_margin`（如白丢连/营/工兵）时，
      强制令该样本的 `human_blend = 0`，绝不把人类战术漏算混入监督目标；
    - 平坦局面降权：当 `max - median < tac_min_spread`（如开局对称翻子）时，不强推均匀分布，
      而是降低样本权重为 `flat_sample_weight` 并适度保留非败着人类偏好。
    """
    n = len(masks)
    pi_targets = np.zeros((n, ACTION_SPACE_SIZE), dtype=np.float32)
    sample_weights = np.zeros(n, dtype=np.float32)
    teacher_top1 = np.full(n, -1, dtype=np.int64)
    temp = max(float(temperature), 1e-4)

    for i in range(n):
        valid = act_indices[i] >= 0
        idxs = act_indices[i, valid].astype(np.int64)
        raw_s = act_scores[i, valid].astype(np.float64)
        h_act = int(human_actions[i])

        if len(idxs) == 0:
            m = masks[i]
            cnt = int(m.sum())
            if cnt > 0:
                pi_targets[i, m] = 1.0 / cnt
            continue

        clipped = np.clip(raw_s, -WIN_SCORE, WIN_SCORE)
        max_s = float(clipped.max())
        best_pos = int(np.argmax(clipped))
        teacher_top1[i] = int(idxs[best_pos])

        if bool(degraded[i]):
            # 超时降级样本不纳入教师软策略损失
            sample_weights[i] = 0.0
            pi_targets[i, teacher_top1[i]] = 1.0
            continue

        shifted = clipped - max_s
        # 当教师已搜出强制杀棋 (max_s >= WIN_SCORE*0.5) 时，每 1.0 分对应快 1 步杀棋 (WIN_SCORE - ply)，
        # 自动收紧软化温度至 0.8 以精准教会 Policy 头“优先走最短杀棋、拒绝铁道空滑绕圈”
        eff_temp = 0.8 if max_s >= WIN_SCORE * 0.5 else temp
        exps = np.exp(np.clip(shifted / eff_temp, -60.0, 0.0))
        probs = exps / exps.sum()

        pi_t = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
        pi_t[idxs] = probs.astype(np.float32)

        # 检查人类着法是否属于非败着（在教师分值容差内）
        h_ok = False
        if 0 <= h_act < ACTION_SPACE_SIZE and masks[i, h_act]:
            match = np.where(idxs == h_act)[0]
            if len(match) > 0 and (max_s - float(clipped[match[0]])) <= blunder_margin:
                h_ok = True

        spread = float(max_s - np.median(clipped)) if len(clipped) >= 2 else 0.0
        is_sharp_mate = (max_s >= WIN_SCORE * 0.5 and len(clipped) >= 2 and (max_s - float(clipped.min())) >= 1.0)
        if spread >= tac_min_spread or is_sharp_mate:
            sample_weights[i] = 1.0
            hb = float(human_blend) if h_ok else 0.0
        else:
            sample_weights[i] = float(flat_sample_weight)
            hb = min(0.50, float(human_blend) * 2.0) if h_ok else 0.0

        if hb > 0.0:
            pi_t *= (1.0 - hb)
            pi_t[h_act] += hb
        pi_targets[i] = pi_t

    return pi_targets, sample_weights, teacher_top1


def train_dual_distill(
    teacher_dir: str = "datasets/p2_teacher_v1",
    p1_dir: str = DEFAULT_P1_DIR,
    base_model: str = "models/value_v5_scalar.pt",
    out_path: str = "models/dual_distill_v1.pt",
    *,
    epochs: int = 16,
    batch_size: int = 256,
    backbone_lr: float = 1e-4,
    policy_lr: float = 3e-4,
    value_lr: float = 1e-4,
    scalar_lr: float = 1e-5,
    weight_decay: float = 1e-4,
    value_head_wd: float = 2e-3,
    temperature: float = DEFAULT_SCHEME_B_TEMPERATURE,
    tac_min_spread: float = 12.0,
    human_blend: float = 0.20,
    anchor_weight: float = 0.15,
    value_loss_weight: float = 0.60,
    teacher_val_blend: float = 0.35,
    teacher_val_scale: float = DEFAULT_TEACHER_VAL_SCALE,
    aux_weight: float = 0.10,
    patience: int = 5,
    seed: int = 2026,
    device: Optional[str] = None,
    in_channels: Optional[int] = None,
    num_blocks: Optional[int] = None,
    channels: Optional[int] = None,
) -> dict:
    """在离线 C++ 教师数据集上执行 Policy-Value 双头协同蒸馏，并在 p1_v5/val 上严格选型。"""
    if os.path.abspath(out_path) == os.path.abspath("models/best.pt"):
        raise ValueError("违反 AGENTS.md 硬约束：蒸馏脚本严禁直接覆盖 models/best.pt！")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    with np.load(os.path.join(teacher_dir, "train.npz")) as tr_npz:
        tr_pi, tr_w, tr_top1 = build_soft_policy_targets(
            tr_npz["teacher_act_indices"], tr_npz["teacher_act_scores"],
            tr_npz["masks"], tr_npz["human_actions"], tr_npz["teacher_degraded"],
            temperature=temperature, tac_min_spread=tac_min_spread, human_blend=human_blend,
        )
        tr_states = tr_npz["states"].copy()
        tr_masks = tr_npz["masks"].copy()
        tr_has_v = tr_npz["has_values"].astype(bool).copy()
        tr_v_cls = tr_npz["val_classes"].astype(np.int64).copy()
        tr_v_raw = tr_npz["values"].astype(np.float32).copy()
        tr_t_val = np.tanh(
            np.clip(tr_npz["teacher_best_score"].astype(np.float64), -WIN_SCORE, WIN_SCORE)
            / max(teacher_val_scale, 1.0)
        ).astype(np.float32)
        tr_non_deg = (~tr_npz["teacher_degraded"].astype(bool)).copy()

    with np.load(os.path.join(teacher_dir, "val.npz")) as va_npz:
        va_pi, va_w, va_top1 = build_soft_policy_targets(
            va_npz["teacher_act_indices"], va_npz["teacher_act_scores"],
            va_npz["masks"], va_npz["human_actions"], va_npz["teacher_degraded"],
            temperature=temperature, tac_min_spread=tac_min_spread, human_blend=0.0,
        )
        va_states = va_npz["states"].copy()
        va_masks = va_npz["masks"].copy()
        va_human = va_npz["human_actions"].astype(np.int64).copy()
        va_non_deg = (~va_npz["teacher_degraded"].astype(bool)).copy()

    # 加载 p1_v5/val 全量客观终局集，用于守卫 Value 头绝不退化或塌缩
    p1_val = load_p1_arrays(p1_dir, "val")

    eff_in = int(in_channels) if in_channels is not None else int(tr_states.shape[1])
    if os.path.exists(base_model):
        ref_net = JunqiNet.load_from_file(base_model, device=device)
        eff_blocks = int(num_blocks) if num_blocks is not None else len(ref_net.blocks)
        eff_ch = int(channels) if channels is not None else int(ref_net.in_conv[0].out_channels)
        same_student_arch = (
            eff_in == ref_net.in_channels
            and eff_blocks == len(ref_net.blocks)
            and eff_ch == int(ref_net.in_conv[0].out_channels)
        )
        if same_student_arch:
            net = JunqiNet.load_from_file(base_model, device=device)
        else:
            print(
                f"[P2-Distill] 跨架构扩容蒸馏: 基座 ({ref_net.in_channels}ch, {len(ref_net.blocks)}x{ref_net.in_conv[0].out_channels}) "
                f"-> 学生 ({eff_in}ch, {eff_blocks}x{eff_ch})，直接继承已校准 17 维 value_scalar 旁路",
                flush=True,
            )
            net = JunqiNet(
                in_channels=eff_in, num_blocks=eff_blocks, channels=eff_ch, scalar_skip=True
            ).to(device)
            if getattr(ref_net, "scalar_skip", False):
                net.value_scalar.load_state_dict(ref_net.value_scalar.state_dict())
    else:
        eff_blocks = int(num_blocks) if num_blocks is not None else 6
        eff_ch = int(channels) if channels is not None else 128
        net = JunqiNet(in_channels=eff_in, num_blocks=eff_blocks, channels=eff_ch, scalar_skip=True).to(device)
        ref_net = JunqiNet(in_channels=eff_in, num_blocks=eff_blocks, channels=eff_ch, scalar_skip=True).to(device)
        ref_net.load_state_dict(net.state_dict())

    ref_net.eval()
    for p in ref_net.parameters():
        p.requires_grad = False

    base_val_health = evaluate_value_health(
        ref_net, p1_val["x"], p1_val["y"], p1_val["v"], device=device
    )

    # ================================================================
    # 阶段 A：解冻主干 + Policy 头 + 辅助头，训练至教师战术策略收敛峰值
    # （此阶段保持 value_head[-1]=0 与 value_scalar 冻结，消除双头早停步调冲突：
    #   Policy 拥有 3650 维稠密软分布目标，需 10~16 轮充分收敛；而 Value 头仅需 1~3 轮即达泛化峰值）
    # ================================================================
    with torch.no_grad():
        net.value_head[-1].weight.zero_()
        net.value_head[-1].bias.zero_()

    backbone_params, policy_params, val_head_params, scalar_params, aux_params = [], [], [], [], []
    for name, p in net.named_parameters():
        if name.startswith("policy_head"):
            p.requires_grad = True
            policy_params.append(p)
        elif name.startswith("value_head"):
            p.requires_grad = False
            val_head_params.append(p)
        elif name.startswith("value_scalar"):
            p.requires_grad = False
            scalar_params.append(p)
        elif name.startswith("aux_head"):
            p.requires_grad = True
            aux_params.append(p)
        else:
            p.requires_grad = True
            backbone_params.append(p)

    pol_optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": policy_params, "lr": policy_lr, "weight_decay": weight_decay},
            {"params": aux_params, "lr": backbone_lr, "weight_decay": weight_decay},
        ]
    )
    pol_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        pol_optimizer, T_max=max(1, epochs), eta_min=min(backbone_lr, policy_lr) * 0.15
    )

    def _set_all_eval() -> None:
        # 显式递归调用 nn.Module.train(net, False)，规避 JunqiNet.train 短路导致子模块残留 train 态
        nn.Module.train(net, False)

    def _eval_policy_on_val() -> dict:
        _set_all_eval()
        tot_kl = 0.0
        t_hits = 0
        h_hits = 0
        cnt = 0
        with torch.no_grad():
            for b in range(0, len(va_states), batch_size):
                sl = slice(b, b + batch_size)
                valid_m = va_non_deg[sl]
                if not valid_m.any():
                    continue
                xs = torch.from_numpy(va_states[sl][valid_m]).float().to(device)
                ms = torch.from_numpy(va_masks[sl][valid_m]).bool().to(device)
                ts = torch.from_numpy(va_pi[sl][valid_m]).float().to(device)
                t1 = torch.from_numpy(va_top1[sl][valid_m]).long().to(device)
                ha = torch.from_numpy(va_human[sl][valid_m]).long().to(device)

                logits, _ = net(xs, legal_mask=ms)
                log_p = F.log_softmax(logits, dim=-1)
                kl = (ts * (torch.log(ts.clamp_min(1e-9)) - log_p)).sum(dim=-1)
                tot_kl += float(kl.sum().item())
                pred = logits.argmax(dim=-1)
                t_hits += int((pred == t1).sum().item())
                h_hits += int((pred == ha).sum().item())
                cnt += int(xs.size(0))
        denom = max(cnt, 1)
        return {
            "val_kl": tot_kl / denom,
            "val_teacher_top1": t_hits / denom,
            "val_human_top1": h_hits / denom,
        }

    init_pol = _eval_policy_on_val()
    print(
        f"[P2-Distill] 基座初始表现 | teacher_KL={init_pol['val_kl']:.4f} "
        f"teacher_top1={init_pol['val_teacher_top1']:.3f} human_top1={init_pol['val_human_top1']:.3f} | "
        f"p1_val AUC={base_val_health['auc']:.4f} MAE={base_val_health['mae']:.4f} "
        f"bal_acc={base_val_health['balanced_acc']:.4f}",
        flush=True,
    )

    best_pol_kl = init_pol["val_kl"]
    best_pol_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
    best_pol_info = {"epoch": 0, **init_pol}
    history: List[dict] = []
    stale = 0
    n_train = len(tr_states)

    for ep in range(1, epochs + 1):
        nn.Module.train(net, True)
        nn.Module.train(net.value_head, False)
        if getattr(net, "scalar_skip", False):
            nn.Module.train(net.value_scalar, False)

        order = rng.permutation(n_train)
        ep_loss = 0.0
        steps = 0

        for b in range(0, n_train, batch_size):
            idx = order[b:b + batch_size]
            if len(idx) <= 1 and n_train > 1:
                continue

            xs = torch.from_numpy(tr_states[idx]).float().to(device)
            ms = torch.from_numpy(tr_masks[idx]).bool().to(device)
            ts = torch.from_numpy(tr_pi[idx]).float().to(device)
            ws = torch.from_numpy(tr_w[idx]).float().to(device)

            logits, _, aux_pred = net.forward_with_aux(xs, legal_mask=ms)
            log_p = F.log_softmax(logits, dim=-1)

            per_ce = -(ts * log_p).sum(dim=-1)
            pol_loss = (per_ce * ws).sum() / ws.sum().clamp_min(1e-6)
            if anchor_weight > 0.0:
                with torch.no_grad():
                    ref_logits, _ = ref_net(xs, legal_mask=ms)
                    ref_probs = F.softmax(ref_logits, dim=-1)
                anchor_kl = (ref_probs * (torch.log(ref_probs.clamp_min(1e-9)) - log_p)).sum(dim=-1).mean()
                pol_loss = pol_loss + anchor_weight * anchor_kl

            md_target = xs[:, 25].mean(dim=(1, 2))
            aux_loss = F.mse_loss(aux_pred, md_target)

            loss = pol_loss + aux_weight * aux_loss
            pol_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone_params + policy_params + aux_params, max_norm=3.0)
            pol_optimizer.step()

            ep_loss += float(loss.item())
            steps += 1

        pol_scheduler.step()
        pol_m = _eval_policy_on_val()
        row = {
            "phase": "A_policy",
            "epoch": ep,
            "loss": round(ep_loss / max(steps, 1), 4),
            "val_kl": round(pol_m["val_kl"], 4),
            "val_teacher_top1": round(pol_m["val_teacher_top1"], 4),
            "val_human_top1": round(pol_m["val_human_top1"], 4),
        }
        history.append(row)
        print(
            f"[P2-PhaseA] Ep {ep:02d}/{epochs} | loss={row['loss']:.4f} | "
            f"KL={row['val_kl']:.4f} T_top1={row['val_teacher_top1']:.3f} H_top1={row['val_human_top1']:.3f}",
            flush=True,
        )

        if pol_m["val_kl"] < best_pol_kl - 1e-4:
            best_pol_kl = pol_m["val_kl"]
            best_pol_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
            best_pol_info = {"epoch": ep, **pol_m}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"[P2-PhaseA] 验证集 KL 连续 {patience} 轮未改善，切换至阶段 B。", flush=True)
                break

    # 恢复阶段 A 最优主干与策略头权重（此时策略已达峰值，BN 统计固定）
    net.load_state_dict(best_pol_sd)
    _set_all_eval()

    # ================================================================
    # 阶段 B：冻结主干与 Policy 头（100% 锁死阶段 A 峰值策略与 BN），
    # 激活空间 value_head 残差（叠加在 17 维标量旁路之上），校准空间阵型价值判断
    # ================================================================
    for name, p in net.named_parameters():
        p.requires_grad = False
    for p in val_head_params:
        p.requires_grad = True
    for p in scalar_params:
        p.requires_grad = (scalar_lr > 0.0)

    # 先把阶段 A 结束（value_head[-1]==0，纯标量旁路）记为阶段 B 的保底基线（绝不可能比基座差）
    best_val_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
    base_auc = float(base_val_health["auc"]) if not math.isnan(base_val_health["auc"]) else 0.0
    best_val_metric = base_auc - 0.35 * float(base_val_health["mae"])
    best_summary = {
        "policy_epoch": best_pol_info["epoch"],
        "value_epoch": 0,
        "val_kl": round(best_pol_info["val_kl"], 4),
        "val_teacher_top1": round(best_pol_info["val_teacher_top1"], 4),
        "val_human_top1": round(best_pol_info["val_human_top1"], 4),
        "val_auc": round(base_auc, 4),
        "val_mae": round(float(base_val_health["mae"]), 4),
        "val_balanced_acc": round(float(base_val_health["balanced_acc"]), 4),
    }

    with torch.no_grad():
        nn.init.normal_(net.value_head[-1].weight, mean=0.0, std=1e-3)
        net.value_head[-1].bias.zero_()

    val_groups = [{"params": val_head_params, "lr": value_lr, "weight_decay": value_head_wd}]
    if scalar_params and scalar_lr > 0.0:
        val_groups.append({"params": scalar_params, "lr": scalar_lr, "weight_decay": 1e-4})
    val_optimizer = torch.optim.AdamW(val_groups)

    val_epochs = max(2, min(6, epochs))
    for v_ep in range(1, val_epochs + 1):
        _set_all_eval()
        nn.Module.train(net.value_head, True)

        order = rng.permutation(n_train)
        v_ep_loss = 0.0
        v_steps = 0
        for b in range(0, n_train, batch_size):
            idx = order[b:b + batch_size]
            if len(idx) <= 1 and n_train > 1:
                continue
            xs = torch.from_numpy(tr_states[idx]).float().to(device)
            _, v_logits = net(xs)
            v_probs = F.softmax(v_logits, dim=-1)
            pred_v = v_probs[:, 0] - v_probs[:, 2]

            hv_mask = torch.from_numpy(tr_has_v[idx]).bool().to(device)
            t_val_t = torch.from_numpy(tr_t_val[idx]).float().to(device)
            nd_mask = torch.from_numpy(tr_non_deg[idx]).bool().to(device)

            val_loss = v_logits.new_tensor(0.0)
            if hv_mask.any():
                y_cls = torch.from_numpy(tr_v_cls[idx]).long().to(device)[hv_mask]
                z_raw = torch.from_numpy(tr_v_raw[idx]).float().to(device)[hv_mask]
                t_sub = t_val_t[hv_mask]
                nd_sub = nd_mask[hv_mask].float()
                blend_target = (1.0 - teacher_val_blend * nd_sub) * z_raw + (teacher_val_blend * nd_sub) * t_sub
                val_loss = val_loss + F.cross_entropy(v_logits[hv_mask], y_cls) + 0.5 * F.mse_loss(pred_v[hv_mask], blend_target)

            only_t = (~hv_mask) & nd_mask
            if only_t.any():
                val_loss = val_loss + 0.25 * F.mse_loss(pred_v[only_t], t_val_t[only_t])

            if float(val_loss.detach().item()) <= 0.0:
                continue
            val_optimizer.zero_grad()
            val_loss.backward()
            torch.nn.utils.clip_grad_norm_(val_head_params + scalar_params, max_norm=2.0)
            val_optimizer.step()
            v_ep_loss += float(val_loss.item())
            v_steps += 1

        _set_all_eval()
        val_h = evaluate_value_health(net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
        auc_val = float(val_h["auc"]) if not math.isnan(val_h["auc"]) else 0.0
        if not base_val_health["collapse_warning"]:
            no_collapse = not val_h["collapse_warning"]
        else:
            no_collapse = val_h["max_pred_prop"] <= base_val_health["max_pred_prop"] + 0.02
        value_ok = no_collapse and (auc_val >= base_auc - 0.003)
        cur_metric = auc_val - 0.35 * float(val_h["mae"])

        v_row = {
            "phase": "B_value",
            "epoch": v_ep,
            "loss": round(v_ep_loss / max(v_steps, 1), 4),
            "val_auc": round(auc_val, 4),
            "val_mae": round(val_h["mae"], 4),
            "val_balanced_acc": round(val_h["balanced_acc"], 4),
            "collapse_warning": bool(val_h["collapse_warning"]),
            "value_guard_ok": bool(value_ok),
        }
        history.append(v_row)
        print(
            f"[P2-PhaseB] Ep {v_ep:02d}/{val_epochs} | v_loss={v_row['loss']:.4f} | "
            f"p1_val AUC={v_row['val_auc']:.4f} MAE={v_row['val_mae']:.4f} "
            f"bal_acc={v_row['val_balanced_acc']:.3f} {'✅' if value_ok else '⚠️guard'}",
            flush=True,
        )
        if value_ok and cur_metric > best_val_metric:
            best_val_metric = cur_metric
            best_val_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
            best_summary = {
                "policy_epoch": best_pol_info["epoch"],
                "value_epoch": v_ep,
                "val_kl": round(best_pol_info["val_kl"], 4),
                "val_teacher_top1": round(best_pol_info["val_teacher_top1"], 4),
                "val_human_top1": round(best_pol_info["val_human_top1"], 4),
                "val_auc": v_row["val_auc"],
                "val_mae": v_row["val_mae"],
                "val_balanced_acc": v_row["val_balanced_acc"],
            }

    for p in net.parameters():
        p.requires_grad = True
    net.load_state_dict(best_val_sd)
    _set_all_eval()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(
        {
            "model_state": net.state_dict(),
            "in_channels": net.in_channels,
            "num_blocks": len(net.blocks),
            "channels": net.in_conv[0].out_channels,
            "scalar_skip": bool(getattr(net, "scalar_skip", False)),
            "base_model": base_model,
            "teacher_dir": teacher_dir,
            "p1_dir": p1_dir,
            "teacher_temperature": temperature,
            "tac_min_spread": tac_min_spread,
            "human_blend": human_blend,
            "anchor_weight": anchor_weight,
            "teacher_val_blend": teacher_val_blend,
            "best_val": best_summary,
            "base_val_health": {
                "auc": base_val_health["auc"],
                "mae": base_val_health["mae"],
                "balanced_acc": base_val_health["balanced_acc"],
            },
            "history": history,
            "label_rule": "p2 dual-head distillation (public state only + p1_v5 official terminal codes)",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        out_path,
    )
    print(
        f"[P2-Distill] 完成！最优组合 (Policy_Ep={best_summary.get('policy_epoch', 0)}, "
        f"Value_Ep={best_summary.get('value_epoch', 0)}) | "
        f"KL={best_summary['val_kl']:.4f}, T_top1={best_summary['val_teacher_top1']:.3f}, "
        f"AUC={best_summary['val_auc']:.4f}, MAE={best_summary['val_mae']:.4f} -> {out_path}",
        flush=True,
    )
    return {
        "out_path": out_path,
        "best": best_summary,
        "init": {**init_pol, "val_auc": base_val_health["auc"], "val_mae": base_val_health["mae"]},
        "history": history,
    }
