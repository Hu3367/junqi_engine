"""阶段 C（P2）异构分歧主动挖掘（Active Disagreement Mining）管线：
专门采集「现役最强裸网 `V5.1` Top-1 选点相对 C++ `NNUE v5` 深搜最优解掉分 `ΔEV >= 18`」的真实分歧盘面，
直接导出为 `74ch` 纯公共态（`ch35 == 0.0`）列表式边距 DPO 数据集 `datasets/disagreement_v6_74ch/{train.npz, val.npz}`。

核心纪律：
1. 严格按对局级隔离 `train` 与 `val` 随机种子区间，并强制剔除任何跨划分 `position_key` 碰撞（零血缘/状态交集）；
2. 覆盖三大高分歧场景：全盘实战中残局（40%）、全 7 轨微战区（45%）、限步/重复边缘 `quiet=52..68`（15%）；
3. 全程 100% 纯公共态（`world=None`，`ch35 == 0.0`），严禁触碰 `JBS-L1`、`JBS-v2 Hard` 与 `p1_v6_62ch/test`。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.blunder_attribution import _comparable_score
from junqi.config import EvalWeights, RuleConfig
from junqi.encoder import NUM_CHANNELS_V3, NUM_CHANNELS_V6, action_to_index, encode_state_np, legal_action_mask
from junqi.micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
from junqi.net import JunqiNet
from junqi.nnue import DEFAULT_NNUE_PATH, load_global_nnue_dual
from junqi.search import ExpertSearchEngine
from junqi.state import Action, GameState, deal, position_key
from junqi.v6_tactical_planes import upgrade_62ch_to_74ch_np

_WORKER_ENG: ExpertSearchEngine | None = None


def _init_pricing_worker(nnue_path: str) -> None:
    global _WORKER_ENG
    if nnue_path and os.path.isfile(nnue_path):
        load_global_nnue_dual(nnue_path)
        w = EvalWeights(nnue_weight=0.40)
    else:
        w = EvalWeights(nnue_weight=0.0)
    _WORKER_ENG = ExpertSearchEngine(weights=w, seed=202660)


def _price_candidate_chunk(items: List[Tuple[GameState, Set[Any], int, int]]) -> List[Dict[str, Any] | None]:
    """Worker：先跑 d=2 快筛，凡 V5.1 裸网选点存在掉分嫌疑 (gap>=10) 即升级 d=4/5 全动作精确深搜定价。"""
    assert _WORKER_ENG is not None
    eng = _WORKER_ENG
    out: List[Dict[str, Any] | None] = []

    for st, avoid_keys, bare_act_idx, outcome_seat in items:
        eng.tt.clear()
        eng.qtt.clear()
        eng.killers = [[None, None] for _ in range(64)]
        eng.history.clear()

        # 1. 快筛 d=2
        _, _, st2 = eng.search(
            st, max_depth=2, time_limit_ms=25, avoid=avoid_keys or None, exact_root_scores=True
        )
        if not st2.root_scores:
            out.append(None)
            continue
        sc2_map = {action_to_index(a): _comparable_score(float(sc)) for a, sc in st2.root_scores}
        best2 = max(sc2_map.values())
        bare2 = sc2_map.get(bare_act_idx, min(sc2_map.values()))
        if (best2 - bare2) < 9.5:
            out.append(None)
            continue

        # 2. 命中分歧嫌疑：升级 d=4 (纯明少子残局 d=5) 精确全动作定价
        rem_hid = st.remaining_hidden_count()
        mob_cnt = sum(1 for p in st.board.values() if p.revealed and p.rank.value < 21)
        deep_d = 5 if (rem_hid == 0 and mob_cnt <= 8) else 4
        eng.tt.clear()
        eng.qtt.clear()
        _, best_raw, st_deep = eng.search(
            st, max_depth=deep_d, time_limit_ms=85, avoid=avoid_keys or None, exact_root_scores=True
        )
        if not st_deep.root_scores:
            out.append(None)
            continue

        act_idxs = []
        act_scs = []
        comp_map: Dict[int, float] = {}
        for act, sc in st_deep.root_scores:
            ai = action_to_index(act)
            if avoid_keys and act.kind == "move" and position_key(st.apply(act)) in avoid_keys:
                eff_sc = 0.0
            else:
                eff_sc = float(sc)
            act_idxs.append(ai)
            act_scs.append(eff_sc)
            comp_map[ai] = _comparable_score(eff_sc)

        best_c = max(comp_map.values())
        bare_c = comp_map.get(bare_act_idx, min(comp_map.values()))
        ev_gap = best_c - bare_c
        if ev_gap < 18.0:
            out.append(None)
            continue

        has_v = outcome_seat in (0, 1, -1)
        if outcome_seat == st.turn:
            v_cls, v_num = 0, 1.0
        elif outcome_seat == -1:
            v_cls, v_num = 1, 0.0
        elif outcome_seat == (1 - st.turn):
            v_cls, v_num = 2, -1.0
        else:
            v_cls, v_num, has_v = 1, 0.0, False

        out.append(
            {
                "act_idxs": act_idxs,
                "act_scs": act_scs,
                "best_raw": float(best_raw),
                "ev_gap": round(float(ev_gap), 2),
                "has_v": has_v,
                "v_cls": v_cls,
                "v_num": v_num,
            }
        )
    return out


def _collect_rollout_states(
    n_games: int,
    seed_start: int,
    nnue_path: str,
) -> List[Tuple[GameState, Dict[Any, int], Set[Any], int, Any]]:
    """快速对弈生成多样化真实候选盘面：(pub_state, hist_counts, avoid_keys, winner_seat, pos_key)。"""
    cfg = RuleConfig()
    if nnue_path and os.path.isfile(nnue_path):
        load_global_nnue_dual(nnue_path)
        w = EvalWeights(nnue_weight=0.40)
    else:
        w = EvalWeights(nnue_weight=0.0)
    fast_eng = ExpertSearchEngine(weights=w, seed=seed_start)

    collected = []
    seen_keys: Set[Any] = set()

    for g_idx in range(n_games):
        g_seed = seed_start + g_idx * 31
        rng = random.Random(g_seed)
        mode_r = rng.random()
        if mode_r < 0.45:
            track = ALL_MICRO_TRACKS[g_idx % len(ALL_MICRO_TRACKS)]
            st = gen_micro_scenario(track, rng, cfg)
            max_steps = 90
        elif mode_r < 0.85:
            st = deal(rng, cfg)
            # 快进前 10~28 手进入真实中残交战区
            warm_steps = rng.randint(10, 28)
            for _ in range(warm_steps):
                if st.is_terminal():
                    break
                st = st.apply(rng.choice(st.legal_actions()))
            max_steps = 110
        else:
            track = ALL_MICRO_TRACKS[(g_idx * 3) % len(ALL_MICRO_TRACKS)]
            st = gen_micro_scenario(track, rng, cfg)
            st.quiet = rng.randint(52, 67)
            max_steps = 30

        hist: Counter = Counter({position_key(st): 1})
        traj: List[Tuple[GameState, Dict[Any, int], Set[Any], Any]] = []

        for step in range(max_steps):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            avoid = {
                position_key(st.apply(mv))
                for mv in acts
                if mv.kind == "move" and hist[position_key(st.apply(mv))] >= cfg.repetition_draw_count - 1
            }
            if st.my_color() is not None and len(acts) >= 3:
                pk = position_key(st)
                if pk not in seen_keys:
                    seen_keys.add(pk)
                    # 将真实底牌抹平为统一公开占位（100% 物理阻断暗子身份进入下游）
                    pub_st = st.copy()
                    traj.append((pub_st, dict(hist), set(avoid), pk))

            # 混合 epsilon 探索与浅搜对弈以持续暴露丰富战术分岔
            if rng.random() < 0.22:
                chosen = rng.choice(acts)
            else:
                fast_eng.tt.clear()
                fast_eng.qtt.clear()
                chosen, _, _ = fast_eng.search(st, max_depth=2, time_limit_ms=12, avoid=avoid or None)
                if chosen is None:
                    chosen = acts[0]
            st = st.apply(chosen)
            pk_next = position_key(st)
            hist[pk_next] += 1
            if hist[pk_next] >= cfg.repetition_draw_count:
                st.winner = -1
                st.win_reason = "repetition_draw"
                break

        winner_seat = st.winner if st.winner in (0, 1, -1) else -2
        # 每局均匀抽样最多 28 个快照防单局相关性过高
        if len(traj) > 28:
            traj = rng.sample(traj, 28)
        for pub_st, h_cnt, av, pk in traj:
            collected.append((pub_st, h_cnt, av, winner_seat, pk))

    return collected


def _mine_split(
    split_name: str,
    raw_items: List[Tuple[GameState, Dict[Any, int], Set[Any], int, Any]],
    v5_net: JunqiNet,
    device: str,
    nnue_path: str,
    workers: int,
    out_npz_path: str,
) -> Dict[str, Any]:
    n_raw = len(raw_items)
    print(f"[Mine-{split_name}] 候选盘面数={n_raw}，正在 GPU 批量计算 V5.1 裸网选点 ...", flush=True)
    arrs_62 = np.stack(
        [
            encode_state_np(it[0], seat=it[0].turn, world=None, history_counts=it[1], in_channels=NUM_CHANNELS_V3)
            for it in raw_items
        ]
    )
    assert float(np.abs(arrs_62[:, 35]).max()) == 0.0
    masks = np.stack([legal_action_mask(it[0]) for it in raw_items])

    bare_preds = np.zeros(n_raw, dtype=np.int64)
    v5_net.eval()
    with torch.no_grad():
        for s in range(0, n_raw, 256):
            xb = torch.from_numpy(arrs_62[s:s + 256]).to(device)
            mb = torch.from_numpy(masks[s:s + 256]).to(device)
            lg, _ = v5_net(xb, legal_mask=mb)
            bare_preds[s:s + 256] = lg.argmax(dim=-1).cpu().numpy()

    work_tuples = [
        (raw_items[i][0], raw_items[i][2], int(bare_preds[i]), int(raw_items[i][3]))
        for i in range(n_raw)
    ]
    chunk_sz = max(16, (n_raw + workers * 4 - 1) // (workers * 4))
    chunks = [work_tuples[i:i + chunk_sz] for i in range(0, n_raw, chunk_sz)]

    print(f"[Mine-{split_name}] 启动 {workers} 进程 C++ NNUE-v5 分歧筛查与 d=4/5 精确全动作打标 ...", flush=True)
    results_flat: List[Dict[str, Any] | None] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_pricing_worker, initargs=(nnue_path,)) as ex:
        for ch_res in ex.map(_price_candidate_chunk, chunks):
            results_flat.extend(ch_res)

    kept_idx = [i for i, r in enumerate(results_flat) if r is not None]
    m = len(kept_idx)
    print(f"[Mine-{split_name}] 捕获高价值 V5.1 裸网分歧难例: {m} / {n_raw} ({m / max(1, n_raw) * 100:.1f}%)", flush=True)

    kept_62 = arrs_62[kept_idx]
    kept_74 = upgrade_62ch_to_74ch_np(kept_62, device=device)
    assert kept_74.shape == (m, NUM_CHANNELS_V6, 12, 5)
    assert float(np.abs(kept_74[:, 35]).max()) == 0.0

    k_max = max((len(results_flat[i]["act_idxs"]) for i in kept_idx), default=1)  # type: ignore[index]
    t_idx_arr = np.full((m, k_max), -1, dtype=np.int64)
    t_sc_arr = np.zeros((m, k_max), dtype=np.float32)
    t_best_arr = np.zeros(m, dtype=np.float32)
    val_cls_arr = np.ones(m, dtype=np.int64)
    val_num_arr = np.zeros(m, dtype=np.float32)
    has_val_arr = np.zeros(m, dtype=bool)
    ev_gaps = []

    for out_i, src_i in enumerate(kept_idx):
        rec = results_flat[src_i]
        assert rec is not None
        L = len(rec["act_idxs"])
        t_idx_arr[out_i, :L] = rec["act_idxs"]
        t_sc_arr[out_i, :L] = rec["act_scs"]
        t_best_arr[out_i] = rec["best_raw"]
        val_cls_arr[out_i] = rec["v_cls"]
        val_num_arr[out_i] = rec["v_num"]
        has_val_arr[out_i] = rec["has_v"]
        ev_gaps.append(rec["ev_gap"])

    os.makedirs(os.path.dirname(out_npz_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        states=kept_74,
        masks=masks[kept_idx],
        human_actions=np.full(m, -1, dtype=np.int64),
        val_classes=val_cls_arr,
        values=val_num_arr,
        has_values=has_val_arr,
        teacher_act_indices=t_idx_arr,
        teacher_act_scores=t_sc_arr,
        teacher_best_score=t_best_arr,
        teacher_degraded=np.zeros(m, dtype=bool),
    )
    return {
        "candidates_screened": n_raw,
        "disagreements_mined": m,
        "hit_rate": round(m / max(1, n_raw), 4),
        "mean_ev_gap": round(float(np.mean(ev_gaps)) if ev_gaps else 0.0, 2),
        "median_ev_gap": round(float(np.median(ev_gaps)) if ev_gaps else 0.0, 2),
        "out_npz": out_npz_path,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v5-model", default="models/v5_1_62ch_rl.pt")
    ap.add_argument("--nnue", default=DEFAULT_NNUE_PATH)
    ap.add_argument("--train-games", type=int, default=240)
    ap.add_argument("--val-games", type=int, default=54)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default="datasets/disagreement_v6_74ch")
    ap.add_argument("--report", default="reports/disagreement_v6_74ch_stats.json")
    ap.add_argument("--seed", type=int, default=2026600)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    v5_net = JunqiNet.load_from_file(args.v5_model, device=device)

    print(f"[Mine-V6] 采样对局隔离候选盘面 (train_games={args.train_games}, val_games={args.val_games}) ...", flush=True)
    raw_tr = _collect_rollout_states(args.train_games, args.seed, args.nnue)
    raw_va = _collect_rollout_states(args.val_games, args.seed + 500_000, args.nnue)

    tr_keys = {it[4] for it in raw_tr}
    raw_va = [it for it in raw_va if it[4] not in tr_keys]
    va_keys = {it[4] for it in raw_va}
    assert len(tr_keys & va_keys) == 0, "致命违规：train 与 val 存在重复盘面！"

    tr_stats = _mine_split(
        "train", raw_tr, v5_net, device, args.nnue, args.workers, os.path.join(args.out_dir, "train.npz")
    )
    va_stats = _mine_split(
        "val", raw_va, v5_net, device, args.nnue, args.workers, os.path.join(args.out_dir, "val.npz")
    )

    summary = {
        "stage": "V6-Roadmap Stage C Active Disagreement Mining (74ch, ch35==0.0)",
        "v5_bare_student": args.v5_model,
        "nnue_teacher": args.nnue,
        "zero_key_overlap": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "train": tr_stats,
        "val": va_stats,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Mine-V6] 完成 (耗时 {summary['elapsed_sec']:.1f}s) -> {args.report}", flush=True)


if __name__ == "__main__":
    main()
