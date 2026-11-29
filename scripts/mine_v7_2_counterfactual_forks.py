"""方案 A 第一步（阶段：P2 / P3）— 真实人类谱与实盘高分歧中后盘『配对反事实分叉推演（Counterfactual Fork Rollout）』挖掘管线：
1. 严格仅从 `datasets/p1_v7_74ch/metadata.json` 的 `train` 切分人类谱与 `games/*.json` 实盘对局中采样（与 `val` / `canonical_test.json` 零交集）；
2. 自动定位 C++ 搜索首选着与 `V7.1` 神经策略首选着分歧、持炸拆军师、孤工攻雷阵、满营跨界翻棋及长捉脱困等高张力真实分水岭；
3. 对每个分水岭的 Top-3 候选动作，使用完全相同的 `M=4` 组守恒随机暗池发牌（Common Random Numbers 配对降方差），
   在官方 `RuleConfig(no_capture_draw_plies=70, perpetual_chase_loss=True)` 真实规则下批量推演至终局，统计实证 `(P_win, P_draw, P_loss)`；
4. 导出：
   - `datasets/v7_2_counterfactual_forks_74ch.npz`：实证胜和效用差 `>= 0.20` 的反事实正恶手与经验 WDL 锚点（`ch35 == 0.0`）；
   - `datasets/v7_2_real_midgame_forks.jsonl`：供 `V7.2` 12 轮自博弈直接挂载的真实高张力中盘起点库；
   - `reports/v7_2_counterfactual_mining.json`：挖掘与分叉胜和统计报告。
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.config import EvalWeights, RuleConfig
from junqi.encoder import (
    ACTION_SPACE_SIZE,
    NUM_CHANNELS_V6,
    action_to_index,
    encode_state_np,
    index_to_action,
    legal_action_mask,
)
from junqi.mcts import compute_wdl_dynamic_contempt
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.p2_dual_distill import scrub_public_state
from junqi.replay import SPECIAL_EVENT, board_from_table, cell_rc, parse_sav
from junqi.rules import Rank
from junqi.search import ExpertSearchEngine, is_unfavorable_bomb_trade
from junqi.state import (
    Action,
    GameState,
    adjudicate_repetition,
    deal,
    is_fleeing_strict_chase,
    is_strict_chase_action,
    position_key,
)


def _find_sav_dir() -> Optional[str]:
    for cand in ("军旗复盘", "../军旗复盘", "replays", "../replays", "data/replays"):
        if os.path.isdir(cand):
            return cand
    return None


def _collect_train_trajectories(max_sav_games: int = 260, seed: int = 202672) -> List[GameState]:
    """从零泄漏 train 人类谱与本地实盘对局收集真实中后盘公共局面快照。"""
    rng = random.Random(seed)
    cfg = RuleConfig()
    snapshots: List[GameState] = []

    # 1) 本地真人实盘对局 games/*.json
    game_jsons = sorted(glob.glob("games/game_*.json"))
    for gp in game_jsons[-36:]:
        try:
            with open(gp, encoding="utf-8") as f:
                rec = json.load(f)
            if "seed" not in rec or "moves" not in rec:
                continue
            st = deal(random.Random(int(rec["seed"])), cfg)
            mvs = rec["moves"]
            sample_plies = set(rng.sample(range(12, max(13, len(mvs))), k=min(8, max(0, len(mvs) - 12))))
            for i, mv in enumerate(mvs):
                if i in sample_plies and st.my_color() is not None and not st.is_terminal():
                    snapshots.append(scrub_public_state(st))
                act = Action(mv["kind"], tuple(mv["frm"]), tuple(mv["to"]) if mv.get("to") else None)
                if act not in st.legal_actions():
                    break
                st = st.apply(act)
                if st.is_terminal():
                    break
        except Exception:
            continue

    # 2) 官方人类谱 p1_v7_74ch/train 清单（严格排除 val 与 canonical_test）
    meta_p = "datasets/p1_v7_74ch/metadata.json"
    sav_dir = _find_sav_dir()
    if os.path.isfile(meta_p) and sav_dir is not None:
        with open(meta_p, encoding="utf-8") as f:
            meta = json.load(f)
        train_savs = list(meta.get("split_files", {}).get("train", []))
        test_savs = set(meta.get("split_files", {}).get("test", []))
        val_savs = set(meta.get("split_files", {}).get("val", []))
        assert not (set(train_savs) & test_savs), "Train/Test 交集违规！"
        assert not (set(train_savs) & val_savs), "Train/Val 交集违规！"
        rng.shuffle(train_savs)
        for fn in train_savs[:max_sav_games]:
            fp = os.path.join(sav_dir, fn)
            if not os.path.isfile(fp):
                continue
            try:
                g = parse_sav(fp)
                st = GameState(board=board_from_table(g.table), cfg=cfg)
                valid_mvs = [m for m in g.moves if m != SPECIAL_EVENT]
                if len(valid_mvs) < 24:
                    continue
                picks = set(rng.sample(range(12, len(valid_mvs) - 2), k=min(4, len(valid_mvs) - 14)))
                for i, (a, b, c) in enumerate(valid_mvs):
                    if i in picks and st.my_color() is not None and not st.is_terminal():
                        snapshots.append(scrub_public_state(st))
                    act = Action("flip", cell_rc(a)) if (a == b and c == 1) else Action("move", cell_rc(a), cell_rc(b))
                    if act not in st.legal_actions():
                        break
                    st = st.apply(act)
                    if st.is_terminal():
                        break
            except Exception:
                continue

    rng.shuffle(snapshots)
    return snapshots


def _is_interesting_macro_state(st: GameState) -> bool:
    my = st.my_color()
    if my is None:
        return False
    rev_zha = sum(1 for pc in st.board.values() if pc.revealed and pc.rank == Rank.ZHA)
    rev_gong = sum(1 for pc in st.board.values() if pc.revealed and pc.rank == Rank.GONG)
    rev_lei = sum(1 for pc in st.board.values() if pc.revealed and pc.rank == Rank.LEI)
    hid = st.remaining_hidden_count()
    return (rev_zha >= 1) or (rev_gong >= 1 and rev_lei >= 2) or (14 <= hid <= 40)


@torch.no_grad()
def _rollout_batch_to_terminal(
    init_states: List[GameState],
    root_seats: List[int],
    net: JunqiNet,
    device: str,
    max_rollout_plies: int = 130,
    temp: float = 0.55,
    seed: int = 202672,
) -> List[int]:
    """GPU 批量策略 + 官方 70 步无吃子判和 + 3 次长捉判负快速推演至终局，返回每个分支对 root_seat 的结果 (+1/0/-1)。"""
    n = len(init_states)
    cur_states = [s.copy() for s in init_states]
    outcomes = [None] * n
    seen_list: List[Counter] = [Counter([position_key(s)]) for s in cur_states]
    hist_steps: List[List[Tuple[GameState, Action, GameState]]] = [[] for _ in range(n)]
    rng = random.Random(seed)

    net.eval()
    for step_i in range(max_rollout_plies):
        active_idx: List[int] = []
        for idx in range(n):
            if outcomes[idx] is not None:
                continue
            s = cur_states[idx]
            if s.is_terminal():
                if s.winner == -1 or s.winner is None:
                    outcomes[idx] = 0
                elif s.winner == root_seats[idx]:
                    outcomes[idx] = 1
                else:
                    outcomes[idx] = -1
                continue
            acts = s.legal_actions()
            if not acts:
                # 行动方困毙判负
                outcomes[idx] = -1 if s.turn == root_seats[idx] else 1
                continue
            active_idx.append(idx)

        if not active_idx:
            break

        # 分微批 GPU 前向编码推理（严格 world=None 纯公共态）
        bs = 128
        for b0 in range(0, len(active_idx), bs):
            sub = active_idx[b0: b0 + bs]
            xs = np.stack(
                [encode_state_np(cur_states[i], seat=cur_states[i].turn, world=None, in_channels=NUM_CHANNELS_V6) for i in sub],
                axis=0,
            )
            ms = np.stack([legal_action_mask(cur_states[i]) for i in sub], axis=0)
            xt = torch.from_numpy(xs).float().to(device)
            mt = torch.from_numpy(ms).bool().to(device)
            logits, _ = net(xt, legal_mask=mt)
            probs = F.softmax(logits / max(0.20, temp), dim=-1).cpu().numpy()

            for loc_k, idx in enumerate(sub):
                s = cur_states[idx]
                p_vec = probs[loc_k]
                # 优先检查一步拔旗捷径
                chosen_act: Optional[Action] = None
                legal_idxs = np.flatnonzero(ms[loc_k])
                for li in legal_idxs:
                    ca = index_to_action(int(li))
                    if ca.kind == "move":
                        tgt = s.board.get(ca.to)
                        if tgt is not None and tgt.revealed and tgt.rank == Rank.QI:
                            chosen_act = ca
                            break
                if chosen_act is None:
                    p_sub = p_vec[legal_idxs].astype(np.float64)
                    s_p = p_sub.sum()
                    if s_p <= 0:
                        chosen_li = int(rng.choice(legal_idxs))
                    else:
                        p_sub /= s_p
                        chosen_li = int(legal_idxs[np.searchsorted(np.cumsum(p_sub), rng.random(), side="right") % len(legal_idxs)])
                    chosen_act = index_to_action(chosen_li)

                was_cap = (chosen_act.kind == "move" and chosen_act.to in s.board)
                nxt = s.apply(chosen_act)

                if chosen_act.kind == "flip" or was_cap:
                    hist_steps[idx].clear()
                else:
                    hist_steps[idx].append((s, chosen_act, nxt))

                pkey_after = position_key(nxt)
                seen_list[idx][pkey_after] += 1
                if not nxt.is_terminal() and seen_list[idx][pkey_after] >= s.cfg.repetition_draw_count:
                    w_rep, r_rep = adjudicate_repetition(hist_steps[idx], nxt)
                    nxt.winner = w_rep
                    nxt.win_reason = r_rep
                cur_states[idx] = nxt

    # 超出推演步数仍未终局的极少数残局：按对称静态分大优势裁决或和棋
    w_eval = EvalWeights(nnue_weight=0.40)
    from junqi.eval_expert import evaluate_expert_dual
    for idx in range(n):
        if outcomes[idx] is None:
            s = cur_states[idx]
            if s.is_terminal():
                outcomes[idx] = 0 if s.winner in (-1, None) else (1 if s.winner == root_seats[idx] else -1)
            else:
                _, _, sym0, sym1 = evaluate_expert_dual(s, w=w_eval)
                adv = (sym0 - sym1) if root_seats[idx] == 0 else (sym1 - sym0)
                outcomes[idx] = 1 if adv >= 135.0 else (-1 if adv <= -135.0 else 0)
    return [int(x) for x in outcomes]


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert ensure_default_nnue_loaded()
    model_path = "models/v7_1_74ch_wdl_rl.pt"
    net = JunqiNet.load_from_file(model_path, device=device)
    net.eval()

    raw_snaps = _collect_train_trajectories(max_sav_games=280, seed=202672)
    print(f"[CF-Mine] 采集零泄漏训练源公共快照: {len(raw_snaps)} 个", flush=True)

    eng = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.40), seed=202672)
    rng = random.Random(202672)

    fork_items: List[Tuple[GameState, List[Action], Tuple[float, float, float], Dict[Action, float]]] = []
    midgame_jsonl_lines: List[str] = []

    for st in raw_snaps:
        if len(fork_items) >= 240 and len(midgame_jsonl_lines) >= 420:
            break
        acts = st.legal_actions()
        if len(acts) < 3 or st.my_color() is None:
            continue

        # 存入真实中盘起点池（实例化一组守恒暗池保证 JSON 序列化 50 子完整）
        if 14 <= st.ply <= 130 and len(midgame_jsonl_lines) < 420 and _is_interesting_macro_state(st):
            mat_st = st.instantiate(st.sample_world(rng, reveal=False))
            midgame_jsonl_lines.append(mat_st.to_json())

        if len(fork_items) >= 240:
            continue

        # 快速获取 V7.1 先验与根 WDL + C++ d=3 战术分
        pol_map, root_wdl = net.predict_root_wdl(st, seat=st.turn, device=device, acts=acts)
        nn_sorted = sorted(acts, key=lambda a: pol_map.get(a, 0.0), reverse=True)
        a_nn = nn_sorted[0]

        eng.tt.clear()
        eng.qtt.clear()
        _, _, stats = eng.search(st, max_depth=3, time_limit_ms=45, exact_root_scores=True)
        if not stats.root_scores:
            continue
        tac_map = {a: float(sc) for a, sc in stats.root_scores}
        a_cpp = stats.root_scores[0][0]
        best_tac = float(stats.root_scores[0][1])

        if abs(best_tac) >= 50000.0:
            continue  # 已有强制杀棋，无需反事实宏观推演

        # 仅当双脑首选分歧，或局面具备高张力宏观特征时选入分叉池
        if a_nn == a_cpp and not _is_interesting_macro_state(st):
            continue

        cands: List[Action] = [a_cpp]
        for cand_a in nn_sorted:
            if cand_a in cands:
                continue
            if cand_a in tac_map and tac_map[cand_a] < best_tac - 36.0:
                continue
            if is_unfavorable_bomb_trade(st, cand_a):
                continue
            cands.append(cand_a)
            if len(cands) >= 3:
                break
        if len(cands) >= 2:
            fork_items.append((st, cands, root_wdl, tac_map))

    os.makedirs("datasets", exist_ok=True)
    mid_path = "datasets/v7_2_real_midgame_forks.jsonl"
    with open(mid_path, "w", encoding="utf-8") as f:
        for ln in midgame_jsonl_lines:
            f.write(ln + "\n")
    print(f"[CF-Mine] 已导出真实中盘起点池 {len(midgame_jsonl_lines)} 局 -> {mid_path}", flush=True)
    print(f"[CF-Mine] 开始对 {len(fork_items)} 个高分歧分水岭执行 M=4 配对反事实终局推演 ...", flush=True)

    # 展开全部 (fork_i, cand_j, deal_m) 批量并行推演
    n_deals = 4
    roll_states: List[GameState] = []
    roll_seats: List[int] = []
    roll_meta: List[Tuple[int, int]] = []  # (fork_idx, cand_idx)

    for f_idx, (pub_st, cands, _rwdl, _tmap) in enumerate(fork_items):
        deals = [pub_st.sample_world(rng, reveal=False) for _ in range(n_deals)]
        r_seat = pub_st.turn
        for c_idx, act in enumerate(cands):
            for w_deal in deals:
                mat_root = pub_st.instantiate(w_deal)
                child = mat_root.apply(act)
                roll_states.append(child)
                roll_seats.append(r_seat)
                roll_meta.append((f_idx, c_idx))

    outcomes = _rollout_batch_to_terminal(
        roll_states, roll_seats, net, device=device, max_rollout_plies=130, temp=0.55, seed=202673
    )

    # 聚合每个分叉点各候选动作的实证 (W, D, L) 与动态效用差
    by_fork: Dict[int, Dict[int, List[int]]] = {i: {} for i in range(len(fork_items))}
    for (f_idx, c_idx), out_v in zip(roll_meta, outcomes):
        by_fork[f_idx].setdefault(c_idx, []).append(out_v)

    states_out: List[np.ndarray] = []
    masks_out: List[np.ndarray] = []
    act_indices_out: List[np.ndarray] = []
    act_scores_out: List[np.ndarray] = []
    wdl_out: List[np.ndarray] = []

    cpp_won_cnt = 0
    nn_won_cnt = 0
    for f_idx, (pub_st, cands, root_wdl, _tmap) in enumerate(fork_items):
        eff_c = compute_wdl_dynamic_contempt(0.28, root_wdl)
        draw_off = -eff_c
        cand_utils: List[Tuple[float, int, np.ndarray]] = []
        all_outs: List[int] = []
        for c_idx in range(len(cands)):
            res_list = by_fork[f_idx].get(c_idx, [])
            if not res_list:
                continue
            all_outs.extend(res_list)
            pw = sum(1 for v in res_list if v == 1) / len(res_list)
            pd = sum(1 for v in res_list if v == 0) / len(res_list)
            pl = sum(1 for v in res_list if v == -1) / len(res_list)
            util = (pw - pl) + draw_off * pd
            cand_utils.append((util, c_idx, np.array([pw, pd, pl], dtype=np.float32)))

        if len(cand_utils) < 2:
            continue
        cand_utils.sort(key=lambda t: t[0], reverse=True)
        best_u, best_ci, best_wdl = cand_utils[0]
        worst_u, _worst_ci, _ = cand_utils[-1]
        if (best_u - worst_u) < 0.22:
            continue  # 实证终局无显著分差，不强贴标签

        if best_ci == 0:
            cpp_won_cnt += 1
        else:
            nn_won_cnt += 1

        arr = encode_state_np(pub_st, seat=pub_st.turn, world=None, in_channels=NUM_CHANNELS_V6)
        assert float(np.abs(arr[35]).max()) == 0.0
        mask = legal_action_mask(pub_st)

        # 构造兼容 load_blunder_policy_anchors 的 top-8 软分布分数 (tau=4.5)
        top_k = 8
        a_idx_arr = np.full((top_k,), -1, dtype=np.int64)
        a_sc_arr = np.full((top_k,), -1e9, dtype=np.float32)
        u_vals = np.array([cu[0] for cu in cand_utils], dtype=np.float64)
        probs_c = np.exp((u_vals - u_vals.max()) / 0.22)
        probs_c /= probs_c.sum()
        for slot_i, ((_u, ci, _w), pr_c) in enumerate(zip(cand_utils[:top_k], probs_c[:top_k])):
            a_idx_arr[slot_i] = action_to_index(cands[ci])
            a_sc_arr[slot_i] = float(4.5 * np.log(max(float(pr_c), 1e-6)))

        emp_root_wdl = best_wdl  # 最优反事实策略下的实证可达 WDL
        states_out.append(arr)
        masks_out.append(mask)
        act_indices_out.append(a_idx_arr)
        act_scores_out.append(a_sc_arr)
        wdl_out.append(emp_root_wdl)

    out_npz = "datasets/v7_2_counterfactual_forks_74ch.npz"
    if states_out:
        st_arr = np.stack(states_out).astype(np.float32)
        assert float(np.abs(st_arr[:, 35]).max()) == 0.0
        np.savez_compressed(
            out_npz,
            states=st_arr,
            masks=np.stack(masks_out).astype(bool),
            teacher_act_indices=np.stack(act_indices_out).astype(np.int64),
            teacher_act_scores=np.stack(act_scores_out).astype(np.float32),
            empirical_wdl=np.stack(wdl_out).astype(np.float32),
        )

    rep = {
        "stage": "Plan A Step 1 — P2/P3 Counterfactual Fork Rollout Mining",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "raw_snapshots": len(raw_snaps),
        "midgame_starts_exported": len(midgame_jsonl_lines),
        "forks_evaluated": len(fork_items),
        "total_rollout_trajectories": len(roll_states),
        "significant_counterfactual_anchors": len(states_out),
        "cpp_move_empirically_better": cpp_won_cnt,
        "nn_or_alt_empirically_better": nn_won_cnt,
        "output_npz": out_npz,
        "output_midgame_jsonl": mid_path,
    }
    os.makedirs("reports", exist_ok=True)
    rep_p = "reports/v7_2_counterfactual_mining.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"[CF-Mine] 完成: {rep}", flush=True)


if __name__ == "__main__":
    main()
