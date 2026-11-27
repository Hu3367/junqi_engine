"""实战对局分差断崖自动捕获、反事实深搜归因与靶向纠错数据管线（阶段：P2 / P4）。

遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P2 / §6 / §8

核心流程：
1. 纯公共态重演与物理脱敏：读取 `games/*.json`，在接触任何估值、神经网络推理或搜索前
   统一执行 `scrub_public_state(st)` 抹除未翻暗子底牌，严格保障 `world=None`（ch35 == 0.0）。
2. Stage 1 分差断崖与裸网盲区初筛：结合客观静态态势跳变、对局记录遥测跳变及神经网络批量前向推理，
   毫秒级定位高分差波动步与裸网-实战高分歧步。
3. Stage 2 多进程 C++ 强教师深搜验真：利用含 `1v1/2v1` 精确逆推残局库与自适应残局加深的 C++ 专家搜索，
   精确计算 `engine_regret`（实战引擎后悔值）与 `nn_regret`（神经网络裸网后悔值），
   并将“翻前期望最优、翻后抽中敌大子”的波动显式剥离为 `bad_flip_luck`（非决策失误）。
4. Stage 3 反事实双轨归因：对比恶手与深搜正解的后续主变（Refutation PV）及公共特征差分，
   输出可读的错因分类与中文解释。
5. Stage 4 对局级零泄漏 `.npz` 错题库导出与锚定混合集构建：按对局文件切分 `train/val`（零跨集血缘泄漏），
   产出与 `p2_dual_distill.py` 100% 兼容的 62ch 教师软标签错题集及防遗忘混合构建器。
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .ai import ExpertAgent, default_v3_model_path
from .analysis import detect_phase
from .config import EvalWeights, RuleConfig, SearchConfig
from .encoder import (ACTION_SPACE_SIZE, NUM_CHANNELS, action_to_index,
                      encode_state_np, index_to_action, legal_action_mask)
from .eval_expert import DEFAULT_PIECE_VALUES, evaluate_expert, iter_direct_attack_targets
from .net import JunqiNet
from .p2_dual_distill import (MAX_LEGAL_ACTIONS, _adaptive_teacher_depth,
                              reset_cold_teacher, scrub_public_state)
from .rules import (ATTACKER_WINS, BOTH_DIE, CAMPS, NEIGHBORS, RANK_CN, Rank,
                    battle, is_camp, other)
from .state import WIN_SCORE, Action, GameState, deal, position_key
from .zobrist import compute_zobrist


ROOT_CAUSE_LABELS: Dict[str, str] = {
    "missed_forced_mate_or_save": "漏算强制杀棋 / 走入强制必败",
    "camp_abandon_counter": "无故弃营丢据点 / 出营遭反杀",
    "missed_tactical_kill_or_capture": "漏算吃子良机 / 漏拆暴露炸弹",
    "bomb_discipline_or_exposure": "炸弹贱卖小子 / 主力暴露挨炸",
    "leaky_or_risky_flip": "孤立空营漏口盲翻 / 高危格翻棋",
    "material_hang_or_bad_trade": "明子白送受攻 / 亏本兑子失血",
    "positional_tempo_or_camp_loss": "争营失先 / 阵型控制让位",
}


def format_public_action(st: GameState, act: Optional[Action]) -> str:
    """严格仅凭公共可见信息格式化着法字符串（严禁读取暗子底牌）。"""
    if act is None:
        return "无"
    if act.kind == "flip":
        return f"翻({act.frm[0]},{act.frm[1]})"
    mover = st.board.get(act.frm)
    m_lbl = RANK_CN[mover.rank][0] if (mover is not None and mover.revealed) else "走"
    dst = st.board.get(act.to) if act.to is not None else None
    if dst is not None and dst.revealed:
        return f"{m_lbl}({act.frm[0]},{act.frm[1]})x{RANK_CN[dst.rank][0]}({act.to[0]},{act.to[1]})"
    return f"{m_lbl}({act.frm[0]},{act.frm[1]})->({act.to[0]},{act.to[1]})"


def _comparable_score(raw_score: float) -> float:
    """将含 ±WIN_SCORE 杀棋区间的原始搜索分映射为连续可比标尺（保留百元分制全量纲 [-2500, +2500]）。"""
    if raw_score >= WIN_SCORE * 0.5:
        bonus = min(40.0, max(0.0, (raw_score - (WIN_SCORE - 100.0)) * 0.4))
        return 2600.0 + bonus
    if raw_score <= -WIN_SCORE * 0.5:
        penalty = min(40.0, max(0.0, ((-WIN_SCORE + 100.0) - raw_score) * 0.4))
        return -2600.0 - penalty
    return float(max(-2500.0, min(2500.0, raw_score)))


def _compute_regret(best_raw: float, candidate_raw: float) -> float:
    """计算候选动作较深搜最优动作的可读战术后悔值（跨杀棋层级封顶为 500.0）。"""
    diff = _comparable_score(best_raw) - _comparable_score(candidate_raw)
    return float(min(500.0, max(0.0, diff)))


def classify_outcome_vs_regret(
    *,
    played_kind: str,
    engine_regret: float,
    nn_regret: float,
    eval_swing_2ply: float,
    regret_threshold: float = 18.0,
) -> str:
    """严格区分『真正的反事实决策失误』与『纯翻牌坏运气（期望最优但抽中敌大子）』。"""
    if engine_regret >= regret_threshold:
        return "decision_blunder"
    if played_kind == "flip" and engine_regret < max(6.0, regret_threshold * 0.35) and eval_swing_2ply <= -28.0:
        return "bad_flip_luck"
    if nn_regret >= regret_threshold:
        return "nn_latent_blunder"
    return "normal"


def compute_public_breakdown(pub_st: GameState, seat: int) -> Dict[str, float]:
    """在已脱敏的纯公共态上拆解可解释战术子特征（seat 视角）。"""
    my = pub_st.seat_color.get(seat)
    if my is None:
        return {"material": 0.0, "camp": 0.0, "hanging": 0.0, "bomb_risk": 0.0, "total_eval": 0.0}
    opp = other(my)

    my_mat = 0.0
    opp_mat = 0.0
    my_camps = 0
    opp_camps = 0
    my_exposed_top = 0
    opp_bombs = 0
    my_worst_hang = 0.0
    opp_best_prey = 0.0

    for pos, pc in pub_st.board.items():
        if not pc.revealed:
            continue
        val = DEFAULT_PIECE_VALUES.get(pc.rank, 0.0)
        if pc.color == my:
            my_mat += val
            if pos in CAMPS:
                my_camps += 1
            elif pc.rank in (Rank.SI, Rank.JUN):
                my_exposed_top += 1
        else:
            opp_mat += val
            if pos in CAMPS:
                opp_camps += 1
            if pc.rank == Rank.ZHA:
                opp_bombs += 1

    # 一步直接受攻风险（纯公开明子）
    for pos, pc in pub_st.board.items():
        if not pc.revealed or pc.rank in (Rank.LEI, Rank.QI):
            continue
        for tpos in iter_direct_attack_targets(pub_st.board, pos):
            if is_camp(tpos):
                continue
            target = pub_st.board.get(tpos)
            if target is None or not target.revealed or target.color == pc.color:
                continue
            if target.rank == Rank.QI:
                continue
            res = battle(pc.rank, target.rank)
            t_val = DEFAULT_PIECE_VALUES.get(target.rank, 0.0)
            p_val = DEFAULT_PIECE_VALUES.get(pc.rank, 0.0)
            net_gain = t_val if res == ATTACKER_WINS else ((t_val - p_val) if res == BOTH_DIE else 0.0)
            if net_gain <= 0.0:
                continue
            if pc.color == opp and target.color == my:
                my_worst_hang = max(my_worst_hang, net_gain)
            elif pc.color == my and target.color == opp:
                opp_best_prey = max(opp_best_prey, net_gain)

    bomb_risk = -10.0 * my_exposed_top if opp_bombs > 0 else 0.0
    total_ev = float(evaluate_expert(pub_st, seat))
    return {
        "material": round(my_mat - opp_mat, 1),
        "camp": round((my_camps - opp_camps) * 14.0, 1),
        "hanging": round(opp_best_prey - my_worst_hang, 1),
        "bomb_risk": round(bomb_risk, 1),
        "total_eval": round(total_ev, 1),
    }


def _is_isolated_leaky_flip(pub_st: GameState, pos: Tuple[int, int], my_color: str) -> bool:
    """检测翻棋格是否紧邻孤立空行营且周围零己方明作战子策应。"""
    adj_empty_camps = [nb for nb in NEIGHBORS[pos] if nb in CAMPS and nb not in pub_st.board]
    if not adj_empty_camps:
        return False
    has_my_combat_anywhere = any(
        pc.revealed and pc.color == my_color and pc.rank not in (Rank.LEI, Rank.QI)
        for pc in pub_st.board.values()
    )
    if not has_my_combat_anywhere:
        return False
    for cpos in adj_empty_camps:
        ally_support = any(
            (nb in pub_st.board and pub_st.board[nb].revealed
             and pub_st.board[nb].color == my_color
             and pub_st.board[nb].rank not in (Rank.LEI, Rank.QI))
            for nb in NEIGHBORS[cpos]
        )
        if not ally_support:
            return True
    return False


def _trace_public_pv(pub_st: GameState, first_act: Action, agent: ExpertAgent, max_plies: int = 3) -> Tuple[List[str], GameState]:
    """在纯公共态下沿给定首着推演 1~3 手主变序列，用于反驳归因展示。"""
    pv_steps = [format_public_action(pub_st, first_act)]
    if first_act.kind == "flip":
        # 翻棋结果随机，不伪造确定性底牌，只汇总公共暗子池风险
        rem = pub_st.remaining_types()
        total_h = sum(rem.values())
        my = pub_st.my_color()
        opp = other(my) if my else None
        if total_h > 0 and opp is not None:
            opp_cnt = sum(cnt for (c, _), cnt in rem.items() if c == opp)
            opp_big = sum(cnt for (c, rk), cnt in rem.items() if c == opp and rk in (Rank.SI, Rank.JUN, Rank.SHI, Rank.LV, Rank.ZHA))
            pv_steps.append(f"[机会节点: 敌子概率 {opp_cnt / total_h:.0%}, 敌主力/炸 {opp_big / total_h:.0%}]")
        return pv_steps, pub_st

    cur = pub_st.apply(first_act)
    orig_depth = agent.cfg.depth
    orig_ms = agent.cfg.time_limit_ms
    try:
        agent.cfg.depth = 2
        agent.cfg.time_limit_ms = 60
        for _ in range(max_plies - 1):
            if cur.is_terminal():
                pv_steps.append(f"[终局:{cur.win_reason}]")
                break
            acts = cur.legal_actions()
            if not acts:
                break
            reset_cold_teacher(agent)
            scored = agent.choose_actions(cur, topn=1)
            if not scored:
                break
            reply = scored[0][0]
            pv_steps.append(format_public_action(cur, reply))
            if reply.kind == "flip":
                break
            cur = cur.apply(reply)
    finally:
        agent.cfg.depth = orig_depth
        agent.cfg.time_limit_ms = orig_ms
    return pv_steps, cur


def attribute_blunder(
    pub_st: GameState,
    bad_act: Action,
    best_act: Action,
    best_raw: float,
    bad_raw: float,
    regret: float,
    agent: ExpertAgent,
) -> Dict[str, Any]:
    """对比恶手 `bad_act` 与深搜正解 `best_act`，定位失误根因并生成可读解释。"""
    seat = pub_st.turn
    my = pub_st.my_color() or "r"
    ref_pv, after_bad = _trace_public_pv(pub_st, bad_act, agent, max_plies=3)
    best_pv, after_best = _trace_public_pv(pub_st, best_act, agent, max_plies=3)

    bd_before = compute_public_breakdown(pub_st, seat)
    bd_bad = compute_public_breakdown(after_bad, seat)
    bd_best = compute_public_breakdown(after_best, seat)

    mover = pub_st.board.get(bad_act.frm) if bad_act.kind == "move" else None
    bad_dst = pub_st.board.get(bad_act.to) if (bad_act.kind == "move" and bad_act.to is not None) else None
    best_mover = pub_st.board.get(best_act.frm) if best_act.kind == "move" else None
    best_dst = pub_st.board.get(best_act.to) if (best_act.kind == "move" and best_act.to is not None) else None

    # 1. 强制杀棋或必败漏算
    if best_raw >= WIN_SCORE * 0.5 and bad_raw < WIN_SCORE * 0.5:
        root_cause = "missed_forced_mate_or_save"
        reason_cn = (
            f"漏算强制必胜杀棋：深搜正解 `{format_public_action(pub_st, best_act)}` 已锁定强制赢棋，"
            f"但走 `{format_public_action(pub_st, bad_act)}` 放跑绝杀（后悔值 {regret:.1f}）。"
        )
    elif bad_raw <= -WIN_SCORE * 0.5 and best_raw > -WIN_SCORE * 0.5:
        root_cause = "missed_forced_mate_or_save"
        reason_cn = (
            f"走入强制必败绝境：`{format_public_action(pub_st, bad_act)}` 被对手 `{ ' -> '.join(ref_pv[1:]) or '绝杀' }` 一步锁死，"
            f"应走 `{format_public_action(pub_st, best_act)}` 防守续命。"
        )
    # 2. 无故弃营被占或出营遭反杀
    elif bad_act.kind == "move" and is_camp(bad_act.frm) and not is_camp(bad_act.to):
        root_cause = "camp_abandon_counter"
        reason_cn = (
            f"弃营失策：{RANK_CN[mover.rank] if mover else '棋子'}轻易离开行营 {bad_act.frm}，"
            f"遭后续主变 `{' -> '.join(ref_pv)}` 反击压制；正解 `{format_public_action(pub_st, best_act)}` 保守支点（净差 {regret:.1f} 分）。"
        )
    # 3. 炸弹纪律或暴露挨炸
    elif (mover is not None and mover.rank == Rank.ZHA and bad_dst is not None
          and bad_dst.revealed and bad_dst.rank in (Rank.PAI, Rank.LIAN, Rank.YING, Rank.GONG)):
        root_cause = "bomb_discipline_or_exposure"
        reason_cn = (
            f"炸弹贱卖：用宝贵明炸弹去兑敌方{RANK_CN[bad_dst.rank]}，丧失对敌主力威慑；"
            f"正解为 `{format_public_action(pub_st, best_act)}`（净差 {regret:.1f} 分）。"
        )
    elif best_dst is not None and best_dst.revealed and best_dst.rank == Rank.ZHA:
        root_cause = "missed_tactical_kill_or_capture"
        reason_cn = (
            f"漏拆暴露明炸弹：未及时走 `{format_public_action(pub_st, best_act)}` 用{RANK_CN[best_mover.rank] if best_mover else '中小子'}排掉敌炸弹，"
            f"导致己方主力持续受威慑（净差 {regret:.1f} 分）。"
        )
    # 4. 孤立空营漏口翻棋或高压危格盲翻
    elif bad_act.kind == "flip":
        leaky = _is_isolated_leaky_flip(pub_st, bad_act.frm, my)
        root_cause = "leaky_or_risky_flip"
        tag_str = "孤立无援空营旁漏口盲翻（大概率白送敌军据点）" if leaky else "敌方火力压境下高危盲翻"
        reason_cn = (
            f"{tag_str}：`{format_public_action(pub_st, bad_act)}` {' '.join(ref_pv[1:])}，"
            f"不如正解 `{format_public_action(pub_st, best_act)}` 稳固盘面（净差 {regret:.1f} 分）。"
        )
    # 5. 漏算直接吃子良机
    elif best_dst is not None and best_dst.revealed and (bad_dst is None or not bad_dst.revealed):
        root_cause = "missed_tactical_kill_or_capture"
        reason_cn = (
            f"漏算战术吃子：错失 `{format_public_action(pub_st, best_act)}` 打击敌方{RANK_CN[best_dst.rank]}的机会，"
            f"实战 `{format_public_action(pub_st, bad_act)}` 后被应以 `{' -> '.join(ref_pv[1:])}`（净差 {regret:.1f} 分）。"
        )
    # 6. 明子白送或亏本兑子
    elif (bd_bad["material"] - bd_best["material"]) <= -18.0 or (bd_bad["hanging"] - bd_before["hanging"]) <= -20.0:
        root_cause = "material_hang_or_bad_trade"
        reason_cn = (
            f"子力失血/暴露受攻：走 `{format_public_action(pub_st, bad_act)}` 后经 `{' -> '.join(ref_pv[1:])}` "
            f"子力态势较正解 `{format_public_action(pub_st, best_act)}` 亏损（净差 {regret:.1f} 分）。"
        )
    # 7. 争营失先或阵型控制让位
    else:
        root_cause = "positional_tempo_or_camp_loss"
        reason_cn = (
            f"争营/先手让位：`{format_public_action(pub_st, bad_act)}` 应对为 `{' -> '.join(ref_pv[1:])}`，"
            f"较深搜最优 `{format_public_action(pub_st, best_act)}`（主变 `{' -> '.join(best_pv)}`）损失局面主动权 {regret:.1f} 分。"
        )

    return {
        "root_cause": root_cause,
        "root_cause_cn": ROOT_CAUSE_LABELS.get(root_cause, root_cause),
        "reason_cn": reason_cn,
        "refutation_pv": ref_pv,
        "best_pv": best_pv,
        "breakdown_before": bd_before,
        "breakdown_after_bad": bd_bad,
        "breakdown_after_best": bd_best,
    }


def _batch_nn_predict(
    net: Optional[JunqiNet],
    states: List[GameState],
    history_list: List[Dict[Any, int]],
    in_channels: int = 62,
    device: str = "cpu",
    batch_size: int = 128,
) -> List[Dict[str, Any]]:
    """对已脱敏的纯公共态列表执行批量神经网络推理（无模型时返回空先验占位）。"""
    n = len(states)
    if net is None or n == 0:
        return [
            {"nn_top1_idx": -1, "nn_top1_prob": 0.0, "nn_val": 0.0, "probs": None}
            for _ in range(n)
        ]

    eff_ch = max(int(in_channels), int(getattr(net, "in_channels", NUM_CHANNELS)))
    out_list: List[Dict[str, Any]] = []
    net.eval()
    with torch.no_grad():
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            b_sz = s1 - s0
            x_np = np.empty((b_sz, eff_ch, 12, 5), dtype=np.float32)
            m_np = np.zeros((b_sz, ACTION_SPACE_SIZE), dtype=bool)
            for i, idx in enumerate(range(s0, s1)):
                st = states[idx]
                x_np[i] = encode_state_np(
                    st, seat=st.turn, world=None, history_counts=history_list[idx], in_channels=eff_ch
                )
                m_np[i] = legal_action_mask(st)
            assert float(np.abs(x_np[:, 35]).max()) == 0.0, "违规：推理张量 ch35 必须为 0.0！"

            x_t = torch.from_numpy(x_np).to(device)
            m_t = torch.from_numpy(m_np).to(device)
            logits, v_out = net(x_t, m_t)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            if v_out.dim() == 2 and v_out.shape[1] == 3:
                v_prob = F.softmax(v_out, dim=-1).cpu().numpy()
                v_scalar = v_prob[:, 0] - v_prob[:, 2]
            else:
                v_scalar = v_out.squeeze(-1).cpu().numpy()

            for i in range(b_sz):
                top_idx = int(np.argmax(probs[i])) if m_np[i].any() else -1
                top_p = float(probs[i, top_idx]) if top_idx >= 0 else 0.0
                out_list.append({
                    "nn_top1_idx": top_idx,
                    "nn_top1_prob": round(top_p, 4),
                    "nn_val": round(float(v_scalar[i]), 4),
                    "probs": probs[i],
                })
    return out_list


# ---------------------------------------------------------------- 多进程 C++ 深搜工作池

_AUDIT_WORKER_AGENT: Optional[ExpertAgent] = None
_AUDIT_BASE_DEPTH: int = 3
_AUDIT_EG_DEPTH: int = 7


def _init_audit_worker(
    depth: int,
    eg_depth: int,
    time_limit_ms: int,
    seed: int,
    teacher_nnue_weight: float = 0.0,
    teacher_nnue_path: Optional[str] = None,
) -> None:
    global _AUDIT_WORKER_AGENT, _AUDIT_BASE_DEPTH, _AUDIT_EG_DEPTH
    _AUDIT_BASE_DEPTH = int(depth)
    _AUDIT_EG_DEPTH = max(int(depth), int(eg_depth))
    if teacher_nnue_weight > 0.0 and teacher_nnue_path and os.path.isfile(teacher_nnue_path):
        from .nnue import load_global_nnue_dual
        load_global_nnue_dual(teacher_nnue_path)
    pid_seed = (seed + (os.getpid() * 2654435761)) & 0x7FFFFFFF
    eng_w = EvalWeights(nnue_weight=float(teacher_nnue_weight)) if teacher_nnue_weight > 0.0 else None
    _AUDIT_WORKER_AGENT = ExpertAgent(
        SearchConfig(depth=_AUDIT_BASE_DEPTH, time_limit_ms=time_limit_ms),
        weights=eng_w,
        seed=pid_seed,
    )


def _audit_worker_task(payload: Tuple[str, Optional[dict], int, float]) -> Dict[str, Any]:
    """子进程单局面纯公共态深搜与反事实归因。"""
    global _AUDIT_WORKER_AGENT, _AUDIT_BASE_DEPTH, _AUDIT_EG_DEPTH
    state_json, played_dict, nn_top1_idx, regret_thr = payload
    pub_st = scrub_public_state(GameState.from_json(state_json))
    agent = _AUDIT_WORKER_AGENT
    assert agent is not None
    reset_cold_teacher(agent)
    agent.cfg.depth = _adaptive_teacher_depth(pub_st, _AUDIT_BASE_DEPTH, _AUDIT_EG_DEPTH)

    acts = pub_st.legal_actions()
    scored, stats = agent.choose_actions(pub_st, topn=len(acts), return_stats=True)
    score_map: Dict[Action, float] = {a: float(s) for a, s in scored}
    pairs: List[Tuple[int, float]] = [
        (action_to_index(a), float(s)) for a, s in scored if action_to_index(a) >= 0
    ]

    best_act = scored[0][0] if scored else (acts[0] if acts else None)
    best_raw = float(scored[0][1]) if scored else 0.0

    played_act: Optional[Action] = None
    if played_dict is not None:
        played_act = Action(
            played_dict["kind"],
            tuple(played_dict["frm"]),
            tuple(played_dict["to"]) if played_dict.get("to") else None,
        )

    played_raw = score_map.get(played_act, best_raw) if played_act is not None else best_raw
    engine_regret = _compute_regret(best_raw, played_raw)

    nn_act = index_to_action(nn_top1_idx) if nn_top1_idx >= 0 else None
    if nn_act is not None and nn_act in score_map:
        nn_raw = score_map[nn_act]
        nn_regret = _compute_regret(best_raw, nn_raw)
    else:
        nn_raw = best_raw
        nn_regret = 0.0

    # 选择归因目标：优先解剖实战恶手；若实战无误而裸网先验大错，则解剖裸网盲区动作
    focus_bad = None
    focus_raw = played_raw
    focus_regret = engine_regret
    if played_act is not None and engine_regret >= regret_thr and best_act is not None and played_act != best_act:
        focus_bad = played_act
        focus_raw = played_raw
        focus_regret = engine_regret
    elif nn_act is not None and nn_regret >= regret_thr and best_act is not None and nn_act != best_act:
        focus_bad = nn_act
        focus_raw = nn_raw
        focus_regret = nn_regret

    attr = None
    if focus_bad is not None and best_act is not None:
        attr = attribute_blunder(pub_st, focus_bad, best_act, best_raw, focus_raw, focus_regret, agent)

    return {
        "pairs": pairs,
        "best_action": best_act,
        "best_raw_score": best_raw,
        "played_raw_score": played_raw,
        "nn_raw_score": nn_raw,
        "engine_regret": round(engine_regret, 2),
        "nn_regret": round(nn_regret, 2),
        "depth_reached": int(stats.max_depth),
        "degraded": bool(stats.degraded),
        "attribution": attr,
    }


def audit_single_position(
    state: GameState,
    *,
    played_act: Optional[Action] = None,
    depth: int = 3,
    endgame_max_depth: int = 6,
    time_limit_ms: int = 400,
    regret_threshold: float = 15.0,
    net: Optional[JunqiNet] = None,
    device: str = "cpu",
    seed: int = 2026,
) -> Dict[str, Any]:
    """对单个局面执行纯公共态脱敏、深搜后悔值测定与反事实根因剖析（供单测与交互式诊断调用）。"""
    pub_st = scrub_public_state(state)
    nn_pred = _batch_nn_predict(net, [pub_st], [{position_key(pub_st): 1}], device=device)[0]
    agent = ExpertAgent(SearchConfig(depth=depth, time_limit_ms=time_limit_ms), seed=seed)
    reset_cold_teacher(agent)
    agent.cfg.depth = _adaptive_teacher_depth(pub_st, depth, max(depth, endgame_max_depth))

    acts = pub_st.legal_actions()
    scored, stats = agent.choose_actions(pub_st, topn=len(acts), return_stats=True)
    score_map = {a: float(s) for a, s in scored}
    best_act = scored[0][0] if scored else (acts[0] if acts else None)
    best_raw = float(scored[0][1]) if scored else 0.0

    played_raw = score_map.get(played_act, best_raw) if played_act is not None else best_raw
    engine_regret = _compute_regret(best_raw, played_raw)

    nn_idx = nn_pred["nn_top1_idx"]
    nn_act = index_to_action(nn_idx) if nn_idx >= 0 else None
    nn_raw = score_map.get(nn_act, best_raw) if (nn_act is not None and nn_act in score_map) else best_raw
    nn_regret = _compute_regret(best_raw, nn_raw)

    target_bad = played_act if (played_act is not None and played_act != best_act) else nn_act
    target_raw = played_raw if target_bad == played_act else nn_raw
    target_regret = engine_regret if target_bad == played_act else nn_regret

    if target_bad is not None and best_act is not None and target_bad != best_act and target_regret > 0.0:
        attr = attribute_blunder(pub_st, target_bad, best_act, best_raw, target_raw, target_regret, agent)
    else:
        attr = {
            "root_cause": "none",
            "root_cause_cn": "无显著失误",
            "reason_cn": "当前着法与深搜最优解一致或分差极小。",
            "refutation_pv": [],
            "best_pv": [format_public_action(pub_st, best_act)] if best_act else [],
        }

    return {
        "best_action": best_act,
        "best_raw_score": best_raw,
        "played_raw_score": played_raw,
        "engine_regret": round(engine_regret, 2),
        "nn_regret": round(nn_regret, 2),
        "depth_reached": int(stats.max_depth),
        "root_cause": attr["root_cause"],
        "root_cause_cn": attr["root_cause_cn"],
        "reason_cn": attr["reason_cn"],
        "refutation_pv": attr["refutation_pv"],
        "best_pv": attr["best_pv"],
    }


def _save_blunder_npz(
    items: List[Dict[str, Any]],
    out_npz_path: str,
    in_channels: int = 62,
) -> Dict[str, Any]:
    """将挖掘出的错题样本编码保存为与 `p2_dual_distill.py` 完全兼容的 `.npz`。"""
    n = len(items)
    if n == 0:
        return {"samples": 0, "npz_path": None}

    eff_ch = max(int(in_channels), NUM_CHANNELS)
    states_arr = np.empty((n, eff_ch, 12, 5), dtype=np.float32)
    masks_arr = np.zeros((n, ACTION_SPACE_SIZE), dtype=bool)
    human_acts = np.full(n, -1, dtype=np.int16)  # 置 -1 确保蒸馏 100% 对齐强教师正解，不融合错误实战步
    phases_arr = np.empty(n, dtype=np.int8)
    values_arr = np.empty(n, dtype=np.float32)
    val_cls_arr = np.empty(n, dtype=np.int8)
    has_val_arr = np.empty(n, dtype=bool)

    t_indices = np.full((n, MAX_LEGAL_ACTIONS), -1, dtype=np.int16)
    t_scores = np.zeros((n, MAX_LEGAL_ACTIONS), dtype=np.float32)
    t_best = np.zeros(n, dtype=np.float32)
    t_depth = np.zeros(n, dtype=np.int8)
    t_degraded = np.zeros(n, dtype=bool)

    for i, it in enumerate(items):
        pub_st: GameState = it["pub_state"]
        states_arr[i] = encode_state_np(
            pub_st, seat=pub_st.turn, world=None, history_counts=it["history_counts"], in_channels=eff_ch
        )
        masks_arr[i] = legal_action_mask(pub_st)
        phases_arr[i] = int(it["phase"])
        values_arr[i] = float(it["target_val"])
        val_cls_arr[i] = int(it["val_class"])
        has_val_arr[i] = bool(it["has_val"])

        pairs = it["pairs"]
        k = min(len(pairs), MAX_LEGAL_ACTIONS)
        for j in range(k):
            t_indices[i, j] = int(pairs[j][0])
            t_scores[i, j] = float(pairs[j][1])
        t_best[i] = float(it["best_raw_score"])
        t_depth[i] = int(it["depth_reached"])
        t_degraded[i] = bool(it["degraded"])

    assert float(np.abs(states_arr[:, 35]).max()) == 0.0, "致命违规：错题集张量第 35 通道必须恒为 0.0！"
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
    return {"samples": n, "npz_path": out_npz_path, "sha256": h.hexdigest()}


def build_anchored_blunder_dataset(
    blunder_dir: str = "datasets/blunder_bank_62ch",
    anchor_dir: str = "datasets/p2_teacher_v5_breakout_62ch",
    out_dir: str = "datasets/p2_anchored_blunder_62ch",
    *,
    blunder_ratio: float = 0.20,
    max_anchor_samples: int = 8000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """将实战错题集与原高质量蒸馏基座按指定配比（默认 20% 错题 : 80% 锚定集）融合，防微调灾难性遗忘。"""
    b_tr_path = os.path.join(blunder_dir, "train.npz")
    a_tr_path = os.path.join(anchor_dir, "train.npz")
    if not os.path.isfile(b_tr_path):
        raise FileNotFoundError(f"缺少错题训练集: {b_tr_path}")
    if not os.path.isfile(a_tr_path):
        raise FileNotFoundError(f"缺少锚定基座集: {a_tr_path}")

    rng = np.random.RandomState(seed)
    keys = [
        "states", "masks", "human_actions", "phases", "values", "val_classes",
        "has_values", "teacher_act_indices", "teacher_act_scores",
        "teacher_best_score", "teacher_depth_reached", "teacher_degraded",
    ]

    with np.load(b_tr_path) as b_npz, np.load(a_tr_path) as a_npz:
        n_b = int(b_npz["states"].shape[0])
        n_a_total = int(a_npz["states"].shape[0])
        n_a = min(n_a_total, int(max_anchor_samples))
        a_sel = rng.choice(n_a_total, size=n_a, replace=False) if n_a < n_a_total else np.arange(n_a_total)

        eff_ratio = min(0.50, max(0.05, float(blunder_ratio)))
        target_b = max(n_b, int(round(n_a * eff_ratio / (1.0 - eff_ratio))))
        # 按三阶段均衡配额 (Opening 25% / Midgame 35% / Endgame 40%) 分层抽样错题，
        # 防止残局错题自然占比过高 (>80%) 冲淡开中局策略表征。
        b_phases = b_npz["phases"].astype(np.int64)
        quotas = (0.25, 0.35, 0.40)
        b_sel_parts: List[np.ndarray] = []
        for ph, q in enumerate(quotas):
            ph_idx = np.where(b_phases == ph)[0]
            if len(ph_idx) == 0:
                continue
            q_cnt = max(1, int(round(target_b * q)))
            b_sel_parts.append(rng.choice(ph_idx, size=q_cnt, replace=(q_cnt > len(ph_idx))))
        if b_sel_parts:
            b_sel = np.concatenate(b_sel_parts, axis=0)
            if len(b_sel) > target_b:
                b_sel = b_sel[:target_b]
            elif len(b_sel) < target_b:
                extra = rng.choice(n_b, size=(target_b - len(b_sel)), replace=True)
                b_sel = np.concatenate([b_sel, extra], axis=0)
        else:
            b_sel = rng.choice(n_b, size=target_b, replace=(target_b > n_b))

        merged = {}
        perm = rng.permutation(n_a + target_b)
        for k in keys:
            cat = np.concatenate([a_npz[k][a_sel], b_npz[k][b_sel]], axis=0)
            merged[k] = cat[perm]

    assert float(np.abs(merged["states"][:, 35]).max()) == 0.0, "违规：融合集 ch35 必须恒为 0.0！"
    os.makedirs(out_dir, exist_ok=True)
    out_tr = os.path.join(out_dir, "train.npz")
    np.savez_compressed(out_tr, **merged)

    # 验证集保留错题独立验证集（若存在），便于直接观测错题修复率；否则回退锚定 val.npz
    b_va_path = os.path.join(blunder_dir, "val.npz")
    a_va_path = os.path.join(anchor_dir, "val.npz")
    out_va = os.path.join(out_dir, "val.npz")
    import shutil
    if os.path.isfile(b_va_path):
        shutil.copyfile(b_va_path, out_va)
    elif os.path.isfile(a_va_path):
        shutil.copyfile(a_va_path, out_va)

    summary = {
        "out_dir": out_dir,
        "raw_blunder_train": n_b,
        "oversampled_blunder_train": int(target_b),
        "anchor_train": int(n_a),
        "merged_train_samples": int(n_a + target_b),
        "effective_blunder_share": round(target_b / max(1, n_a + target_b), 4),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_games_blunder_pipeline(
    games_dir: str = "games",
    out_json_path: str = "reports/games_blunder_bank.json",
    out_md_path: str = "reports/games_blunder_attribution.md",
    out_dataset_dir: str = "datasets/blunder_bank_62ch",
    *,
    model_path: Optional[str] = None,
    min_plies: int = 12,
    max_candidates: int = 360,
    regret_threshold: float = 18.0,
    depth: int = 3,
    endgame_max_depth: int = 7,
    time_limit_ms: int = 450,
    teacher_nnue_weight: float = 0.40,
    teacher_nnue_path: Optional[str] = None,
    workers: int = 0,
    in_channels: int = 62,
    device: Optional[str] = None,
    seed: int = 2026,
) -> Dict[str, Any]:
    """端到端扫描 `games/*.json`，完成分差断崖初筛、C++ 深搜验真、反事实归因与零泄漏 `.npz` 导出。"""
    t0 = time.perf_counter()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    eff_model_path = default_v3_model_path() if model_path is None else model_path
    net: Optional[JunqiNet] = None
    if eff_model_path and eff_model_path != "__none__" and os.path.isfile(eff_model_path):
        net = JunqiNet.load_from_file(eff_model_path, device=device)

    all_files: List[str] = []
    for gdir in [d.strip() for d in str(games_dir).split(",") if d.strip()]:
        all_files.extend(sorted(glob.glob(os.path.join(gdir, "*.json"))))
    cfg = RuleConfig()

    # ---------------- Stage 1: 重演全部历史对局并计算静态跳变与候选快照 ----------------
    valid_games = 0
    total_plies_scanned = 0
    step_pool: List[Dict[str, Any]] = []
    seen_zobrist: set[int] = set()

    for fpath in all_files:
        fname = os.path.basename(fpath)
        try:
            with open(fpath, encoding="utf-8") as f:
                rec = json.load(f)
        except Exception:
            continue
        moves = rec.get("moves") or []
        if len(moves) < min_plies or ("seed" not in rec and not rec.get("init_state_json")):
            continue

        try:
            if rec.get("init_state_json"):
                st = GameState.from_json(rec["init_state_json"], cfg)
            else:
                st = deal(random.Random(int(rec["seed"])), cfg)
            states_pub: List[GameState] = []
            hist_snaps: List[Dict[Any, int]] = []
            evals_seat0: List[float] = []
            parsed_acts: List[Action] = []
            seen_counts = Counter([position_key(st)])

            ok = True
            for mv in moves:
                act = Action(
                    mv["kind"],
                    tuple(mv["frm"]),
                    tuple(mv["to"]) if mv.get("to") else None,
                )
                if act not in st.legal_actions():
                    ok = False
                    break
                pub = scrub_public_state(st)
                states_pub.append(pub)
                hist_snaps.append(dict(seen_counts))
                evals_seat0.append(float(evaluate_expert(pub, 0)) if pub.seat_color.get(0) else 0.0)
                parsed_acts.append(act)
                st = st.apply(act)
                seen_counts[position_key(st)] += 1
            if not ok or not states_pub:
                continue
            final_pub = scrub_public_state(st)
            final_ev0 = float(evaluate_expert(final_pub, 0)) if final_pub.seat_color.get(0) else 0.0
            evals_seat0.append(final_ev0)
        except Exception:
            continue

        valid_games += 1
        total_plies_scanned += len(parsed_acts)

        # 提取终局真值（用于 Value 监督：明确胜负 ±1，正规和棋 0）
        w_seat = st.winner if st.winner is not None else rec.get("winner")
        w_reason = st.win_reason or rec.get("reason", "")
        is_decided = w_seat in (0, 1)
        is_draw = (w_seat == -1) and w_reason in ("no_capture", "repetition", "max_plies", "agreed_draw", "draw")
        winner_color = st.seat_color.get(w_seat) if is_decided else None

        human_seat = rec.get("human_seat")
        matchup = rec.get("matchup") or ""
        is_pure_ai_match = bool(matchup) and ("vs" in matchup.lower())

        for i, (pub, act, mv) in enumerate(zip(states_pub, parsed_acts, moves)):
            legal_acts = pub.legal_actions()
            my_color = pub.my_color()
            if my_color is None or len(legal_acts) < 2 or pub.is_terminal():
                continue

            z_key = compute_zobrist(pub)
            if z_key in seen_zobrist:
                continue
            seen_zobrist.add(z_key)

            seat = pub.turn
            sign = 1.0 if seat == 0 else -1.0
            ev_before = evals_seat0[i] * sign
            ev_after_1 = evals_seat0[min(i + 1, len(evals_seat0) - 1)] * sign
            ev_after_2 = evals_seat0[min(i + 2, len(evals_seat0) - 1)] * sign
            swing_1ply = ev_after_1 - ev_before
            swing_2ply = ev_after_2 - ev_before

            actor_role = "ai" if (is_pure_ai_match or mv.get("engine") or seat != human_seat) else "human"
            engine_tag = mv.get("engine") or (rec.get("engine_type", "ai") if actor_role == "ai" else "human")

            has_val = False
            target_val = 0.0
            val_class = -1
            if is_decided and winner_color is not None:
                has_val = True
                won = (my_color == winner_color)
                val_class = 0 if won else 2
                target_val = 1.0 if won else -1.0
            elif is_draw:
                has_val = True
                val_class = 1
                target_val = 0.0

            step_pool.append({
                "source_file": fname,
                "seed": int(rec["seed"]),
                "ply": int(pub.ply),
                "seat": int(seat),
                "actor_role": actor_role,
                "engine_tag": str(engine_tag),
                "pub_state": pub,
                "history_counts": hist_snaps[i],
                "played_act": act,
                "phase": detect_phase(pub),
                "eval_before": round(ev_before, 1),
                "swing_1ply": round(swing_1ply, 1),
                "swing_2ply": round(swing_2ply, 1),
                "has_val": has_val,
                "target_val": target_val,
                "val_class": val_class,
            })

    # 批量跑一次神经网络，补充裸网先验分歧与胜率跳变信号
    nn_preds = _batch_nn_predict(
        net,
        [s["pub_state"] for s in step_pool],
        [s["history_counts"] for s in step_pool],
        in_channels=in_channels,
        device=device,
    )

    for s, pred in zip(step_pool, nn_preds):
        s["nn_top1_idx"] = pred["nn_top1_idx"]
        s["nn_top1_prob"] = pred["nn_top1_prob"]
        s["nn_val"] = pred["nn_val"]
        p_idx = action_to_index(s["played_act"])
        probs = pred["probs"]
        played_prob = float(probs[p_idx]) if (probs is not None and 0 <= p_idx < ACTION_SPACE_SIZE) else 0.0
        s["nn_played_prob"] = round(played_prob, 4)

        # 综合可疑度打分（用于 Stage 2 候选优先级排序：分差骤降 + 裸网实战强分歧 + 高危弃营/炸弹）
        drop_score = max(0.0, -s["swing_2ply"]) + 0.6 * max(0.0, -s["swing_1ply"])
        disagree_bonus = 22.0 if (pred["nn_top1_idx"] >= 0 and pred["nn_top1_idx"] != p_idx and played_prob < 0.12) else 0.0
        act = s["played_act"]
        tactical_risk = 0.0
        if act.kind == "move" and is_camp(act.frm) and not is_camp(act.to):
            tactical_risk += 20.0
        if s["actor_role"] == "ai":
            tactical_risk += 8.0  # 优先审计 AI 对局回合
        s["suspicion_score"] = round(drop_score + disagree_bonus + tactical_risk, 2)

    # 选择进入 Stage 2 C++ 强教师深搜的候选集
    if max_candidates and max_candidates > 0 and len(step_pool) > max_candidates:
        candidates = sorted(step_pool, key=lambda x: x["suspicion_score"], reverse=True)[:max_candidates]
    else:
        candidates = list(step_pool)

    # ---------------- Stage 2 & 3: 多进程 C++ 强教师深搜验真与反事实归因 ----------------
    eff_workers = int(workers) if workers and workers > 0 else min(6, max(1, (os.cpu_count() or 4) // 2))
    payloads = [
        (
            c["pub_state"].to_json(),
            {"kind": c["played_act"].kind, "frm": list(c["played_act"].frm),
             "to": list(c["played_act"].to) if c["played_act"].to else None},
            int(c["nn_top1_idx"]),
            float(regret_threshold),
        )
        for c in candidates
    ]

    audit_results: List[Dict[str, Any]] = []
    if eff_workers > 1 and len(payloads) >= 8:
        chunksize = max(1, min(8, len(payloads) // (eff_workers * 3) or 1))
        with mp.Pool(
            processes=eff_workers,
            initializer=_init_audit_worker,
            initargs=(depth, endgame_max_depth, time_limit_ms, seed, teacher_nnue_weight, teacher_nnue_path),
        ) as pool:
            for res in pool.imap(_audit_worker_task, payloads, chunksize=chunksize):
                audit_results.append(res)
    else:
        _init_audit_worker(depth, endgame_max_depth, time_limit_ms, seed, teacher_nnue_weight, teacher_nnue_path)
        for pl in payloads:
            audit_results.append(_audit_worker_task(pl))

    # ---------------- Stage 4: 分类汇总、报告生成与零泄漏 .npz 导出 ----------------
    ai_decision_blunders: List[Dict[str, Any]] = []
    nn_latent_blunders: List[Dict[str, Any]] = []
    human_blunders: List[Dict[str, Any]] = []
    bad_flip_luck_cases: List[Dict[str, Any]] = []
    training_items: List[Dict[str, Any]] = []
    cause_counter: Counter = Counter()
    phase_counter: Counter = Counter()

    for c, ar in zip(candidates, audit_results):
        if ar["degraded"] or not ar["pairs"]:
            continue

        pub_st: GameState = c["pub_state"]
        played_act: Action = c["played_act"]
        best_act: Optional[Action] = ar["best_action"]
        nn_act = index_to_action(c["nn_top1_idx"]) if c["nn_top1_idx"] >= 0 else None

        verdict = classify_outcome_vs_regret(
            played_kind=played_act.kind,
            engine_regret=ar["engine_regret"],
            nn_regret=ar["nn_regret"],
            eval_swing_2ply=c["swing_2ply"],
            regret_threshold=regret_threshold,
        )

        # Value 严重失准检测（裸网胜率与深搜估值反号或偏差过大）
        teacher_v_tanh = math.tanh(max(-WIN_SCORE, min(WIN_SCORE, ar["best_raw_score"])) / 180.0)
        nn_val_err = abs(float(c["nn_val"]) - teacher_v_tanh) if net is not None else 0.0

        attr = ar["attribution"] or {}
        record_entry = {
            "source_file": c["source_file"],
            "seed": c["seed"],
            "ply": c["ply"],
            "phase": {0: "opening", 1: "midgame", 2: "endgame"}.get(c["phase"], "midgame"),
            "seat": c["seat"],
            "actor_role": c["actor_role"],
            "engine": c["engine_tag"],
            "verdict": verdict,
            "played_action": format_public_action(pub_st, played_act),
            "nn_top1_action": format_public_action(pub_st, nn_act) if nn_act else None,
            "nn_top1_prob": c["nn_top1_prob"],
            "nn_played_prob": c["nn_played_prob"],
            "nn_val": c["nn_val"],
            "teacher_best_action": format_public_action(pub_st, best_act),
            "teacher_best_raw": round(ar["best_raw_score"], 2),
            "played_raw": round(ar["played_raw_score"], 2),
            "engine_regret": ar["engine_regret"],
            "nn_regret": ar["nn_regret"],
            "nn_val_error": round(nn_val_err, 3),
            "eval_swing_2ply": c["swing_2ply"],
            "depth_reached": ar["depth_reached"],
            "root_cause": attr.get("root_cause", "positional_tempo_or_camp_loss"),
            "root_cause_cn": attr.get("root_cause_cn", "争营失先 / 阵型控制让位"),
            "reason_cn": attr.get("reason_cn", ""),
            "refutation_pv": attr.get("refutation_pv", []),
            "best_pv": attr.get("best_pv", []),
        }

        if verdict == "bad_flip_luck":
            bad_flip_luck_cases.append(record_entry)
            continue

        is_engine_err = ar["engine_regret"] >= regret_threshold
        is_nn_err = (ar["nn_regret"] >= regret_threshold) or (nn_val_err >= 0.45)

        if is_engine_err:
            if c["actor_role"] == "ai":
                ai_decision_blunders.append(record_entry)
                cause_counter[record_entry["root_cause"]] += 1
                phase_counter[record_entry["phase"]] += 1
            else:
                human_blunders.append(record_entry)
        elif ar["nn_regret"] >= regret_threshold:
            nn_latent_blunders.append(record_entry)
            cause_counter[record_entry["root_cause"]] += 1
            phase_counter[record_entry["phase"]] += 1

        if is_engine_err or is_nn_err:
            training_items.append({
                "source_file": c["source_file"],
                "seed": c["seed"],
                "pub_state": pub_st,
                "history_counts": c["history_counts"],
                "phase": c["phase"],
                "has_val": c["has_val"],
                "target_val": c["target_val"],
                "val_class": c["val_class"],
                "pairs": ar["pairs"],
                "best_raw_score": ar["best_raw_score"],
                "depth_reached": ar["depth_reached"],
                "degraded": ar["degraded"],
            })

    ai_decision_blunders.sort(key=lambda x: x["engine_regret"], reverse=True)
    nn_latent_blunders.sort(key=lambda x: x["nn_regret"], reverse=True)
    human_blunders.sort(key=lambda x: x["engine_regret"], reverse=True)

    # 按同种子/对局血缘组（Seed/Game-Level）稳定哈希划分 train / val，严禁配对同牌或同局跨集泄漏
    def _lineage_key(it: Dict[str, Any]) -> str:
        return f"seed_{it['seed']}" if it.get("seed") is not None else str(it["source_file"])

    unique_groups = sorted({_lineage_key(it) for it in training_items})
    val_groups_set: set[str] = set()
    if len(unique_groups) >= 2:
        n_val_g = max(1, int(round(len(unique_groups) * 0.20)))
        ranked_g = sorted(
            unique_groups,
            key=lambda g: hashlib.md5(f"{seed}:{g}".encode("utf-8")).hexdigest(),
        )
        val_groups_set = set(ranked_g[:n_val_g])

    train_items = [it for it in training_items if _lineage_key(it) not in val_groups_set]
    val_items = [it for it in training_items if _lineage_key(it) in val_groups_set]

    os.makedirs(out_dataset_dir, exist_ok=True)
    tr_info = _save_blunder_npz(train_items, os.path.join(out_dataset_dir, "train.npz"), in_channels=in_channels)
    va_info = _save_blunder_npz(val_items, os.path.join(out_dataset_dir, "val.npz"), in_channels=in_channels)

    ds_meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "games_dir": games_dir,
        "model_audited": eff_model_path,
        "in_channels": in_channels,
        "teacher_depth": depth,
        "endgame_max_depth": endgame_max_depth,
        "regret_threshold": regret_threshold,
        "leak_free_game_split": True,
        "train_games": sorted({it["source_file"] for it in train_items}),
        "val_games": sorted({it["source_file"] for it in val_items}),
        "train_samples": tr_info["samples"],
        "val_samples": va_info["samples"],
        "train_sha256": tr_info.get("sha256"),
        "val_sha256": va_info.get("sha256"),
    }
    with open(os.path.join(out_dataset_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(ds_meta, f, ensure_ascii=False, indent=2)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "valid_games": valid_games,
        "total_plies_scanned": total_plies_scanned,
        "unique_public_positions": len(step_pool),
        "deep_audited_candidates": len(candidates),
        "ai_decision_blunders": len(ai_decision_blunders),
        "nn_latent_blunders": len(nn_latent_blunders),
        "human_blunders": len(human_blunders),
        "bad_flip_luck_filtered": len(bad_flip_luck_cases),
        "root_cause_counts": dict(cause_counter),
        "phase_counts": dict(phase_counter),
        "exported_train_samples": tr_info["samples"],
        "exported_val_samples": va_info["samples"],
        "elapsed_sec": elapsed,
        "out_json": out_json_path,
        "out_md": out_md_path,
        "out_dataset_dir": out_dataset_dir,
    }

    os.makedirs(os.path.dirname(out_json_path) or ".", exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "ai_decision_blunders": ai_decision_blunders,
            "nn_latent_blunders": nn_latent_blunders,
            "bad_flip_luck_cases": bad_flip_luck_cases[:30],
            "human_blunders": human_blunders[:30],
        }, f, ensure_ascii=False, indent=2)

    _write_markdown_report(
        out_md_path, summary, ai_decision_blunders, nn_latent_blunders, bad_flip_luck_cases, eff_model_path
    )
    return summary


def _write_markdown_report(
    out_md_path: str,
    summary: Dict[str, Any],
    ai_blunders: List[Dict[str, Any]],
    nn_blunders: List[Dict[str, Any]],
    luck_cases: List[Dict[str, Any]],
    model_path: str,
) -> None:
    lines = [
        "# 实战历史对局（`games/`）分差断崖捕获与反事实归因报告",
        "",
        f"- **扫描范围**：有效长局 **{summary['valid_games']}** 局（共 **{summary['total_plies_scanned']}** 手，去重公共态 **{summary['unique_public_positions']}** 个）",
        f"- **审计模型**：`{model_path}`  |  **深搜验真候选**：**{summary['deep_audited_candidates']}** 步  |  **耗时**：`{summary['elapsed_sec']}s`",
        f"- **捕获结果拆分**：",
        f"  - **AI 实战真失误（Engine Decision Blunders）**：**{summary['ai_decision_blunders']}** 处（实战落子显著劣于深搜最优解）",
        f"  - **神经网络潜伏盲区（NN Policy Latent Blunders）**：**{summary['nn_latent_blunders']}** 处（实战被搜索救回，但裸网首选仍会大亏）",
        f"  - **已自动剥离的纯翻牌坏运气（Bad Flip Luck）**：**{summary['bad_flip_luck_filtered']}** 处（翻前属最优概率选择，仅因翻出敌主力掉分，**不计入错题**）",
        f"- **导出零泄漏 62ch 错题集**：`{summary['out_dataset_dir']}`（Train **{summary['exported_train_samples']}** 条 / Val **{summary['exported_val_samples']}** 条，按对局严格隔离）",
        "",
        "## 一、AI 与神经网络高频失误根因分布",
        "",
        "| 根因代码 | 战术病灶说明 | 次数 | 占比 |",
        "| :--- | :--- | :---: | :---: |",
    ]
    total_c = max(1, sum(summary["root_cause_counts"].values()))
    for code, cnt in sorted(summary["root_cause_counts"].items(), key=lambda kv: kv[1], reverse=True):
        lines.append(
            f"| `{code}` | {ROOT_CAUSE_LABELS.get(code, code)} | **{cnt}** | {cnt / total_c:.1%} |"
        )

    lines.extend(["", "## 二、AI 实战典型高后悔恶手深度解剖（Top 12）", ""])
    if not ai_blunders:
        lines.append("> 未检出超过后悔阈值的 AI 实战决策恶手。")
    else:
        for idx, b in enumerate(ai_blunders[:12], 1):
            lines.extend([
                f"### #{idx} [{b['root_cause_cn']}] `{b['source_file']}` · 第 {b['ply']} 手（`{b['phase']}` · `{b['engine']}`）",
                f"- **实战恶手**：`{b['played_action']}`（原始分 `{b['played_raw']}`，裸网给该步概率 `{b['nn_played_prob']:.1%}`）",
                f"- **深搜正解**：`{b['teacher_best_action']}` ⭐（原始分 `{b['teacher_best_raw']}`，`d={b['depth_reached']}`，**战术后悔值 `{b['engine_regret']}`**）",
                f"- **裸网首选**：`{b['nn_top1_action']}`（概率 `{b['nn_top1_prob']:.1%}`，裸网后悔值 `{b['nn_regret']}`）",
                f"- **反驳主变**：`{' -> '.join(b['refutation_pv'])}`",
                f"- **错因剖析**：{b['reason_cn']}",
                "",
            ])

    lines.extend(["", "## 三、神经网络潜伏先验盲区（实战被搜索救回，但裸网想犯错 Top 10）", ""])
    if not nn_blunders:
        lines.append("> 未检出额外的裸网先验盲区。")
    else:
        for idx, b in enumerate(nn_blunders[:10], 1):
            lines.extend([
                f"### #{idx} [{b['root_cause_cn']}] `{b['source_file']}` · 第 {b['ply']} 手（`{b['phase']}`）",
                f"- **裸网错误首选**：`{b['nn_top1_action']}`（置信度 `{b['nn_top1_prob']:.1%}`，**裸网后悔值 `{b['nn_regret']}`**）",
                f"- **深搜/实战正解**：`{b['teacher_best_action']}` ⭐（实战走 `{b['played_action']}`）",
                f"- **错因剖析**：{b['reason_cn']}",
                "",
            ])

    if luck_cases:
        lines.extend(["", "## 四、被正确豁免的『纯翻牌坏运气』示例（防事后诸葛亮偏置）", ""])
        for b in luck_cases[:5]:
            lines.append(
                f"- `{b['source_file']}` 第 {b['ply']} 手 `{b['played_action']}`：翻后 2 手盘面掉分 `{b['eval_swing_2ply']}`，"
                f"但翻前深搜后悔值仅 `{b['engine_regret']}`（属正确概率决策，已自动豁免不入错题惩罚）。"
            )

    lines.extend([
        "",
        "## 五、靶向纠错微调用法（防遗忘 80/20 锚定蒸馏）",
        "",
        "```powershell",
        "# 1. 将新挖掘错题集与 V3.2 强教师基座按 20% : 80% 混合构建防遗忘微调集",
        "..\\venv_junqi_engine\\Scripts\\python.exe -m junqi mine_game_blunders --merge-anchor datasets/p2_teacher_v5_breakout_62ch --merged-out datasets/p2_anchored_blunder_62ch",
        "",
        "# 2. 基于现有 V3.2 最优模型执行短周期外科手术式 KL 锚定靶向微调",
        "..\\venv_junqi_engine\\Scripts\\python.exe -c \"from junqi.blunder_attribution import finetune_on_blunders; finetune_on_blunders()\"",
        "```",
        "",
    ])

    os.makedirs(os.path.dirname(out_md_path) or ".", exist_ok=True)
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def evaluate_blunder_npz(
    net: JunqiNet,
    npz_path: str,
    *,
    temperature: float = 20.0,
    regret_threshold: float = 18.0,
    batch_size: int = 256,
    device: str = "cpu",
) -> Dict[str, Any]:
    """在 `.npz` 教师数据集（错题验证集或常规验证集）上量化裸网 Top-1 命中率、KL、平均战术后悔值与恶手率。"""
    from .p2_dual_distill import build_soft_policy_targets

    with np.load(npz_path) as d:
        states = d["states"]
        masks = d["masks"]
        t_idx = d["teacher_act_indices"]
        t_sc = d["teacher_act_scores"]
        deg = d["teacher_degraded"].astype(bool)
        pi_t, _, top1_t = build_soft_policy_targets(
            t_idx, t_sc, masks, d["human_actions"], deg,
            temperature=temperature, tac_min_spread=0.0, human_blend=0.0,
        )

    valid = np.where(~deg)[0]
    if len(valid) == 0:
        return {"samples": 0, "kl": 0.0, "teacher_top1": 0.0, "mean_regret": 0.0, "blunder_rate": 0.0}

    import torch.nn as nn
    nn.Module.train(net, False)

    tot_kl = 0.0
    hits = 0
    regrets: List[float] = []
    blunders = 0

    with torch.no_grad():
        for b0 in range(0, len(valid), batch_size):
            sel = valid[b0: b0 + batch_size]
            xs = torch.from_numpy(states[sel]).float().to(device)
            ms = torch.from_numpy(masks[sel]).bool().to(device)
            ts = torch.from_numpy(pi_t[sel]).float().to(device)
            t1 = top1_t[sel]

            logits, _ = net(xs, legal_mask=ms)
            log_p = F.log_softmax(logits, dim=-1)
            kl = (ts * (torch.log(ts.clamp_min(1e-9)) - log_p)).sum(dim=-1)
            tot_kl += float(kl.sum().item())
            preds = logits.argmax(dim=-1).cpu().numpy()

            for k_i, row_idx in enumerate(sel):
                p_act = int(preds[k_i])
                if p_act == int(t1[k_i]):
                    hits += 1
                row_inds = t_idx[row_idx]
                row_scs = t_sc[row_idx]
                valid_cols = row_inds >= 0
                if not valid_cols.any():
                    continue
                v_inds = row_inds[valid_cols]
                v_scs = row_scs[valid_cols]
                best_raw = float(v_scs.max())
                match = np.where(v_inds == p_act)[0]
                pred_raw = float(v_scs[match[0]]) if len(match) > 0 else float(v_scs.min())
                reg = _compute_regret(best_raw, pred_raw)
                regrets.append(reg)
                if reg >= regret_threshold:
                    blunders += 1

    n_v = len(valid)
    n_r = max(1, len(regrets))
    return {
        "samples": int(n_v),
        "kl": round(tot_kl / n_v, 4),
        "teacher_top1": round(hits / n_v, 4),
        "mean_regret": round(float(np.mean(regrets)) if regrets else 0.0, 2),
        "blunder_rate": round(blunders / n_r, 4),
    }


def finetune_on_blunders(
    merged_dir: str = "datasets/p2_anchored_blunder_62ch",
    blunder_val_npz: str = "datasets/blunder_bank_62ch/val.npz",
    normal_val_npz: str = "datasets/p2_teacher_v5_breakout_62ch/val.npz",
    p1_dir: str = "datasets/p1_v6_62ch",
    base_model: str = "models/v3_2_62ch_breakout_best.pt",
    out_path: str = "models/v3_2_blunder_fixed_cand.pt",
    *,
    epochs: int = 8,
    batch_size: int = 256,
    backbone_lr: float = 1.5e-5,
    policy_lr: float = 6e-5,
    unfreeze_last_blocks: int = 4,
    anchor_kl_weight: float = 0.25,
    value_preserve_weight: float = 1.0,
    temperature: float = 20.0,
    seed: int = 2026,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """基于已收敛 V3.2 模型执行外科手术式靶向错题微调（保留 Value 头权重、锁定 BN 统计、双重信任域防遗忘）。"""
    import torch.nn as nn
    from .p2_dual_distill import build_soft_policy_targets, evaluate_value_health, load_p1_arrays

    protected = {
        os.path.abspath("models/best.pt"),
        os.path.abspath("models/v3_2_62ch_breakout_best.pt"),
        os.path.abspath("models/v3_1_62ch_micro_best.pt"),
    }
    if os.path.abspath(out_path) in protected:
        raise ValueError(f"硬约束拦截：禁止直接覆盖受保护模型 {out_path}！")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    tr_path = os.path.join(merged_dir, "train.npz")
    with np.load(tr_path) as d:
        tr_states = d["states"].copy()
        tr_masks = d["masks"].copy()
        tr_deg = d["teacher_degraded"].astype(bool)
        tr_pi, tr_w, _ = build_soft_policy_targets(
            d["teacher_act_indices"], d["teacher_act_scores"], tr_masks,
            d["human_actions"], tr_deg, temperature=temperature, tac_min_spread=8.0, human_blend=0.0,
        )
    assert float(np.abs(tr_states[:, 35]).max()) == 0.0, "违规：微调集 ch35 必须恒为 0.0！"

    ref_net = JunqiNet.load_from_file(base_model, device=device)
    net = JunqiNet.load_from_file(base_model, device=device)
    nn.Module.train(ref_net, False)
    for p in ref_net.parameters():
        p.requires_grad = False

    # 仅解冻最后 K 个残差块 + policy_head，冻结前部卷积、BN 统计量与 value_head/value_scalar
    n_blocks = len(net.blocks)
    start_blk = max(0, n_blocks - int(unfreeze_last_blocks))
    bb_params: List[torch.nn.Parameter] = []
    pol_params: List[torch.nn.Parameter] = []

    for name, p in net.named_parameters():
        p.requires_grad = False
        if name.startswith("policy_head."):
            p.requires_grad = True
            pol_params.append(p)
        elif name.startswith("blocks."):
            blk_idx = int(name.split(".")[1])
            if blk_idx >= start_blk:
                p.requires_grad = True
                bb_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": backbone_lr, "weight_decay": 1e-4},
            {"params": pol_params, "lr": policy_lr, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=backbone_lr * 0.2
    )

    p1_val = load_p1_arrays(p1_dir, "val")
    base_blunder_m = evaluate_blunder_npz(net, blunder_val_npz, temperature=temperature, device=device)
    base_normal_m = evaluate_blunder_npz(net, normal_val_npz, temperature=temperature, device=device)
    base_val_h = evaluate_value_health(net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)

    print(
        f"[Surgical-FT] 基座初始 | 独立错题集(n={base_blunder_m['samples']}): "
        f"Top1={base_blunder_m['teacher_top1']:.1%} Regret={base_blunder_m['mean_regret']:.2f} "
        f"BlunderRate={base_blunder_m['blunder_rate']:.1%} KL={base_blunder_m['kl']:.4f} | "
        f"常规集(n={base_normal_m['samples']}): Top1={base_normal_m['teacher_top1']:.1%} KL={base_normal_m['kl']:.4f} | "
        f"p1_val AUC={base_val_h['auc']:.4f}",
        flush=True,
    )

    best_score = -1e9
    best_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
    best_ep = 0
    history: List[Dict[str, Any]] = []
    n_train = len(tr_states)

    for ep in range(1, epochs + 1):
        # 关键保护：子模块（尤其 BatchNorm2d）全程维持 eval 态，防止过采样错题冲刷全局 BN 均值方差
        nn.Module.train(net, False)

        order = rng.permutation(n_train)
        ep_loss = 0.0
        steps = 0
        for b0 in range(0, n_train, batch_size):
            idx = order[b0: b0 + batch_size]
            if len(idx) < 2:
                continue
            xs = torch.from_numpy(tr_states[idx]).float().to(device)
            ms = torch.from_numpy(tr_masks[idx]).bool().to(device)
            ts = torch.from_numpy(tr_pi[idx]).float().to(device)
            ws = torch.from_numpy(tr_w[idx]).float().to(device)

            logits, v_logits = net(xs, legal_mask=ms)
            log_p = F.log_softmax(logits, dim=-1)
            ce = -(ts * log_p).sum(dim=-1)
            pol_loss = (ce * ws).sum() / ws.sum().clamp_min(1e-6)

            with torch.no_grad():
                ref_logits, ref_v_logits = ref_net(xs, legal_mask=ms)
                ref_probs = F.softmax(ref_logits, dim=-1)

            kl_anchor = (ref_probs * (torch.log(ref_probs.clamp_min(1e-9)) - log_p)).sum(dim=-1).mean()
            v_preserve = F.mse_loss(v_logits, ref_v_logits)
            loss = pol_loss + anchor_kl_weight * kl_anchor + value_preserve_weight * v_preserve

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params + pol_params, max_norm=2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            steps += 1

        scheduler.step()
        cur_blunder = evaluate_blunder_npz(net, blunder_val_npz, temperature=temperature, device=device)
        cur_normal = evaluate_blunder_npz(net, normal_val_npz, temperature=temperature, device=device)
        cur_val_h = evaluate_value_health(net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)

        val_ok = (
            not cur_val_h["collapse_warning"]
            and float(cur_val_h["auc"]) >= float(base_val_h["auc"]) - 0.005
            and cur_normal["kl"] <= base_normal_m["kl"] + 0.03
        )
        # 综合评分：错题集平均后悔下降 + 常规集 KL 改善
        sel_metric = (
            (base_blunder_m["mean_regret"] - cur_blunder["mean_regret"]) * 1.0
            + (base_blunder_m["kl"] - cur_blunder["kl"]) * 25.0
            + (base_normal_m["kl"] - cur_normal["kl"]) * 40.0
        )

        row = {
            "epoch": ep,
            "loss": round(ep_loss / max(1, steps), 4),
            "blunder_val": cur_blunder,
            "normal_val": cur_normal,
            "p1_val_auc": round(float(cur_val_h["auc"]), 4),
            "guard_ok": bool(val_ok),
            "sel_metric": round(sel_metric, 3),
        }
        history.append(row)
        print(
            f"[Surgical-FT] Ep {ep:02d}/{epochs} | loss={row['loss']:.4f} | "
            f"错题Val: Top1={cur_blunder['teacher_top1']:.1%} Regret={cur_blunder['mean_regret']:.2f} "
            f"Blunder={cur_blunder['blunder_rate']:.1%} KL={cur_blunder['kl']:.4f} | "
            f"常规Val: Top1={cur_normal['teacher_top1']:.1%} KL={cur_normal['kl']:.4f} | "
            f"AUC={row['p1_val_auc']:.4f} {'✅' if val_ok else '⚠️guard'}",
            flush=True,
        )

        if val_ok and sel_metric > best_score:
            best_score = sel_metric
            best_sd = {k: t.detach().clone() for k, t in net.state_dict().items()}
            best_ep = ep

    for p in net.parameters():
        p.requires_grad = True
    net.load_state_dict(best_sd)
    nn.Module.train(net, False)
    net.save(out_path)

    final_blunder = evaluate_blunder_npz(net, blunder_val_npz, temperature=temperature, device=device)
    final_normal = evaluate_blunder_npz(net, normal_val_npz, temperature=temperature, device=device)
    p1_test = load_p1_arrays(p1_dir, "test")
    base_test_h = evaluate_value_health(ref_net, p1_test["x"], p1_test["y"], p1_test["v"], device=device)
    final_test_h = evaluate_value_health(net, p1_test["x"], p1_test["y"], p1_test["v"], device=device)

    result = {
        "base_model": base_model,
        "out_path": out_path,
        "selected_epoch": best_ep,
        "blunder_val_before": base_blunder_m,
        "blunder_val_after": final_blunder,
        "normal_val_before": base_normal_m,
        "normal_val_after": final_normal,
        "p1_test_before": {
            "balanced_acc": round(float(base_test_h["balanced_acc"]), 4),
            "mae": round(float(base_test_h["mae"]), 4),
            "auc": round(float(base_test_h["auc"]), 4),
            "collapse": bool(base_test_h["collapse_warning"]),
        },
        "p1_test_after": {
            "balanced_acc": round(float(final_test_h["balanced_acc"]), 4),
            "mae": round(float(final_test_h["mae"]), 4),
            "auc": round(float(final_test_h["auc"]), 4),
            "collapse": bool(final_test_h["collapse_warning"]),
        },
        "history": history,
    }
    with open("reports/v3_2_blunder_finetune_eval.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result

