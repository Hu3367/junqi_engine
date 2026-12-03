"""对称公共信息随机博弈蒙特卡洛树搜索（Stochastic MCTS: PUCT + Gumbel Sequential Halving）。

架构说明（对齐 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 2026-11-22 正本清源修订）：
1. 军棋翻棋中未翻暗子不可移动、不可被攻击且对双方对称未知，公共状态即完备马尔可夫状态；
2. 全树（根节点与叶节点）统一采用纯公共状态（world=None）送入双头网络，消除采样世界 OOD 失真；
3. 走子动作（move）确定性转移至下一决策节点；翻棋动作（flip）通过显式机会节点（outcomes 字典）
   按公开剩余池 `state.remaining_types()` 精确概率抽样 `(color, rank)`，并路由至各自独立的
   公开后继决策节点，彻底根除跨翻牌结果混用同一子节点的策略混淆（Strategy Fusion）；
4. 支持 Gumbel Stochastic MCTS（`use_gumbel=True`）：
   - 根节点采用 Gumbel Top-k + Sequential Halving（顺序折半）高效聚焦有限模拟预算（32~96 sims）；
   - 翻棋机会节点采用基于 `state.remaining_types()` 的最小散度分层配额抽样与精确暗池后验期望聚合，
     根除低模拟预算下摸出司令/炸弹的抽样运气噪声；
   - 以补全 Q 值（Completed Q-values）生成无噪单调改进策略目标 `pi_improved = softmax(logits + sigma(Q_hat))`。
"""
from __future__ import annotations

import inspect
import math
import random
import struct
import threading
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .analysis import is_dead_draw
from .config import EvalWeights
from .core_bridge import HAS_CPP_CORE, make_cpp_qsearch, probe_endgame_tb_state
from .encoder import action_to_index
from .net import JunqiNet
from .rules import Rank
from .state import WIN_SCORE, Action, GameState, Piece, position_key


_PUB_COLOR_BITS = {"r": 0, "orange": 0, "b": 1, "purple": 1}
_PUB_BLOB_HEADER = struct.Struct("<8hi")
_TAC_TLS = threading.local()
_FLIP_IMPORTANCE = {
    Rank.ZHA: 6,
    Rank.SI: 5,
    Rank.JUN: 4,
    Rank.SHI: 3,
    Rank.QI: 3,
    Rank.GONG: 2,
    Rank.LV: 2,
    Rank.TUAN: 2,
    Rank.YING: 2,
    Rank.LIAN: 1,
    Rank.PAI: 1,
    Rank.LEI: 1,
}


def _probe_exact_public_endgame_value(
    state: GameState,
    acts_curr: Sequence[Action],
    *,
    root_turn: Optional[int] = None,
    eff_contempt: float = 0.0,
) -> Tuple[Optional[float], Optional[Action], bool]:
    """纯公共态精确终局与强制杀棋捷径探测（100% 零暗子泄漏、零启发式估值扰动）：
    返回值 `(exact_v, best_act, immediate_flag)`：
    1. 存在一步合法吃敌军旗 (`target.rank == Rank.QI`) -> 直接返回 `(+0.995, flag_act, True)`；
    2. `remaining_hidden_count() == 0` 纯明盘面：
       - 若命中结构性死和 `is_dead_draw(state)` -> 返回带视角感知 Contempt 的精确和棋值；
       - 若在盘总子数 `<= 13`（含双旗与地雷，覆盖全部 1v1 / 2v1 / 3v2 桥接）且命中 C++ `EndgameTB`，
         返回带精确步距斜率 `±(0.995 - min(0.280, 0.018 * dtm))` 的必胜/必败值，杜绝树内杀棋绕圈；
    3. 存在合法吃子交锋时，通过纯公共态 `_encode_public_state_blob` 调用 3-ply `QSearch`：
       仅在触发 `|qs_ev| >= 5000.0`（100% 规则级拔旗/全灭/兑子入 `EndgameTB` 必胜必败，绝不触碰子力分启发）时，
       返回精确胜负值与致胜吃子着法，彻底消除纯树搜索在 2~3 层战术弃子破阵与吃子入表上的叶盲区。
    """
    board = state.board
    capture_acts: List[Tuple[int, Action]] = []
    for a in acts_curr:
        if a.kind == "move":
            tgt = board.get(a.to)
            if tgt is not None:
                if tgt.revealed and tgt.rank == Rank.QI:
                    return 0.995, a, True
                capture_acts.append((int(tgt.rank), a))

    if state.remaining_hidden_count() == 0:
        dead_draw, _ = is_dead_draw(state)
        if dead_draw:
            if eff_contempt != 0.0 and root_turn is not None:
                return (-eff_contempt if state.turn == root_turn else eff_contempt), None, False
            return 0.0, None, False
        if HAS_CPP_CORE and len(board) <= 13:
            tb_sc = probe_endgame_tb_state(state)
            if tb_sc is not None:
                dtm_est = max(0.0, float(WIN_SCORE - state.ply) - abs(float(tb_sc)))
                mag = 0.995 - min(0.280, 0.018 * dtm_est)
                return (mag if tb_sc > 0.0 else -mag), None, False

    if capture_acts and HAS_CPP_CORE:
        qs = _get_tls_tactical_qsearch()
        if qs is not None:
            qs_ev = float(qs.qsearch_blob(_encode_public_state_blob(state), -1e9, 1e9, 3))
            if qs_ev <= -5000.0:
                dtm_est = max(0.0, float(WIN_SCORE - state.ply) - abs(qs_ev))
                mag = 0.994 - min(0.270, 0.018 * dtm_est)
                return -mag, None, False
            if qs_ev >= 5000.0:
                dtm_est = max(0.0, float(WIN_SCORE - state.ply) - abs(qs_ev))
                mag = 0.994 - min(0.270, 0.018 * dtm_est)
                capture_acts.sort(key=lambda item: item[0], reverse=True)
                win_act: Optional[Action] = None
                for _, cand_a in capture_acts[:4]:
                    nxt = state.apply(cand_a)
                    if nxt.is_terminal():
                        cand_ev = 9900.0 if nxt.winner == state.turn else -9900.0
                    else:
                        cand_ev = -float(qs.qsearch_blob(_encode_public_state_blob(nxt), -1e9, 1e9, 2))
                    if cand_ev >= 5000.0:
                        win_act = cand_a
                        break
                return mag, win_act, False

    return None, None, False


def _encode_public_state_blob(state: GameState) -> bytes:
    """纯公共态紧凑序列化（严守 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 信息边界）：
    对任意未翻暗格（`not pc.revealed`）仅写入固定占位码 `1`（不读取真实 `pc.rank` 与 `pc.color`），
    从信息论源头确保 C++ `qsearch_blob` 零暗子身份泄漏。
    """
    dead = state.dead
    nd = len(dead)
    buf = bytearray(60 + nd + 20)
    for pos, pc in state.board.items():
        idx = pos[0] * 5 + pos[1]
        if pc.revealed:
            buf[idx] = int(pc.rank) | (_PUB_COLOR_BITS.get(pc.color, 0) << 5) | 0x40
        else:
            buf[idx] = 1  # 未翻暗子统一编码为未知占位符（revealed=0）
    k = 60
    for pc in dead:
        buf[k] = int(pc.rank) | (_PUB_COLOR_BITS.get(pc.color, 0) << 5)
        k += 1

    cfg = state.cfg
    flags = 0
    if cfg.flag_needs_mines_cleared:
        flags |= 1
    if cfg.flag_needs_all_flipped:
        flags |= 2
    if cfg.flag_gong_only:
        flags |= 4
    if cfg.allow_suicide_attack:
        flags |= 8
    if cfg.hq_locks_pieces:
        flags |= 16
    if cfg.engineer_rail_turns:
        flags |= 32
    if cfg.engineer_can_fly_over_pieces:
        flags |= 64
    if state.first_flip_done:
        flags |= 128

    s0 = _PUB_COLOR_BITS.get(state.seat_color.get(0), -1) if state.seat_color.get(0) is not None else -1
    s1 = _PUB_COLOR_BITS.get(state.seat_color.get(1), -1) if state.seat_color.get(1) is not None else -1
    _PUB_BLOB_HEADER.pack_into(
        buf,
        k,
        state.turn,
        state.ply,
        state.quiet,
        s0,
        s1,
        flags,
        int(cfg.no_capture_draw_plies),
        -2 if state.winner is None else int(state.winner),
        int(cfg.max_plies),
    )
    return bytes(buf)


def _get_tls_tactical_qsearch():
    qs = getattr(_TAC_TLS, "qs", None)
    if qs is None and HAS_CPP_CORE:
        qs = make_cpp_qsearch(EvalWeights(), 4)
        _TAC_TLS.qs = qs
    return qs


def _boost_tactical_prior(
    pol_leaf: Dict[Action, float],
    acts_curr: Sequence[Action],
    best_act: Action,
    boost_mass: float,
) -> Dict[Action, float]:
    """将叶节点策略先验向经纯公共 QSearch 验证的反击吃子动作温和倾斜，
    防止后续模拟访问因先验分散而漏掉必得吃子、冲淡第 1 次叶校准惩罚。
    """
    out: Dict[Action, float] = {}
    s = 0.0
    for a in acts_curr:
        p = max(float(pol_leaf.get(a, 1e-4)), 1e-6)
        out[a] = p
        s += p
    inv_s = 1.0 / (s if s > 0.0 else 1.0)
    keep = 1.0 - boost_mass
    for a in acts_curr:
        out[a] = keep * (out[a] * inv_s) + (boost_mass if a == best_act else 0.0)
    return out


def _calibrate_tactical_leaf(
    state: GameState,
    acts_curr: Sequence[Action],
    pol_leaf: Dict[Action, float],
    raw_v: float,
) -> Tuple[Dict[Action, float], float]:
    """纯公共态 MCTS 叶节点浅层战术价值与反击先验联合校准（仅在 `tactical_leaf_qsearch=True` 自博弈启用）：
    1. 一步合法夺旗（`target.rank == Rank.QI`）：价值校准至 `0.99`，夺旗动作先验注入 `0.90`；
    2. 无吃子静叶（且非纯明 1v1/2v1 残局库局面）：零开销原样返回 `(pol_leaf, raw_v)`；
    3. 存在吃子交锋时，通过纯公共态 `_encode_public_state_blob` 调用 C++ 3-ply `QSearch`：
       仅当吃子反吃结算后确有未被静态估值吸收的净战术收益（`qs_ev - st_ev >= 16.0`）时，
       向战术结算后胜率平滑拉升，并定位真实净赚吃子着法注入先验下界，确保多访问树一致反驳送子昏招
       （真弃子诱杀因反吃后 `tac_gain <= 0` 绝不误罚）。
    """
    board = state.board
    capture_acts: List[Tuple[int, Action]] = []
    for a in acts_curr:
        if a.kind == "move":
            tgt = board.get(a.to)
            if tgt is not None:
                if tgt.rank == Rank.QI:
                    return _boost_tactical_prior(pol_leaf, acts_curr, a, 0.90), max(float(raw_v), 0.99)
                capture_acts.append((int(tgt.rank), a))

    if not capture_acts:
        if HAS_CPP_CORE and state.remaining_hidden_count() == 0 and len(board) <= 13:
            tb_sc = probe_endgame_tb_state(state)
            if tb_sc is not None:
                dtm_est = max(0.0, float(WIN_SCORE - state.ply) - abs(float(tb_sc)))
                mag = 0.995 - min(0.280, 0.018 * dtm_est)
                return pol_leaf, (mag if tb_sc > 0.0 else -mag)
        return pol_leaf, float(raw_v)

    qs = _get_tls_tactical_qsearch()
    if qs is None:
        return pol_leaf, float(raw_v)

    pub_blob = _encode_public_state_blob(state)
    st_ev = float(qs.qsearch_blob(pub_blob, -1e9, 1e9, 0))
    qs_ev = float(qs.qsearch_blob(pub_blob, -1e9, 1e9, 3))

    if qs_ev <= -5000.0:
        return pol_leaf, min(float(raw_v), -0.98)

    tac_gain = qs_ev - st_ev
    if qs_ev < 5000.0 and tac_gain < 16.0:
        return pol_leaf, float(raw_v)

    # 定位真正兑现净战术收益的反击吃子着法（按被吃子军衔降序最多核验前 4 个吃子）
    capture_acts.sort(key=lambda item: item[0], reverse=True)
    best_cap: Optional[Action] = None
    best_cap_ev = -1e9
    for _, cand_a in capture_acts[:4]:
        nxt = state.apply(cand_a)
        if nxt.is_terminal():
            cand_ev = 9900.0 if nxt.winner == state.turn else (0.0 if nxt.winner == -1 else -9900.0)
        else:
            cand_ev = -float(qs.qsearch_blob(_encode_public_state_blob(nxt), -1e9, 1e9, 2))
        if cand_ev > best_cap_ev:
            best_cap_ev = cand_ev
            best_cap = cand_a

    new_pol = pol_leaf
    if best_cap is not None and (best_cap_ev >= 5000.0 or best_cap_ev - st_ev >= 14.0):
        boost_p = 0.70 if best_cap_ev >= 5000.0 else min(0.60, 0.35 + max(0.0, best_cap_ev - st_ev - 14.0) / 120.0)
        new_pol = _boost_tactical_prior(pol_leaf, acts_curr, best_cap, boost_p)

    if qs_ev >= 5000.0:
        return new_pol, max(float(raw_v), 0.98)

    v_st = math.tanh(st_ev / 115.0)
    v_qs = math.tanh(qs_ev / 115.0)
    pos_offset = min(0.0, float(raw_v) - v_st)
    v_target = min(0.96, v_qs + 0.50 * pos_offset)
    if v_target <= float(raw_v):
        return new_pol, float(raw_v)

    w_cal = min(0.60, 0.25 + (tac_gain - 16.0) / 110.0)
    return new_pol, float(raw_v) + w_cal * (v_target - float(raw_v))


def _calibrate_tactical_leaf_value(
    state: GameState,
    acts_curr: Sequence[Action],
    raw_v: float,
) -> float:
    """兼容单测辅助入口：仅返回校准后标量叶价值。"""
    _, vf = _calibrate_tactical_leaf(state, acts_curr, {}, raw_v)
    return vf


class MCTSNode:
    """随机博弈树节点：既承载父决策点上的动作边统计 (Q, N, P)，
    对 move 直接充当后继决策节点，对 flip 通过 outcomes 路由至具体翻牌结果对应的后继决策节点。
    """
    __slots__ = (
        "prior",
        "visit_count",
        "value_sum",
        "children",
        "outcomes",
        "is_expanded",
        "outcome_visits",
        "outcome_value_sum",
    )

    def __init__(self, prior: float = 0.0):
        self.prior: float = prior
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.children: Dict[Action, MCTSNode] = {}
        self.outcomes: Dict[Tuple[str, Rank], MCTSNode] = {}
        self.is_expanded: bool = False
        self.outcome_visits: int = 0
        self.outcome_value_sum: float = 0.0

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def exact_flip_q(
        self,
        rem_pool: Dict[Tuple[str, Rank], int],
        fallback_q: Optional[float] = None,
    ) -> float:
        """基于公开暗池 `remaining_types()` 精确计数的后验加权期望值（消除抽牌频率涨落噪声，
        并在仅部分结果被访问时将未覆盖概率质量平滑收缩至 `fallback_q`，根除 N=1 单次好签外推乐观偏置）。
        """
        if not self.outcomes or not rem_pool:
            return self.q_value
        total_pool = float(sum(cnt for cnt in rem_pool.values() if cnt > 0))
        if total_pool <= 0.0:
            return self.q_value
        w_sum = 0.0
        wq_sum = 0.0
        for key, out_n in self.outcomes.items():
            if out_n.outcome_visits <= 0:
                continue
            cnt = rem_pool.get(key, 0)
            if cnt <= 0:
                continue
            q_o = out_n.outcome_value_sum / float(out_n.outcome_visits)
            w_f = float(cnt)
            w_sum += w_f
            wq_sum += w_f * q_o
        if w_sum <= 0.0:
            return self.q_value
        vis_ev = wq_sum / w_sum
        if fallback_q is not None and w_sum < total_pool:
            p_cov = min(1.0, w_sum / total_pool)
            return p_cov * vis_ev + (1.0 - p_cov) * float(fallback_q)
        return vis_ev

    def ucb_score(self, parent_visits: int, c_puct: float = 0.6) -> float:
        u = c_puct * self.prior * math.sqrt(max(1, parent_visits)) / (1 + self.visit_count)
        return self.q_value + u

    def clone_subtree(self, max_depth: int = 4, decay: float = 0.85) -> "MCTSNode":
        """深拷贝前 max_depth 层搜索统计以安全跨步复用（线程隔离 + 温和衰减防陈旧锁定）。"""
        out = MCTSNode(prior=self.prior)
        if self.visit_count > 0:
            if decay < 0.999:
                nv = max(1, int(round(self.visit_count * decay)))
                out.visit_count = nv
                out.value_sum = self.value_sum * (nv / float(self.visit_count))
            else:
                out.visit_count = self.visit_count
                out.value_sum = self.value_sum
        if self.outcome_visits > 0:
            if decay < 0.999:
                nov = max(1, int(round(self.outcome_visits * decay)))
                out.outcome_visits = nov
                out.outcome_value_sum = self.outcome_value_sum * (nov / float(self.outcome_visits))
            else:
                out.outcome_visits = self.outcome_visits
                out.outcome_value_sum = self.outcome_value_sum
        if max_depth <= 0:
            out.is_expanded = False
            return out
        out.is_expanded = self.is_expanded
        for act, ch in self.children.items():
            out.children[act] = ch.clone_subtree(max_depth=max_depth - 1, decay=decay)
        for key, oc in self.outcomes.items():
            out.outcomes[key] = oc.clone_subtree(max_depth=max_depth - 1, decay=decay)
        return out


def tree_repetition_limit(state: GameState, default: int = 3) -> int:
    """树内重复判和阈值：跟随对局规则 `cfg.repetition_draw_count`（下限夹到 2）。"""
    cfg = getattr(state, "cfg", None)
    n = getattr(cfg, "repetition_draw_count", None) if cfg is not None else None
    try:
        n = int(n) if n else int(default)
    except (TypeError, ValueError):
        n = int(default)
    return max(2, n)


def compute_effective_contempt(base_contempt: float, root_raw_value: float = 0.0) -> float:
    """KataGo 风格动态战斗欲（Dynamic Contempt）：
    - 优势、均势与中度逆风（root_raw_value >= -0.55）保持满额和棋蔑视，拒绝原地踱步混 70 步和棋；
    - 极端绝境（root_raw_value < -0.55）平滑线性退火至 -0.85 处归零，保留大劣残局正当筑垒守和能力。
    """
    c = float(base_contempt)
    if c == 0.0:
        return 0.0
    rv = float(root_raw_value)
    if rv >= -0.55:
        return c
    if rv <= -0.85:
        return 0.0
    return c * (rv + 0.85) / 0.30


def compute_wdl_dynamic_contempt(
    base_contempt: float,
    root_wdl: Tuple[float, float, float],
) -> float:
    """V7 双向胜和相变动态效用系数（Bidirectional WDL Dynamic Contempt）：
    约定返回 `eff_contempt`：我方叶效用 `U_me = (P_win - P_loss) - eff_contempt * P_draw`。
    1. 优势攻坚期 (`P_win - P_loss >= 0.14`)：正向增压 (`+c ~ +0.42`)，严厉惩罚把胜势兑成铁桶死和（如兑光唯一工兵）；
    2. 均势/轻度逆风 (`-0.18 <= P_win - P_loss < 0.14`)：维持正向战斗欲 `+c`，拒绝开中局消极踱步和棋；
    3. 战略相变过渡带 (`-0.34 < P_win - P_loss < -0.18`)：从 `+c` 平滑退火至 `0.0`；
    4. 明确劣势求生期 (`P_win - P_loss <= -0.34` 或 `P_loss >= 0.48 且 P_win <= 0.14`)：
       反转为**负向求Contempt (`-0.12 ~ -0.32`)**，即赋予 `P_draw` 正向奖励 (`+|eff_contempt| * P_draw`)，
       驱动树搜索主动走出『炸弹双捉/换军师保双营拖够 70 步和棋』的高阶求生解！
    """
    c = abs(float(base_contempt))
    if c <= 1e-6:
        return 0.0
    pw, pd, pl = float(root_wdl[0]), float(root_wdl[1]), float(root_wdl[2])
    net_adv = pw - pl
    if net_adv >= 0.14:
        boost = 1.0 + 0.35 * min(1.0, (net_adv - 0.14) / 0.45)
        return min(0.42, c * boost)
    if pl >= 0.48 and pw <= 0.14:
        deficit = max(pl - 0.46, -net_adv - 0.30, 0.0)
        seek = max(0.10, c * 1.05) * min(1.0, 0.32 + deficit / 0.26)
        return -min(0.32, seek)
    if net_adv >= -0.18:
        return c
    if net_adv > -0.34:
        return c * (net_adv + 0.34) / 0.16
    deficit = max(-net_adv - 0.34, 0.0)
    seek = max(0.10, c * 1.05) * min(1.0, 0.30 + deficit / 0.28)
    return -min(0.32, seek)


def _terminal_value(state: GameState, root_turn: Optional[int] = None,
                    eff_contempt: float = 0.0) -> float:
    """终局价值：走子者（叶子轮次方）视角，+1 胜 / -1 负 / 和棋带视角感知 Contempt。"""
    mover = 1 - state.turn
    if state.winner is None or state.winner == -1:
        if eff_contempt != 0.0 and root_turn is not None:
            return -eff_contempt if mover == root_turn else eff_contempt
        return 0.0
    return 1.0 if state.winner == mover else -1.0


VIRTUAL_VALUE = 1.0


def apply_speed_tiebreak(value: float, tree_depth: int, speed_tiebreak: float) -> float:
    """KataGo 风格极小零和步距打破平局微调（仅用于搜索树反向传播，绝不修改客观终局训练标签）。

    采用严格零和乘性微折扣：v_adj = v * (1 - eps) ** min(tree_depth, 12)，
    其中 eps = clip(speed_tiebreak, 0.0, 0.015)：
    - 胜势 (v > 0)：快胜严格高于慢胜，且最慢胜仍远高于和棋 0.0；
    - 劣势 (v < 0)：顽强延缓严格高于速死，且和棋 0.0 仍远高于慢负；
    - 零和对称：(-v) * scale == -(v * scale)，和棋 0.0 不变。
    """
    eps = min(0.015, max(0.0, float(speed_tiebreak)))
    if eps <= 0.0 or tree_depth <= 0 or value == 0.0:
        return float(value)
    d = min(12, int(tree_depth))
    return float(value) * ((1.0 - eps) ** d)


def select_branching_exploration_action(
    chosen_act: Action,
    pi_dict: Dict[Action, float],
    rng: random.Random,
    *,
    min_rel_prob: float = 0.08,
    max_rank: int = 4,
) -> Tuple[Action, bool]:
    """受控非恶手次优分叉探索（仅用于自博弈行棋探索，绝不污染存入 Policy 池的高模 `pi_vec`）。

    从 `pi_dict` 排名前 `max_rank` 且相对概率不低于 `min_rel_prob * p_max` 的合理次优候选中
    按概率权重抽取一个异于 `chosen_act` 的替代着法，打开新棋路接受高模搜索与真实终局检验；
    若无安全次优候选（如唯一救子/必杀），原样返回 `(chosen_act, False)` 绝不强行送子。
    """
    if not pi_dict or len(pi_dict) <= 1:
        return chosen_act, False
    ranked = sorted(pi_dict.items(), key=lambda kv: kv[1], reverse=True)
    p_max = float(ranked[0][1])
    if p_max <= 1e-12:
        return chosen_act, False
    threshold = max(1e-9, float(min_rel_prob) * p_max)
    alts: List[Tuple[Action, float]] = []
    for act, prob in ranked[: max(2, int(max_rank))]:
        if act != chosen_act and float(prob) >= threshold:
            alts.append((act, float(prob)))
    if not alts:
        return chosen_act, False
    acts_alt = [a for a, _ in alts]
    weights_alt = [p for _, p in alts]
    picked = rng.choices(acts_alt, weights=weights_alt, k=1)[0]
    return picked, True


def _backpropagate(
    search_path,
    value: float,
    leaf_state: GameState,
    speed_tiebreak: float = 0.0,
) -> None:
    """反向传播（串行、波式与 Gumbel Sequential Halving 共用同一套算术）。"""
    leaf_turn = leaf_state.turn if not leaf_state.is_terminal() else (1 - leaf_state.turn)
    for rev_idx, item in enumerate(reversed(search_path)):
        p_node, act, turn = item[0], item[1], item[2]
        out_node: Optional[MCTSNode] = item[3] if len(item) > 3 else None
        raw_step_val = value if turn == leaf_turn else -value
        step_val = (
            apply_speed_tiebreak(raw_step_val, rev_idx + 1, speed_tiebreak)
            if speed_tiebreak > 0.0
            else raw_step_val
        )
        p_node.visit_count += 1
        child_node = p_node.children[act]
        child_node.visit_count += 1
        child_node.value_sum += step_val
        if out_node is not None:
            out_node.outcome_visits += 1
            out_node.outcome_value_sum += step_val


def _expand_node(node: MCTSNode, acts_curr, policy_map) -> None:
    """展开决策节点（幂等：已存在动作保留既有统计）。"""
    for a in acts_curr:
        if a not in node.children:
            node.children[a] = MCTSNode(prior=policy_map.get(a, 1e-4))
    node.is_expanded = True


def _step_stochastic(
    state: GameState,
    edge_node: MCTSNode,
    act: Action,
    rng: random.Random,
    *,
    stratified: bool = False,
    virtual_outcomes: Optional[Dict[Tuple[int, Tuple[str, Rank]], int]] = None,
) -> Tuple[GameState, MCTSNode, Optional[MCTSNode]]:
    """执行一步随机博弈转移：
    - move：确定性调用 `state.apply(act)`，返回 `(nxt, edge_node, None)`；
    - flip：严守公共信息边界，绝不窥探 `state.board[act.frm]` 的隐藏底牌，
            按 `state.remaining_types()` 精确分布（可选分层低方差配额抽样）抽取 `(clr, rk)`，
            构造公开后继态并路由至 `edge_node.outcomes[(clr, rk)]` 专属决策节点。
    """
    if act.kind != "flip":
        return state.apply(act), edge_node, None

    rem = state.remaining_types()
    if rem:
        # 按规范序固定顺序以确保相同随机种子完全确定性可复现
        items = sorted(rem.items(), key=lambda kv: (kv[0][0], int(kv[0][1])))
        keys = [k for k, _ in items]
        counts = [cnt for _, cnt in items]
        total_rem = float(sum(counts))

        if stratified and total_rem > 0.0:
            # 最小散度分层配额抽样：优先补齐欠采样兵种，同时对波式并发虚拟访问去重
            edge_id = id(edge_node)
            n_cur_list = []
            tot_vis = 0
            for k in keys:
                oc = edge_node.outcomes.get(k)
                nv = oc.outcome_visits if oc is not None else 0
                if virtual_outcomes is not None:
                    nv += virtual_outcomes.get((edge_id, k), 0)
                n_cur_list.append(nv)
                tot_vis += nv
            target_next = float(tot_vis + 1)
            deficits = [
                max(0.0, target_next * (float(c) / total_rem) - float(nv))
                for c, nv in zip(counts, n_cur_list)
            ]
            d_sum = sum(deficits)
            if total_rem <= 8.0 and d_sum > 1e-9:
                # 少暗子残池（<=8 暗子）：按最大欠采样配额 + 战术关键度 (ZHA/SI/JUN 优先) 确定性轮询，
                # 确保第 1~2 次访问必先验明核弹/主帅风险并在 K 次访问内达成 0 方差精确全覆盖
                best_k_idx = max(
                    range(len(keys)),
                    key=lambda idx: (
                        round(deficits[idx], 6),
                        _FLIP_IMPORTANCE.get(keys[idx][1], 1),
                        counts[idx],
                    ),
                )
                chosen_key = keys[best_k_idx]
            else:
                weights = deficits if d_sum > 1e-9 else [float(c) for c in counts]
                chosen_key = rng.choices(keys, weights=weights, k=1)[0]
        else:
            weights = [float(c) for c in counts]
            chosen_key = rng.choices(keys, weights=weights, k=1)[0]
        if virtual_outcomes is not None:
            ek = (id(edge_node), chosen_key)
            virtual_outcomes[ek] = virtual_outcomes.get(ek, 0) + 1

        tmp = state.copy()
        tmp.board[act.frm] = Piece(chosen_key[0], chosen_key[1], revealed=False)
        nxt = tmp.apply(act)
    else:
        # 极端手工构造残缺盘面（剩余池已空但棋盘仍有暗格）的安全回退
        nxt = state.apply(act)
        flipped = nxt.board[act.frm]
        chosen_key = (flipped.color, flipped.rank)

    out_node = edge_node.outcomes.get(chosen_key)
    if out_node is None:
        out_node = MCTSNode(prior=1.0)
        edge_node.outcomes[chosen_key] = out_node
    return nxt, out_node, out_node


class MCTS:
    """随机博弈树搜索控制器（支持标准 PUCT 与 Gumbel Sequential Halving 双模式）。"""

    def __init__(self, net: JunqiNet, simulations: int = 100,
                 c_puct: float = 0.6, dirichlet_eps: float = 0.20,
                 device: torch.device | str = "cpu",
                 batch_size: int = 1,
                 contempt: float = 0.0,
                 root_policy_temp: float = 1.0,
                 balance_move_flip_priors: bool = False,
                 use_gumbel: bool = False,
                 gumbel_max_considered: int = 10,
                 gumbel_c_visit: float = 50.0,
                 gumbel_c_scale: float = 0.10,
                 stratified_flip: Optional[bool] = None,
                 tactical_leaf_qsearch: bool = False,
                 use_wdl_contempt: Optional[bool] = None,
                 speed_tiebreak: float = 0.0):
        self.net = net
        self.simulations = simulations
        self.c_puct = c_puct
        self.dirichlet_eps = dirichlet_eps
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.contempt = float(contempt)
        self.root_policy_temp = max(0.2, float(root_policy_temp))
        self.balance_move_flip_priors = bool(balance_move_flip_priors)
        self.use_gumbel = bool(use_gumbel)
        self.gumbel_max_considered = max(2, int(gumbel_max_considered))
        self.gumbel_c_visit = float(gumbel_c_visit)
        self.gumbel_c_scale = float(gumbel_c_scale)
        self.stratified_flip = bool(use_gumbel) if stratified_flip is None else bool(stratified_flip)
        self.tactical_leaf_qsearch = bool(tactical_leaf_qsearch)
        self.speed_tiebreak = min(0.015, max(0.0, float(speed_tiebreak)))
        self.use_wdl_contempt = (
            bool(getattr(net, "use_macro_wdl", False))
            if use_wdl_contempt is None
            else bool(use_wdl_contempt)
        )
        self.last_root_wdl: Tuple[float, float, float] = (0.33, 0.34, 0.33)
        try:
            params = inspect.signature(net.predict_state).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            self._predict_accepts_acts = ("acts" in params or has_var_kw)
            self._predict_accepts_draw_off = ("draw_offset" in params or has_var_kw)
        except (TypeError, ValueError):
            self._predict_accepts_acts = False
            self._predict_accepts_draw_off = False
        self._can_batch = hasattr(net, "predict_batch")
        if self.batch_size > 1 and not self._can_batch:
            self.batch_size = 1

    def search(self, root_state: GameState, temperature: float = 1.0,
               add_noise: bool = False, rng: Optional[random.Random] = None,
               history_counts: Optional[dict] = None,
               avoid: Optional[Set] = None,
               allowed_actions: Optional[Set[Action]] = None,
               deadline: Optional[float] = None,
               reuse_root: Optional[MCTSNode] = None,
               _debug_out_root: Optional[list] = None
               ) -> Tuple[Action, np.ndarray, Dict[Action, float], List[Tuple[np.ndarray, int]], Optional[float]]:
        """执行 Stochastic MCTS 搜索（PUCT 或 Gumbel Sequential Halving）。
        返回: (选定动作, 策略目标分布 pi_vec [3650], 动作选择概率分布 dict,
               空列表 [], 根走子方视角期望值 root_value)
        """
        rng = rng or random.Random()
        root = MCTSNode(prior=1.0)
        if _debug_out_root is not None:
            _debug_out_root.append(root)

        all_acts = root_state.legal_actions()
        if not all_acts or root_state.is_terminal():
            raise ValueError("无合法走法或已终局")
        acts = [a for a in all_acts if a in allowed_actions] if allowed_actions else all_acts
        if not acts:
            acts = all_acts
        if len(acts) == 1:
            pi_dict = {acts[0]: 1.0}
            pi_vec = np.zeros(3650, dtype=np.float32)
            pi_vec[action_to_index(acts[0])] = 1.0
            return acts[0], pi_vec, pi_dict, [], None

        # P0 规则级一步夺旗捷径（纯公共信息：仅检查合法走法落点是否为已翻开敌军旗，
        # 既保证低模拟 PCR 快步永不漏杀，也直接对齐基线 §5 P0 必杀要求）
        for a in acts:
            if a.kind == "move" and a.to is not None:
                tgt = root_state.board.get(a.to)
                if tgt is not None and tgt.revealed and tgt.rank == Rank.QI:
                    pi_dict = {a: 1.0}
                    pi_vec = np.zeros(3650, dtype=np.float32)
                    pi_vec[action_to_index(a)] = 1.0
                    ch_win = MCTSNode(prior=1.0)
                    ch_win.visit_count = max(1, int(self.simulations))
                    ch_win.value_sum = float(ch_win.visit_count)
                    root.children[a] = ch_win
                    root.visit_count = ch_win.visit_count
                    root.is_expanded = True
                    self.last_root_wdl = (1.0, 0.0, 0.0)
                    return a, pi_vec, pi_dict, [], 1.0

        rep_limit = tree_repetition_limit(root_state)
        root_turn = root_state.turn

        # 1. 根节点展开：纯公共状态（world=None）单次先验评估
        root_wdl: Optional[Tuple[float, float, float]] = None
        if self.use_wdl_contempt and hasattr(self.net, "predict_root_wdl"):
            policy_map, root_wdl = self.net.predict_root_wdl(
                root_state, seat=root_state.turn, history_counts=history_counts,
                device=self.device, acts=all_acts,
            )
            self.last_root_wdl = root_wdl
            eff_contempt = compute_wdl_dynamic_contempt(self.contempt, root_wdl)
            root_raw_v = float((root_wdl[0] - root_wdl[2]) - eff_contempt * root_wdl[1])
        else:
            batch_items = [(root_state, root_state.turn, None, history_counts)]
            if self._can_batch:
                policy_map, root_raw_v = self.net.predict_batch(batch_items, device=self.device)[0]
            elif self._predict_accepts_acts:
                policy_map, root_raw_v = self.net.predict_state(
                    root_state, seat=root_state.turn, world=None,
                    history_counts=history_counts, device=self.device, acts=all_acts
                )
            else:
                policy_map, root_raw_v = self.net.predict_state(
                    root_state, seat=root_state.turn, world=None,
                    history_counts=history_counts, device=self.device
                )
            rv_f = float(root_raw_v)
            pw_e, pl_e = max(0.0, rv_f), max(0.0, -rv_f)
            self.last_root_wdl = (pw_e, max(0.0, 1.0 - pw_e - pl_e), pl_e)
            eff_contempt = compute_effective_contempt(self.contempt, rv_f)

        avoid_hit: Set[Action] = set()
        if avoid:
            from .state import classify_root_repetition_move
            for a in acts:
                if a.kind == "move":
                    nxt_a = root_state.apply(a)
                    if position_key(nxt_a) in avoid:
                        if classify_root_repetition_move(root_state, a, nxt_a) in ("loss_by_my_chase", "draw"):
                            avoid_hit.add(a)

        orig_priors = [max(float(policy_map.get(a, 1e-4)), 1e-6) for a in acts]
        orig_sum = sum(orig_priors) or 1.0
        orig_priors = [p / orig_sum for p in orig_priors]
        raw_priors = list(orig_priors)
        if abs(self.root_policy_temp - 1.0) > 1e-3:
            inv_t = 1.0 / self.root_policy_temp
            tempered = [p ** inv_t for p in raw_priors]
            s_t = sum(tempered) or 1.0
            raw_priors = [p / s_t for p in tempered]

        if self.balance_move_flip_priors:
            mv_idx = [i for i, a in enumerate(acts) if a.kind == "move" and a not in avoid_hit]
            fl_idx = [i for i, a in enumerate(acts) if a.kind == "flip"]
            if mv_idx and fl_idx:
                orig_mv_sum = sum(orig_priors[i] for i in mv_idx)
                mv_sum = sum(raw_priors[i] for i in mv_idx) or 1.0
                fl_sum = sum(raw_priors[i] for i in fl_idx) or 1.0
                max_by_count = min(0.50, 0.16 * len(mv_idx))
                max_by_conf = max(orig_mv_sum, min(0.50, orig_mv_sum * 2.5 + 0.03))
                target_mv = min(max_by_count, max_by_conf)
                if mv_sum < target_mv and (1.0 - target_mv) > 1e-6:
                    target_fl = 1.0 - target_mv
                    for i in mv_idx:
                        raw_priors[i] = target_mv * (raw_priors[i] / mv_sum)
                    for i in fl_idx:
                        raw_priors[i] = target_fl * (raw_priors[i] / fl_sum)

        for a, prior_val in zip(acts, raw_priors):
            if a in avoid_hit:
                prior_val = 1e-6
            if reuse_root is not None and a in reuse_root.children and a not in avoid_hit:
                reused_ch = reuse_root.children[a]
                reused_ch.prior = prior_val
                root.children[a] = reused_ch
            else:
                root.children[a] = MCTSNode(prior=prior_val)
        root.visit_count = sum(ch.visit_count for ch in root.children.values())
        root.is_expanded = True

        leaf_samples: List[Tuple[np.ndarray, int]] = []

        def _eval_and_expand_single(state: GameState, node: MCTSNode, sim_history: Counter) -> float:
            if state.is_terminal():
                return _terminal_value(state, root_turn=root_turn, eff_contempt=eff_contempt)
            acts_curr = state.legal_actions()
            if not acts_curr:
                return 0.0
            exact_v, exact_act, immediate_flag = _probe_exact_public_endgame_value(
                state, acts_curr, root_turn=root_turn, eff_contempt=eff_contempt
            )
            if exact_v is not None and immediate_flag and exact_act is not None:
                _expand_node(node, acts_curr, _boost_tactical_prior({}, acts_curr, exact_act, 0.92))
                return float(exact_v)
            d_off = (-eff_contempt if state.turn == root_turn else eff_contempt) if eff_contempt != 0.0 else 0.0
            kw_extra: dict = {}
            if self._predict_accepts_acts:
                kw_extra["acts"] = acts_curr
            if self._predict_accepts_draw_off and d_off != 0.0:
                kw_extra["draw_offset"] = d_off
            pol_leaf, v = self.net.predict_state(
                state, seat=state.turn, world=None,
                history_counts=sim_history, device=self.device,
                **kw_extra,
            )
            if exact_v is not None:
                vf = float(exact_v)
                if exact_act is not None:
                    pol_leaf = _boost_tactical_prior(pol_leaf, acts_curr, exact_act, 0.75)
            else:
                vf = float(v)
                if self.tactical_leaf_qsearch:
                    pol_leaf, vf = _calibrate_tactical_leaf(state, acts_curr, pol_leaf, vf)
            _expand_node(node, acts_curr, pol_leaf)
            return vf

        from .state import adjudicate_repetition

        def _sim_once(forced_root_act: Optional[Action] = None) -> None:
            node = root
            state = root_state
            sim_history = Counter(history_counts) if history_counts else Counter()
            sim_history[position_key(state)] += 1
            sim_quiet_steps: List[Tuple[GameState, Action, GameState]] = []
            search_path: List[Tuple[MCTSNode, Action, int, Optional[MCTSNode]]] = []
            depth_idx = 0

            while node.is_expanded and not state.is_terminal():
                if not node.children:
                    break
                if depth_idx == 0 and forced_root_act is not None:
                    best_act = forced_root_act
                    best_edge = node.children[best_act]
                else:
                    parent_visits = node.visit_count
                    best_act, best_edge = None, None
                    best_score = -float("inf")
                    for act, edge in node.children.items():
                        score = edge.ucb_score(parent_visits, self.c_puct)
                        if score > best_score:
                            best_score = score
                            best_act = act
                            best_edge = edge
                    if best_act is None or best_edge is None:
                        break

                is_q_mv = (best_act.kind == "move" and best_act.to is not None and best_act.to not in state.board)
                use_strat = self.stratified_flip and (depth_idx <= 1)
                nxt_state, nxt_node, out_node = _step_stochastic(
                    state, best_edge, best_act, rng, stratified=use_strat
                )
                if is_q_mv:
                    sim_quiet_steps.append((state, best_act, nxt_state))
                else:
                    sim_quiet_steps.clear()
                search_path.append((node, best_act, state.turn, out_node))
                state, node = nxt_state, nxt_node
                depth_idx += 1
                pk = position_key(state)
                sim_history[pk] += 1
                if sim_history[pk] >= rep_limit:
                    state.winner, state.win_reason = adjudicate_repetition(sim_quiet_steps, state)

            value = _eval_and_expand_single(state, node, sim_history)
            _backpropagate(search_path, value, state, speed_tiebreak=self.speed_tiebreak)

        def _select_leaf(
            virtual: Dict[Tuple[MCTSNode, Action], Tuple[int, float]],
            virtual_outcomes: Dict[Tuple[int, Tuple[str, Rank]], int],
            forced_root_act: Optional[Action] = None,
        ):
            node = root
            state = root_state
            sim_history = Counter(history_counts) if history_counts else Counter()
            sim_history[position_key(state)] += 1
            sim_quiet_steps: List[Tuple[GameState, Action, GameState]] = []
            path: List[Tuple[MCTSNode, Action, int, Optional[MCTSNode]]] = []
            depth_idx = 0

            while node.is_expanded and not state.is_terminal():
                if not node.children:
                    break
                if depth_idx == 0 and forced_root_act is not None:
                    best_act = forced_root_act
                    best_edge = node.children[best_act]
                else:
                    parent_visits = node.visit_count
                    best_act, best_edge = None, None
                    best_score = -float("inf")
                    for act, edge in node.children.items():
                        vk = virtual.get((node, act))
                        if vk is None:
                            score = edge.ucb_score(parent_visits, self.c_puct)
                        else:
                            v_n, v_val = vk
                            q = (edge.value_sum + v_val) / (edge.visit_count + v_n)
                            u = (self.c_puct * edge.prior
                                 * math.sqrt(max(1, parent_visits))
                                 / (1 + edge.visit_count + v_n))
                            score = q + u
                        if score > best_score:
                            best_score = score
                            best_act = act
                            best_edge = edge
                    if best_act is None or best_edge is None:
                        break

                is_q_mv = (best_act.kind == "move" and best_act.to is not None and best_act.to not in state.board)
                prev = virtual.get((node, best_act), (0, 0.0))
                virtual[(node, best_act)] = (prev[0] + 1, prev[1] - VIRTUAL_VALUE)
                use_strat = self.stratified_flip and (depth_idx <= 1)
                nxt_state, nxt_node, out_node = _step_stochastic(
                    state,
                    best_edge,
                    best_act,
                    rng,
                    stratified=use_strat,
                    virtual_outcomes=virtual_outcomes,
                )
                if is_q_mv:
                    sim_quiet_steps.append((state, best_act, nxt_state))
                else:
                    sim_quiet_steps.clear()
                path.append((node, best_act, state.turn, out_node))
                state, node = nxt_state, nxt_node
                depth_idx += 1
                pk = position_key(state)
                sim_history[pk] += 1
                if sim_history[pk] >= rep_limit:
                    state.winner, state.win_reason = adjudicate_repetition(sim_quiet_steps, state)
            return path, state, sim_history, node

        def _run_wave_batch(forced_acts: Sequence[Optional[Action]]) -> None:
            virtual: Dict[Tuple[MCTSNode, Action], Tuple[int, float]] = {}
            virtual_outcomes: Dict[Tuple[int, Tuple[str, Rank]], int] = {}
            picked = [_select_leaf(virtual, virtual_outcomes, fa) for fa in forced_acts]

            pending = []
            exact_overrides: Dict[int, Tuple[float, Optional[Action]]] = {}
            values = [0.0] * len(picked)
            for k, (_path, state, _hist, node_k) in enumerate(picked):
                if state.is_terminal():
                    values[k] = _terminal_value(state, root_turn=root_turn, eff_contempt=eff_contempt)
                    continue
                acts_curr = state.legal_actions()
                if not acts_curr:
                    continue
                exact_v, exact_act, immediate_flag = _probe_exact_public_endgame_value(
                    state, acts_curr, root_turn=root_turn, eff_contempt=eff_contempt
                )
                if exact_v is not None and immediate_flag and exact_act is not None:
                    values[k] = float(exact_v)
                    _expand_node(node_k, acts_curr, _boost_tactical_prior({}, acts_curr, exact_act, 0.92))
                    continue
                if exact_v is not None:
                    exact_overrides[k] = (float(exact_v), exact_act)
                pending.append((k, state, acts_curr))

            if pending:
                items = []
                for k, _st, ac in pending:
                    st_leaf = picked[k][1]
                    hist_leaf = picked[k][2]
                    if eff_contempt != 0.0:
                        d_off = -eff_contempt if st_leaf.turn == root_turn else eff_contempt
                        items.append((st_leaf, st_leaf.turn, None, hist_leaf, ac, d_off))
                    else:
                        items.append((st_leaf, st_leaf.turn, None, hist_leaf))
                try:
                    results = self.net.predict_batch(items, device=self.device)
                except (AttributeError, TypeError):
                    results = [
                        self.net.predict_state(
                            it[0], seat=it[1], world=None, history_counts=it[3], device=self.device
                        )
                        for it in items
                    ]
                for (k, st_leaf, acts_curr), (pol_leaf, v) in zip(pending, results):
                    if k in exact_overrides:
                        vf, ex_act = exact_overrides[k]
                        if ex_act is not None:
                            pol_leaf = _boost_tactical_prior(pol_leaf, acts_curr, ex_act, 0.75)
                    else:
                        vf = float(v)
                        if self.tactical_leaf_qsearch:
                            pol_leaf, vf = _calibrate_tactical_leaf(st_leaf, acts_curr, pol_leaf, vf)
                    values[k] = vf
                    _expand_node(picked[k][3], acts_curr, pol_leaf)

            for k, (path, state, _hist, _node) in enumerate(picked):
                _backpropagate(path, values[k], state, speed_tiebreak=self.speed_tiebreak)

        # =====================================================================
        # 分支 A：Gumbel Stochastic MCTS（Gumbel Top-k + Sequential Halving + Completed Q）
        # =====================================================================
        if self.use_gumbel and self.simulations >= 2:
            acts_list = list(root.children.keys())
            n_acts = len(acts_list)
            valid_indices = [i for i, a in enumerate(acts_list) if a not in avoid_hit]
            if not valid_indices:
                valid_indices = list(range(n_acts))

            priors_arr = np.array(
                [max(float(raw_priors[i]), 1e-6) for i in range(n_acts)], dtype=np.float64
            )
            p_valid_sum = float(priors_arr[valid_indices].sum()) or 1.0
            priors_norm = np.zeros(n_acts, dtype=np.float64)
            for i in valid_indices:
                priors_norm[i] = priors_arr[i] / p_valid_sum
            logits_arr = np.full(n_acts, -1e9, dtype=np.float64)
            for i in valid_indices:
                logits_arr[i] = math.log(max(priors_norm[i], 1e-8))

            # Gumbel 噪声：自博弈训练满额开启；确定性评测(temp<=1e-3, add_noise=False)置零保证零方差
            gumbels = np.zeros(n_acts, dtype=np.float64)
            noise_scale = 1.0 if add_noise else (0.0 if temperature <= 1e-3 else min(1.0, float(temperature)))
            if noise_scale > 0.0:
                for i in valid_indices:
                    u = min(1.0 - 1e-6, max(1e-6, rng.random()))
                    gumbels[i] = -math.log(-math.log(u)) * noise_scale

            rem_pool = root_state.remaining_types()

            def _completed_q_and_sigma() -> Tuple[np.ndarray, np.ndarray, float]:
                visits_i = np.array(
                    [root.children[acts_list[i]].visit_count for i in range(n_acts)], dtype=np.int32
                )
                emp_q = np.zeros(n_acts, dtype=np.float64)
                vis_prior_sum = 0.0
                vis_pq_sum = 0.0
                for i in valid_indices:
                    if visits_i[i] > 0:
                        ch = root.children[acts_list[i]]
                        qi = (
                            ch.exact_flip_q(rem_pool, fallback_q=float(root_raw_v))
                            if (self.stratified_flip and acts_list[i].kind == "flip")
                            else ch.q_value
                        )
                        emp_q[i] = qi
                        vis_prior_sum += priors_norm[i]
                        vis_pq_sum += priors_norm[i] * qi

                total_n = int(visits_i[valid_indices].sum())
                if total_n > 0 and vis_prior_sum > 1e-12:
                    q_bar = vis_pq_sum / vis_prior_sum
                    v_mix = (float(root_raw_v) + float(total_n) * q_bar) / (1.0 + float(total_n))
                else:
                    v_mix = float(root_raw_v)

                q_hat = np.where(visits_i > 0, emp_q, v_mix)
                max_n = float(visits_i.max()) if n_acts > 0 else 0.0
                # 自适应有界 Min-Max 线性单调变换（严格保持 Danihelka 单调改进定理，同时适配高和棋率窄值域 WDL）
                vis_qs = emp_q[visits_i > 0]
                if vis_qs.size >= 2:
                    q_span = max(float(vis_qs.max() - vis_qs.min()), 0.05)
                    q_base = float(vis_qs.min())
                else:
                    q_span = 0.20
                    q_base = float(v_mix)
                eff_slope = min(35.0, (self.gumbel_c_visit + max_n) * self.gumbel_c_scale / q_span)
                sigma_q = eff_slope * (q_hat - q_base)
                return q_hat, sigma_q, v_mix

            m_init = min(
                len(valid_indices),
                self.gumbel_max_considered,
                max(2, int(self.simulations)),
            )
            active_indices = sorted(
                valid_indices,
                key=lambda i: (gumbels[i] + logits_arr[i], logits_arr[i]),
                reverse=True,
            )[:m_init]

            num_phases = max(1, int(math.ceil(math.log2(max(2, len(active_indices))))))
            rem_sims = int(self.simulations)
            timed_out = False

            for phase_idx in range(num_phases):
                if rem_sims <= 0 or timed_out:
                    break
                k_cur = len(active_indices)
                if k_cur == 0:
                    break
                rem_phases = num_phases - phase_idx
                if phase_idx == num_phases - 1 or k_cur <= 2:
                    total_phase_sims = rem_sims
                else:
                    n_per = max(1, rem_sims // (rem_phases * k_cur))
                    total_phase_sims = min(rem_sims, n_per * k_cur)

                phase_queue: List[Action] = [
                    acts_list[active_indices[s % k_cur]] for s in range(total_phase_sims)
                ]
                rem_sims -= len(phase_queue)

                if self.batch_size <= 1:
                    for sim_j, f_act in enumerate(phase_queue):
                        if deadline is not None and (sim_j > 0 or phase_idx > 0) and time.perf_counter() >= deadline:
                            timed_out = True
                            break
                        _sim_once(forced_root_act=f_act)
                else:
                    q_pos = 0
                    while q_pos < len(phase_queue):
                        if deadline is not None and (q_pos > 0 or phase_idx > 0) and time.perf_counter() >= deadline:
                            timed_out = True
                            break
                        w = min(self.batch_size, len(phase_queue) - q_pos)
                        _run_wave_batch(phase_queue[q_pos : q_pos + w])
                        q_pos += w

                q_hat, sigma_q, _ = _completed_q_and_sigma()
                active_indices.sort(
                    key=lambda i: (gumbels[i] + logits_arr[i] + sigma_q[i], q_hat[i], logits_arr[i]),
                    reverse=True,
                )
                if phase_idx < num_phases - 1 and len(active_indices) > 2:
                    next_k = max(2, len(active_indices) // 2)
                    active_indices = active_indices[:next_k]

            q_hat, sigma_q, v_mix = _completed_q_and_sigma()
            best_idx = active_indices[0] if active_indices else valid_indices[0]
            if not add_noise and temperature <= 1e-3 and active_indices:
                best_idx = max(
                    active_indices,
                    key=lambda i: (logits_arr[i] + sigma_q[i], q_hat[i]),
                )
            elif add_noise and temperature <= 1e-3 and active_indices:
                best_idx = max(
                    active_indices,
                    key=lambda i: (logits_arr[i] + sigma_q[i], q_hat[i]),
                )

            # 构造严格单调策略改进目标 pi_improved = softmax(logits + sigma(Q_hat))
            imp_logits = logits_arr + sigma_q
            max_imp = float(np.max(imp_logits[valid_indices]))
            exp_imp = np.zeros(n_acts, dtype=np.float64)
            for i in valid_indices:
                exp_imp[i] = math.exp(max(-60.0, imp_logits[i] - max_imp))
            sum_exp = float(exp_imp.sum()) or 1.0
            target_probs = (exp_imp / sum_exp).astype(np.float32)

            chosen_act = acts_list[best_idx]
            pi_vec = np.zeros(3650, dtype=np.float32)
            pi_dict: Dict[Action, float] = {}
            for i, a in enumerate(acts_list):
                p_t = float(target_probs[i])
                pi_vec[action_to_index(a)] = p_t
                if temperature <= 1e-3:
                    # 保证 chosen_act 严格排第 1（>0.5），同时完整保留 #2/#3 Completed-Q 改进序供 Top-N 评测
                    pi_dict[a] = 0.5 * p_t + (0.5 if i == best_idx else 0.0)
                else:
                    pi_dict[a] = p_t

            # 根节点价值采用已访问改进分布期望 sum_a pi_improved(a) * Q_hat(a)
            root_value = float(np.dot(target_probs, q_hat.astype(np.float32)))
            return chosen_act, pi_vec, pi_dict, leaf_samples, root_value

        # =====================================================================
        # 分支 B：经典 PUCT 模式（100% 向后兼容）
        # =====================================================================
        if add_noise and len(root.children) > 1:
            num_acts = len(root.children)
            alphas = [0.15] * num_acts
            np_rng = np.random.default_rng(rng.randrange(1 << 31))
            dir_samples = np_rng.dirichlet(alphas)
            for (_act, child), d in zip(root.children.items(), dir_samples):
                child.prior = (1.0 - self.dirichlet_eps) * child.prior + self.dirichlet_eps * float(d)

        if self.batch_size <= 1:
            for sim_i in range(self.simulations):
                if deadline is not None and sim_i > 0 and time.perf_counter() >= deadline:
                    break
                _sim_once()
        else:
            done = 0
            while done < self.simulations:
                if deadline is not None and done > 0 and time.perf_counter() >= deadline:
                    break
                width = min(self.batch_size, self.simulations - done)
                _run_wave_batch([None] * width)
                done += width

        acts_list = list(root.children.keys())
        visits = np.array([root.children[a].visit_count for a in acts_list], dtype=np.float32)
        if self.stratified_flip:
            rem_pool_puct = root_state.remaining_types()
            q_vals = np.array(
                [
                    root.children[a].exact_flip_q(rem_pool_puct)
                    if a.kind == "flip"
                    else root.children[a].q_value
                    for a in acts_list
                ],
                dtype=np.float32,
            )
        else:
            q_vals = np.array([root.children[a].q_value for a in acts_list], dtype=np.float32)

        if avoid:
            avoid_indices = [i for i, a in enumerate(acts_list) if a in avoid_hit]
            if len(avoid_indices) < len(acts_list):
                for idx in avoid_indices:
                    visits[idx] = 0.0
                    q_vals[idx] = -999.0

        if temperature <= 1e-3:
            best_idx = int(np.lexsort((visits, q_vals))[-1])
            probs = np.zeros_like(visits)
            probs[best_idx] = 1.0
        else:
            visits_temp = visits ** (1.0 / temperature)
            total = visits_temp.sum()
            probs = visits_temp / (total if total > 0 else 1.0)
            if probs.sum() == 0:
                probs[np.argmax(q_vals)] = 1.0

        if add_noise and visits.max() > 0:
            target_visits = visits.copy()
            best_idx = int(np.lexsort((target_visits, q_vals))[-1])
            best_q = float(q_vals[best_idx])
            best_n = float(target_visits[best_idx])
            for idx_i in range(len(target_visits)):
                if (idx_i != best_idx
                        and 0.0 < target_visits[idx_i] < best_n
                        and q_vals[idx_i] < best_q - 0.15):
                    target_visits[idx_i] = 0.0
            t_sum = float(target_visits.sum())
            target_probs = (target_visits / t_sum) if t_sum > 0 else probs
        else:
            target_probs = probs

        pi_vec = np.zeros(3650, dtype=np.float32)
        pi_dict = {}
        for a, p_act, p_tgt in zip(acts_list, probs, target_probs):
            pi_dict[a] = float(p_act)
            pi_vec[action_to_index(a)] = float(p_tgt)

        chosen_act = rng.choices(acts_list, weights=probs.tolist(), k=1)[0]

        total_visits = sum(c.visit_count for c in root.children.values())
        root_value = None
        if total_visits > 0:
            root_value = sum(c.value_sum for c in root.children.values()) / total_visits

        return chosen_act, pi_vec, pi_dict, leaf_samples, root_value
