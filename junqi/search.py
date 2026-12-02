"""专家级军棋翻棋搜索核心 (Expert Search Engine for Junqi Fanqi)。

吸收计算机暗棋 (Chinese Dark Chess) 与现代博弈搜索前沿技术：
1. 静态搜索 (Quiescence Search / Q-Search): 结合 MVV-LVA 消除地平线效应与吃子震荡
2. 期望极大极小 (Expectiminimax) 与 Star1 几率剪枝: 精确处理翻棋几率节点
3. 64 位 Zobrist 哈希与置换表 (Transposition Table): PV 走法迁移与深度剪枝
4. 多级走法排序启发式: TT Move -> MVV-LVA -> 杀手着法 -> 历史启发 -> 安全翻棋 -> 静步
5. 迭代加深 (Iterative Deepening Search / IDS): 毫秒级时间预算动态控制与防超时回退
6. 树内重复局面检测与防循环和棋
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional

from .analysis import fortress_score
from .config import EvalWeights, RuleConfig, SearchConfig
from .core_bridge import (encode_state_blob, eval_expert_auto, make_cpp_qsearch,
                          make_cpp_search, make_cpp_weights,
                          probe_endgame_tb_state, qsearch_auto)
from .eval_expert import (DEFAULT_PIECE_VALUES, _get_alive_counts,
                          evaluate_expert, iter_direct_attack_targets)
from .rules import (ATTACKER_WINS, BOTH_DIE, CAMPS, COMPOSITION, DEFENDER_WINS,
                    HQS, NEIGHBORS, PLAY_POSITIONS, RANK_CN, Rank, battle,
                    is_camp, is_hq, is_rail, other)
from .state import (WIN_SCORE, Action, GameState, Piece,
                    classify_root_repetition_move, is_strict_chase_action)
from .tt import FLAG_EXACT, FLAG_LOWER_BOUND, FLAG_UPPER_BOUND, TranspositionTable
from .zobrist import compute_zobrist

# 杀手着法槽位数与历史启发上限
MAX_KILLERS = 2
MAX_HISTORY = 100_000
MAX_SEARCH_DEPTH = 64
DEFAULT_QSEARCH_DEPTH = 16

# 受限 Star1 展开的「战术重要性」分档。
#
# 为什么需要它（2026-09-16 实测）：受限展开原先取"剩余数量降序前 3"作为搜索子集，
# 而数量最多的身份恒为 连长/排长/工兵/地雷（每种 3 枚），司令/军长/炸弹（1~2 枚）
# 几乎总落入长尾只做静态估值 —— 与该增强要解决的"翻出敌大子被吃"盲区恰好相反。
# 改为按"战术重要性 → 出现概率 → 颜色 → 规范序"取前 3。
#
# ⚠ `_STAR1_KIND_ORDER` 与 `_STAR1_IMPORTANCE` 必须与
#   src_cpp/src/expert_search.cpp::kStar1Importance 完全一致
#   （C++ 侧有 expert_star1_importance() 自检入口 + 测试守卫）。
_STAR1_KIND_ORDER = (Rank.SI, Rank.JUN, Rank.SHI, Rank.LV, Rank.TUAN, Rank.YING,
                     Rank.LIAN, Rank.PAI, Rank.GONG, Rank.ZHA, Rank.LEI, Rank.QI)
_STAR1_IMPORTANCE = {Rank.SI: 5, Rank.JUN: 4, Rank.SHI: 3, Rank.LV: 2,
                     Rank.TUAN: 2, Rank.YING: 2, Rank.LIAN: 1, Rank.PAI: 1,
                     Rank.GONG: 1, Rank.ZHA: 6, Rank.LEI: 1, Rank.QI: 3}
_STAR1_KIND_INDEX = {r: i for i, r in enumerate(_STAR1_KIND_ORDER)}

# APK 开局库增强（2026-09-16）
# 官方 libjunqi.so 的中心行营黄金翻棋格 (对齐 0x5a3c0)
APK_CENTER_CAMP_FLIP_POSITIONS: Set[Tuple[int, int]] = frozenset({
    (3, 1), (3, 3), (4, 2),   # 上半场中心行营辐射位
    (7, 2), (8, 1), (8, 3),   # 下半场中心行营辐射位
})

# APK 开局优先翻棋加分（纯开局无子时生效）。
# ⚠ 量纲说明：APK 原生估价尺度是 SI=2560 / 连长=40，那里的 +150 是**强偏好**；
#   本引擎的翻棋排序尺度是 safety_score 20_000 + camp_expansion 最高 120_000，
#   故 +150 在这里只相当于 **同分并列时的 tie-break**（占 0.75%）。
#   实测效果：纯开局首翻 8/8 落在黄金格（改前落非黄金格），但 6 个黄金格同分，
#   实际恒定选到生成序第一的 (3,1) ⇒ 开局被确定化。要保持多样性需给格位分档或
#   允许随机 tie-break，属待决策项，本轮不改行为。
APK_FLIP_ROOT_BONUS = 150.0

# 切片 1（C++ 移植）：evaluate_expert 是否走 C++ 快路径。
# 默认值由等价性验收结果决定 —— 见
# docs/05-ExecutionPlans/CPP_EXPERT_ENGINE_PORT_PLAN.md 第五节"切片 1"。
# 验收判据：scratch/perf_baseline.py 的 280 状态估值 + 30 次 depth=2 搜索
# 逐位一致（阈值 1e-9）。未通过将本常量置回 False，C++ 侧即被完全旁路。
DEFAULT_USE_CPP_EVAL = True

# 切片 2：QSearch 是否走 C++ 快路径。验收判据同切片 1
# （perf_baseline 逐位一致 + 决策不变），未通过将本常量置回 False。
# C++ 侧未实现 QTT（纯缓存），故开启后 stats.qnodes 会**高于** Python 路径。
DEFAULT_USE_CPP_QSEARCH = True

# 切片 3：`_negamax` + 机会节点整棵子树是否走 C++。
# **根循环（IDS / degraded / avoid / root_scores）仍留在 Python** —— 它承载了
# 最易错的语义，留在原地可零风险复用既有实现与既有测试。
DEFAULT_USE_CPP_SEARCH = True


@dataclass
class SearchStats:
    nodes: int = 0
    qnodes: int = 0
    tt_hits: int = 0
    chance_nodes: int = 0
    star1_cutoffs: int = 0
    pvs_researches: int = 0
    lmr_reductions: int = 0
    lmr_researches: int = 0
    max_depth: int = 0
    time_elapsed_ms: float = 0.0
    root_scores: list[tuple[Action, float]] = field(default_factory=list)
    # P0 修复（审查 C2/C3/C13，2026-09-15）
    degraded: bool = False             # 首层未完成 / 根循环层内被打断 / 兜底选招
    root_scores_bounded: list[bool] = field(default_factory=list)
    # True 表示该根节点分数只是**上界**（被 alpha 窗口截断），不是精确值。
    # 排序仍然有效（上界低于另一动作的精确分 ⇒ 确实更差），但不可当绝对分展示。
    #
    # degraded 为 True 时的两点含义（返回值仍是合法动作、分值仍然有限）：
    #   - `score` 来自最后一次有产出的层，是真实值的**下界**估计（未搜完的层，
    #     未搜索的动作可能更优）；
    #   - `root_scores` 的候选集合可能是**截断**的（不覆盖全部合法动作），
    #     逐个分值与排序依然有效，但覆盖面不完整——top-N 展示与蒸馏软分布
    #     应结合本标记判断。


# ----------------------------------------------------------------- 迭代加深时限判据

def ids_next_depth_estimate(elapsed_ms: float, last_depth_ms: float) -> float:
    """外推"下一层大约要跑多久"（毫秒）。

    采用迭代加深的经典假设——**累计耗时会随深度大约翻倍**，
    因此下一层耗时不小于：本层耗时，也不小于累计耗时的一半。
    取两者较大值，且**不做比值外推**。
    """
    return max(float(last_depth_ms), float(elapsed_ms) * 0.5)


def should_stop_ids(elapsed_ms: float, budget_ms: float,
                    last_depth_ms: float, prev_depth_ms: float = 0.0) -> bool:
    """是否应在开始下一层迭代加深前停止（纯函数，可单测）。

    判据：**已用时间 + 下一层预估耗时 > 预算**。

    为什么不是"总耗时 > 预算的 25%"（旧实现）：与"下一深度预计超时"的语义
    完全不符 —— 1000ms 预算下 depth-1 只要用掉 260ms 就退出，剩余 740ms 全浪费。

    为什么**也不做比值外推**（第一版修复的做法）：实测 endgame 局面
    d1/d2/d3/d4 = 2.6/26.9/173/598 ms，实测比值 6.1 会把 d4 估成 891ms，
    于是 1000ms 预算下在 d3 就停 —— 只用了 171ms（17% 预算），比旧实现还少搜一层。
    改用"翻倍"假设（估计值 = max(本层, 累计/2)）后：
    d3 后估计 173ms，173+173 < 1000 继续 → d4 跑完 598ms，
    之后估计 425ms，600+425 > 1000 停止 —— 拿到与旧实现相同的深度，且预算用满 60%。

    `prev_depth_ms` 仅为兼容旧签名保留，不参与计算。
    """
    if budget_ms <= 0:
        return False
    estimate = ids_next_depth_estimate(elapsed_ms, last_depth_ms)
    return elapsed_ms + estimate > budget_ms


# 无战术目的营间空走节奏惩罚（压过中营/边营差价，根除单子 (3,2)<->(2,1) 往复互窜）
IDLE_CAMP_SHUTTLE_PENALTY = 18.0
# 纯明残局无推进营间空走轻惩罚（根除优势大子在后场 (8,2)<->(7,1) 往复逛街，放行向敌子/敌雷/敌旗推进）
ENDGAME_IDLE_SHUTTLE_PENALTY = 8.0


def is_idle_camp_shuttle(state: GameState, act: Action) -> bool:
    """判定是否为无战术目的的‘营间空走互窜’（如 (3,2)<->(2,1) 原地空耗先手）。

    放行（返回 False）的合法战术情形：
      1. 非营间移动，或目标格为吃子动作；
      2. 腾笼换鸟：原行营 `act.frm` 邻格已有己方营外可动明子等待补位接管；
      3. 抢防/围杀：目标空营 `act.to` 邻格已有敌方营外明子贴靠（需抢占卡位或进营威慑）；
      4. 纯明残局（hidden == 0）中，目标空营严格拉近了与最近敌方明子（战斗子/地雷/军旗）的曼哈顿距离。
    """
    if act.kind != "move" or act.to is None:
        return False
    if not (is_camp(act.frm) and is_camp(act.to)):
        return False
    if act.to in state.board:
        return False
    my = state.my_color()
    if my is None:
        return False
    opp = other(my)
    for nb in NEIGHBORS[act.frm]:
        if is_camp(nb):
            continue
        p = state.board.get(nb)
        if p is not None and p.revealed and p.color == my and p.rank not in (Rank.LEI, Rank.QI):
            return False
    for nb in NEIGHBORS[act.to]:
        if is_camp(nb):
            continue
        e = state.board.get(nb)
        if e is not None and e.revealed and e.color == opp:
            return False
    if state.remaining_hidden_count() <= 0:
        mover_pc = state.board.get(act.frm)
        if mover_pc is not None and mover_pc.revealed:
            my_combat_n = sum(
                1 for pc in state.board.values()
                if pc.revealed and pc.color == my and pc.rank not in (Rank.LEI, Rank.QI)
            )
            opp_combat_n = sum(
                1 for pc in state.board.values()
                if pc.revealed and pc.color == opp and pc.rank not in (Rank.LEI, Rank.QI)
            )
            opp_can_kill_mover = any(
                pc.revealed and pc.color == opp and pc.rank not in (Rank.LEI, Rank.QI)
                and (pc.rank == Rank.ZHA or (mover_pc.rank != Rank.ZHA and pc.rank > mover_pc.rank))
                for pc in state.board.values()
            )
            # 纯明残局劣势防守方（敌有更大子/炸弹且我方子数不占优）依托双营互倒保命属唯一正解，绝不扣分赶出营外（Game 3 尾盘根治）
            if opp_can_kill_mover and my_combat_n <= opp_combat_n:
                return False
        fr, fc = act.frm
        tr, tc = act.to
        d_frm = 999
        d_to = 999
        for ep, epc in state.board.items():
            if epc.revealed and epc.color == opp:
                df = abs(fr - ep[0]) + abs(fc - ep[1])
                dt = abs(tr - ep[0]) + abs(tc - ep[1])
                if df < d_frm:
                    d_frm = df
                if dt < d_to:
                    d_to = dt
        if d_to < d_frm:
            return False
    return True


def idle_camp_shuttle_penalty(state: GameState, act: Action) -> float:
    """返回营间空走节奏惩罚分（有暗子 18.0；纯明残局无推进空窜 8.0）。"""
    if not is_idle_camp_shuttle(state, act):
        return 0.0
    return IDLE_CAMP_SHUTTLE_PENALTY if state.remaining_hidden_count() > 0 else ENDGAME_IDLE_SHUTTLE_PENALTY


# 主动拿己方炸弹去撞敌方低价值子力的期权与先手折损（保留被迫护旗与残局清核豁免）
UNFAVORABLE_BOMB_TRADE_PENALTY = 14.0


def compute_root_urgency_adjustment(state: GameState, act: Action) -> float:
    """根节点子博弈完美性（Subgame Perfection）时效微调（纯公共态，零坐标硬编码）：
    解决固定深度 minimax 无时间折现因子（γ=1）导致“第 1 步立即入营/腾营救主”与
    “先空走废棋、第 3 步才入营/救主”或“3 步必死故第 1 步主动撞枪口白送”在叶节点同分的视界盲区：
      1. 腾笼换鸟与拔塞疏通救主 (+18.0 / +12.0)：营外司令/军长无空营且无安全活路（含双格死棺口袋与底线死角）时，
         立即驱动邻接低阶驻营友军腾营或封门友军让路；严禁主力自投无出口底角死袋 (-16.0 ~ -18.0)；
      2. 受直瞄主力一步入营 (+6.5 / +8.5)：营外受敌致命威胁的主力一步退入空行营；
      3. 一步无保护白送拦截 (-9.0 ~ -16.0)：严禁非弃杀静步主动踏入敌明子一步白吃火力网或炸弹白耗先手换位挨吃；
      4. 守营纪律与尾盘出击解禁：中前期守营弱子禁无故弃营 (-18.5)，少暗子尾盘（hidden < 8）全面放开重兵出营破阵。
    """
    if act.kind == "flip":
        # 5. 无援空营漏口翻棋微惩 (-1.5)：己方已有明战力且尚存 >=2 暗格时，盲翻既无己方驻营又无周边友军策应的
        #    空营紧邻暗格（一旦翻出敌子即白送敌方无阻空行营据点），以轻量根纪律打破偶层/NNUE 极微残差打平。
        my = state.my_color()
        if my is None:
            return 0.0
        pos = act.frm
        has_friendly_camp = False
        empty_adj_camps = 0
        friendly_guards = 0
        friendly_around_empty_camp = False
        board_get = state.board.get
        for np_ in NEIGHBORS[pos]:
            nb = board_get(np_)
            if is_camp(np_):
                if nb is not None and nb.revealed and nb.color == my:
                    has_friendly_camp = True
                elif nb is None:
                    empty_adj_camps += 1
                    for enp in NEIGHBORS[np_]:
                        ep = board_get(enp)
                        if ep is not None and ep.revealed and ep.color == my and ep.rank not in (Rank.LEI, Rank.QI):
                            friendly_around_empty_camp = True
            if nb is not None and nb.revealed and nb.color == my and nb.rank not in (Rank.LEI, Rank.QI):
                friendly_guards += 1
        if not has_friendly_camp and empty_adj_camps > 0 and friendly_guards == 0 and not friendly_around_empty_camp:
            has_my_combat = False
            hid_cnt = 0
            for p_ in state.board.values():
                if not p_.revealed:
                    hid_cnt += 1
                elif p_.color == my and p_.rank not in (Rank.LEI, Rank.QI):
                    has_my_combat = True
            if has_my_combat and hid_cnt >= 2:
                return -1.5
        return 0.0
    if act.kind != "move" or act.to is None:
        return 0.0
    my = state.my_color()
    if my is None:
        return 0.0
    mover = state.board.get(act.frm)
    if mover is None or not mover.revealed or mover.color != my:
        return 0.0
    opp = other(my)
    board_get = state.board.get
    my_counts, opp_counts = _get_alive_counts(state, my=my)

    def _is_lethal_for_brass(b_map: dict, src_sq: tuple[int, int], dst_sq: tuple[int, int], brass_pc: Piece) -> bool:
        if is_camp(dst_sq):
            return False
        sim_b = dict(b_map)
        sim_b.pop(src_sq, None)
        sim_b[dst_sq] = brass_pc
        for ep, epc in sim_b.items():
            if ep == dst_sq or not epc.revealed or epc.color != opp or epc.rank in (Rank.LEI, Rank.QI):
                continue
            if battle(epc.rank, brass_pc.rank) in (ATTACKER_WINS, BOTH_DIE):
                if dst_sq in iter_direct_attack_targets(sim_b, ep):
                    return True
        return False

    def _is_unprotected_free_hang(b_after: dict, dst_sq: tuple[int, int], m_rk: Rank) -> bool:
        if is_camp(dst_sq):
            return False
        killers: list[Rank] = []
        for ep, epc in b_after.items():
            if ep == dst_sq or not epc.revealed or epc.color != opp or epc.rank in (Rank.LEI, Rank.QI):
                continue
            if battle(epc.rank, m_rk) == ATTACKER_WINS:
                if dst_sq in iter_direct_attack_targets(b_after, ep):
                    killers.append(epc.rank)
        if not killers:
            return False
        # 对手可自由选择最高阶吃子方（如 G1_Ply163 红军长吃营长而非红师长吃），仅当连敌最高阶非炸吃子者都受我方反制时才算有保护
        non_zha_killers = [r for r in killers if r != Rank.ZHA]
        best_killer = max(non_zha_killers, key=lambda r: int(r)) if non_zha_killers else killers[0]
        for ap, apc in b_after.items():
            if ap == dst_sq or not apc.revealed or apc.color != my or apc.rank in (Rank.LEI, Rank.QI):
                continue
            if battle(apc.rank, best_killer) in (ATTACKER_WINS, BOTH_DIE):
                if dst_sq in iter_direct_attack_targets(b_after, ap):
                    return False
        return True

    opp_nemesis_for_si = opp_counts.get((opp, Rank.ZHA), 0) > 0
    opp_nemesis_for_jun = opp_nemesis_for_si or (opp_counts.get((opp, Rank.SI), 0) > 0)

    # 检查是否存在营外被堵死或困于双格/底线死棺口袋的己方司令/军长
    blocking_camps: set[tuple[int, int]] = set()
    blocking_exits: set[tuple[int, int]] = set()
    for pos, pc in state.board.items():
        if not pc.revealed or pc.color != my or pc.rank not in (Rank.SI, Rank.JUN) or is_camp(pos):
            continue
        has_nemesis = opp_nemesis_for_si if pc.rank == Rank.SI else opp_nemesis_for_jun
        has_empty_camp = any(is_camp(nb) and board_get(nb) is None for nb in NEIGHBORS[pos])
        if has_empty_camp:
            continue
        safe_open_escapes = 0
        local_camps: list[tuple[int, int]] = []
        local_rail_corks: list[tuple[int, int]] = []
        for nb in NEIGHBORS[pos]:
            t = board_get(nb)
            if t is None or (
                t.revealed and t.color == opp and not is_camp(nb)
                and battle(pc.rank, t.rank) == ATTACKER_WINS
            ):
                if _is_lethal_for_brass(state.board, pos, nb, pc):
                    continue
                if has_nemesis and nb[0] in (0, 11):
                    # 底线非铁路格无行营无铁道，敌存克星时绝不算安全逃生口
                    continue
                sim_nb = dict(state.board)
                sim_nb.pop(pos, None)
                sim_nb[nb] = pc
                onward_ok = 0
                bridge_camps: list[tuple[int, int]] = []
                bridge_rail_corks: list[tuple[int, int]] = []
                for nb2 in NEIGHBORS[nb]:
                    if nb2 == pos:
                        continue
                    t2 = sim_nb.get(nb2)
                    if t2 is None or (
                        t2.revealed and t2.color == opp and not is_camp(nb2)
                        and battle(pc.rank, t2.rank) == ATTACKER_WINS
                    ):
                        if not _is_lethal_for_brass(sim_nb, nb, nb2, pc):
                            onward_ok += 1
                    elif (
                        t2 is not None and t2.revealed and t2.color == my
                        and t2.rank not in (Rank.LEI, Rank.QI, Rank.ZHA)
                        and t2.rank < pc.rank
                    ):
                        if is_camp(nb2):
                            opp_can_steal = any(
                                (ep := board_get(cnb)) is not None
                                and ep.revealed and ep.color == opp
                                and ep.rank not in (Rank.LEI, Rank.QI)
                                for cnb in NEIGHBORS[nb2]
                            )
                            if not opp_can_steal:
                                bridge_camps.append(nb2)
                        elif is_rail(nb2):
                            bridge_rail_corks.append(nb2)
                if onward_ok > 0:
                    safe_open_escapes += 1
                    break
                if t is None:
                    if bridge_camps:
                        local_camps.extend(bridge_camps)
                    if bridge_rail_corks:
                        local_rail_corks.extend(bridge_rail_corks)
            elif t is not None and t.revealed and t.color == my and t.rank not in (Rank.LEI, Rank.QI):
                if is_camp(nb) and t.rank != Rank.ZHA and t.rank < pc.rank:
                    opp_can_steal = any(
                        (ep := board_get(cnb)) is not None
                        and ep.revealed and ep.color == opp
                        and ep.rank not in (Rank.LEI, Rank.QI)
                        for cnb in NEIGHBORS[nb]
                    )
                    if not opp_can_steal:
                        local_camps.append(nb)
                elif not is_camp(nb) and is_rail(nb) and t.rank < pc.rank:
                    local_rail_corks.append(nb)
        if safe_open_escapes == 0:
            if local_camps:
                blocking_camps.update(local_camps)
            if local_rail_corks:
                blocking_exits.update(local_rail_corks)

    nxt_board_act = dict(state.board)
    del nxt_board_act[act.frm]
    nxt_board_act[act.to] = mover
    dst_orig = board_get(act.to)
    adj = 0.0

    # 1. 立即腾空堵住受困司令/军长的行营或铁道封口（低阶友军让位救主，且落点不得白送）
    if blocking_camps or blocking_exits:
        if act.frm in blocking_camps:
            if dst_orig is not None or not _is_unprotected_free_hang(nxt_board_act, act.to, mover.rank):
                adj += 18.0
            else:
                adj += 6.0
        elif act.frm in blocking_exits:
            if dst_orig is not None or not _is_unprotected_free_hang(nxt_board_act, act.to, mover.rank):
                adj += 12.0
        elif dst_orig is None and not is_camp(act.to):
            adj -= 4.0

    # 1.5 严禁司令/军长在敌方明克星（明司令/明炸弹）在场时自投底线死角或零活路口袋（如 Game 1 Ply 55/59）
    if mover.rank in (Rank.SI, Rank.JUN) and not is_camp(act.to):
        killed_nemesis = (
            dst_orig is not None and dst_orig.revealed and dst_orig.color == opp
            and dst_orig.rank in (Rank.QI, Rank.SI, Rank.ZHA)
        )
        if not killed_nemesis:
            min_rev_nemesis_dist = 999
            for ep, epc in state.board.items():
                if ep == act.to or not epc.revealed or epc.color != opp:
                    continue
                if epc.rank == Rank.ZHA or (mover.rank == Rank.JUN and epc.rank == Rank.SI):
                    d_nem = abs(ep[0] - act.to[0]) + abs(ep[1] - act.to[1])
                    if d_nem < min_rev_nemesis_dist:
                        min_rev_nemesis_dist = d_nem
            if min_rev_nemesis_dist < 999:
                to_empty_camp = any(is_camp(nb) and nxt_board_act.get(nb) is None for nb in NEIGHBORS[act.to])
                if not to_empty_camp:
                    safe_exits = 0
                    for nb in NEIGHBORS[act.to]:
                        t_nb = nxt_board_act.get(nb)
                        if t_nb is None or (
                            t_nb.revealed and t_nb.color == opp and not is_camp(nb)
                            and battle(mover.rank, t_nb.rank) == ATTACKER_WINS
                        ):
                            if not _is_lethal_for_brass(nxt_board_act, act.to, nb, mover):
                                safe_exits += 1
                    is_bait_cap = dst_orig is not None and dst_orig.rank <= Rank.LV
                    if safe_exits == 0:
                        adj -= 48.0 if is_bait_cap else 18.0
                    elif act.to in ((0, 0), (0, 4), (11, 0), (11, 4)) and safe_exits <= 1 and min_rev_nemesis_dist <= 5:
                        adj -= 48.0 if is_bait_cap else 18.0
                    elif act.to[0] in (0, 11) and act.frm[0] not in (0, 11) and safe_exits <= 1 and min_rev_nemesis_dist <= 4:
                        adj -= 15.0

    # 2. 营外可动子一步直入空行营（子博弈完美性 γ<1 时效微调：立刻进营优于先绕路第 3 步才进营；受直瞄大子/炸弹额外 +6.5）
    if not is_camp(act.frm) and is_camp(act.to) and dst_orig is None:
        if mover.rank not in (Rank.LEI, Rank.QI):
            adj += 2.0 if (mover.rank >= Rank.LV or mover.rank == Rank.ZHA) else 1.0
        if mover.rank >= Rank.SHI or mover.rank == Rank.ZHA:
            under_direct_fire = False
            under_camp_ambush = False
            for ep, epc in state.board.items():
                if not epc.revealed or epc.color != opp or epc.rank in (Rank.LEI, Rank.QI):
                    continue
                if battle(epc.rank, mover.rank) in (ATTACKER_WINS, BOTH_DIE):
                    if act.frm in iter_direct_attack_targets(state.board, ep):
                        under_direct_fire = True
                        break
                # 驻营敌炸弹/敌司令两步出营闪击与铁路封门威胁：优先一步入营避险而非拖延至第 3 手
                if (not under_camp_ambush and is_camp(ep)
                        and mover.rank in (Rank.SI, Rank.JUN)
                        and ((mover.rank == Rank.SI and epc.rank == Rank.ZHA)
                             or (mover.rank == Rank.JUN and epc.rank in (Rank.ZHA, Rank.SI)))):
                    for sp in NEIGHBORS[ep]:
                        if is_camp(sp) or board_get(sp) is not None:
                            continue
                        if act.frm in NEIGHBORS[sp]:
                            under_camp_ambush = True
                            break
                        if is_rail(sp):
                            sr, sc = sp
                            for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                                cr, cc = sr, sc
                                fb = 0
                                while True:
                                    nr, nc = cr + dr, cc + dc
                                    if not (0 <= nr < 12 and 0 <= nc < 5) or not is_rail((nr, nc)):
                                        break
                                    if (cr == 5 and nr == 6 and cc in (1, 3)) or (cr == 6 and nr == 5 and cc in (1, 3)):
                                        break
                                    if (nr, nc) == act.frm:
                                        under_camp_ambush = True
                                        break
                                    op2 = board_get((nr, nc))
                                    if op2 is not None:
                                        if op2.revealed and op2.color == opp and fb == 0 and op2.rank not in (Rank.LEI, Rank.QI):
                                            fb = 1
                                            cr, cc = nr, nc
                                            continue
                                        break
                                    cr, cc = nr, nc
                                if under_camp_ambush:
                                    break
                        if under_camp_ambush:
                            break
            if under_direct_fire:
                adj += 6.5
            elif under_camp_ambush:
                adj += 8.5
            elif mover.rank in (Rank.SI, Rank.JUN) and opp_nemesis_for_si:
                rem_hid_n = sum(1 for pc_h in state.board.values() if not pc_h.revealed)
                if 1 <= rem_hid_n <= 6 and any(
                    (nh := board_get(nb)) is not None and not nh.revealed
                    for nb in NEIGHBORS[act.frm]
                ):
                    adj += 6.0

    # 2.5 营外棋子一步无保护白送与炸弹空走挨吃时效折现（根治“3 步后受困故第 1 步破罐破摔撞枪口送吃” γ=1 平局；
    # 严禁拦截从行营主动跃出的弃子诱杀/断轨护工战术如 MS_25..30 / CR_17..18）
    if dst_orig is None and not is_camp(act.frm) and not is_camp(act.to):
        if mover.rank != Rank.ZHA:
            if _is_unprotected_free_hang(nxt_board_act, act.to, mover.rank):
                adj -= min(18.0, 6.5 + 0.25 * DEFAULT_PIECE_VALUES.get(mover.rank, 20.0))
        else:
            for ep, epc in nxt_board_act.items():
                if ep == act.to or not epc.revealed or epc.color != opp or epc.rank in (Rank.LEI, Rank.QI):
                    continue
                if epc.rank != Rank.ZHA and epc.rank <= Rank.TUAN:
                    if act.to in iter_direct_attack_targets(nxt_board_act, ep):
                        adj -= 9.0
                        break

    # 3. 守营弱子在敌方更高阶明子贴营窥视且无友军接防时无故弃营（非吃子、非腾营救主），白送据点
    if is_camp(act.frm) and dst_orig is None and act.frm not in blocking_camps:
        if mover.rank not in (Rank.SI, Rank.JUN, Rank.ZHA):
            max_adj_enemy: Optional[Rank] = None
            for nb in NEIGHBORS[act.frm]:
                if is_camp(nb):
                    continue
                e = board_get(nb)
                if (e is not None and e.revealed and e.color == opp
                        and e.rank not in (Rank.LEI, Rank.QI, Rank.ZHA)
                        and e.rank > mover.rank):
                    if max_adj_enemy is None or e.rank > max_adj_enemy:
                        max_adj_enemy = e.rank
            if max_adj_enemy is not None:
                has_friendly_contestant = any(
                    (not is_camp(nb))
                    and (p := board_get(nb)) is not None
                    and p.revealed and p.color == my
                    and (p.rank == Rank.ZHA or (p.rank not in (Rank.LEI, Rank.QI) and p.rank >= max_adj_enemy))
                    for nb in NEIGHBORS[act.frm]
                )
                if not has_friendly_contestant:
                    adj -= 18.5

        # 4. 封堵“先出营踏空一步、下回合再缩回营”伪机动漏洞：
        # 中小守营子（<=团长）只要盘面仍有暗子即严禁无威胁弃营踏空（防止 G3_Ply180 劣势守营连长乱跑送死）；
        # 高阶主力与炸弹（司/军/师/旅/炸）在少暗子尾盘（hidden < 8）全面解禁出营前压破阵（Game 2 根治）
        # 仅在真实长盘收官（ply >= 80, 1 <= hid_now <= 6）且敌方暗池已零炸弹、我方手握最高压制主力时，
        # 解禁高阶主力（司/军/师，绝不含驻营炸弹！）出营前压破阵；其余有暗子局面严格保持守营纪律（CP_04 / BD_02 零退化）
        hid_now = state.remaining_hidden_count()
        opp_rev_zha = sum(
            1 for pc in state.board.values()
            if pc.revealed and pc.color == opp and pc.rank == Rank.ZHA
        )
        opp_unrev_zha = max(0, opp_counts.get((opp, Rank.ZHA), 0) - opp_rev_zha)
        my_max_non_zha = max(
            (int(pc.rank) for pc in state.board.values()
             if pc.revealed and pc.color == my and pc.rank not in (Rank.LEI, Rank.QI, Rank.ZHA)),
            default=0,
        )
        opp_max_non_zha = max(
            (int(pc.rank) for pc in state.board.values()
             if pc.revealed and pc.color == opp and pc.rank not in (Rank.LEI, Rank.QI, Rank.ZHA)),
            default=0,
        )
        unlock_late_heavy = (
            mover.rank in (Rank.SI, Rank.JUN, Rank.SHI)
            and state.ply >= 80
            and 1 <= hid_now <= 6
            and opp_unrev_zha == 0
            and my_max_non_zha > opp_max_non_zha
        )
        outgunned_endgame_defender = False
        if hid_now == 0 and mover.rank != Rank.ZHA:
            my_c_n = sum(
                1 for pc in state.board.values()
                if pc.revealed and pc.color == my and pc.rank not in (Rank.LEI, Rank.QI)
            )
            opp_c_n = sum(
                1 for pc in state.board.values()
                if pc.revealed and pc.color == opp and pc.rank not in (Rank.LEI, Rank.QI)
            )
            opp_kills_mover = any(
                pc.revealed and pc.color == opp and pc.rank not in (Rank.LEI, Rank.QI)
                and (pc.rank == Rank.ZHA or pc.rank > mover.rank)
                for pc in state.board.values()
            )
            outgunned_endgame_defender = opp_kills_mover and (my_c_n <= opp_c_n)
        apply_camp_hold = (hid_now > 0) and (not unlock_late_heavy)
        if not is_camp(act.to) and mover.rank != Rank.GONG and (apply_camp_hold or outgunned_endgame_defender):
            has_friendly_waiter = any(
                (not is_camp(nb))
                and (p := board_get(nb)) is not None
                and p.revealed and p.color == my and p.rank not in (Rank.LEI, Rank.QI)
                for nb in NEIGHBORS[act.frm]
            )
            if not has_friendly_waiter:
                opp_can_steal_camp = outgunned_endgame_defender and any(
                    (e := board_get(nb)) is not None
                    and e.revealed and e.color == opp
                    and e.rank not in (Rank.LEI, Rank.QI)
                    for nb in NEIGHBORS[act.frm]
                )
                if opp_can_steal_camp:
                    adj -= 12.0
                else:
                    creates_threat = False
                    for tp in iter_direct_attack_targets(nxt_board_act, act.to):
                        if is_camp(tp):
                            continue
                        tpc = nxt_board_act.get(tp)
                        if tpc is not None and tpc.revealed and tpc.color == opp and tpc.rank != Rank.QI:
                            res_bt = battle(mover.rank, tpc.rank)
                            if res_bt == ATTACKER_WINS or (
                                mover.rank == Rank.ZHA and res_bt == BOTH_DIE
                                and tpc.rank in (Rank.SI, Rank.JUN, Rank.SHI, Rank.ZHA)
                            ):
                                creates_threat = True
                                break
                    if not creates_threat:
                        adj -= 18.5 if apply_camp_hold else 6.0

    # 5. 中盘暗子尚多时（hidden >= 12），弱子（排/连/营）禁止在营外道路无目的逛街（非吃子、非逃命、非靠营、非构威胁/拆弹）
    if (not is_camp(act.frm) and not is_camp(act.to) and dst_orig is None
            and mover.rank in (Rank.PAI, Rank.LIAN, Rank.YING)
            and state.remaining_hidden_count() >= 12):
        escaping_threat = False
        for ep, epc in state.board.items():
            if not epc.revealed or epc.color != opp or epc.rank in (Rank.LEI, Rank.QI):
                continue
            if battle(epc.rank, mover.rank) in (ATTACKER_WINS, BOTH_DIE):
                if act.frm in iter_direct_attack_targets(state.board, ep):
                    escaping_threat = True
                    break
        staging_empty_camp = any(
            is_camp(nb) and nb not in state.board for nb in NEIGHBORS[act.to]
        )
        if not escaping_threat and not staging_empty_camp:
            creates_useful_threat = False
            for tp in iter_direct_attack_targets(nxt_board_act, act.to):
                if is_camp(tp):
                    continue
                tpc = nxt_board_act.get(tp)
                if tpc is not None and tpc.revealed and tpc.color == opp and tpc.rank != Rank.QI:
                    res = battle(mover.rank, tpc.rank)
                    if res == ATTACKER_WINS or (res == BOTH_DIE and tpc.rank == Rank.ZHA):
                        creates_useful_threat = True
                        break
            if not creates_useful_threat:
                adj -= 5.0

    # 6. 开局抢营竞速期（hidden >= 24 且空行营 >= 4）：抑制驻营棋子为贪吃边路无害排长而弃营踏空耗费两步先手（Game 2 Ply 15 根治）
    if (is_camp(act.frm) and not is_camp(act.to)
            and dst_orig is not None and dst_orig.revealed and dst_orig.color == opp
            and dst_orig.rank == Rank.PAI
            and state.remaining_hidden_count() >= 24):
        empty_camps_n = sum(1 for cp in CAMPS if cp not in state.board)
        if empty_camps_n >= 4:
            near_my_flag = any(
                (p := board_get(nb)) is not None and p.revealed and p.color == my and p.rank == Rank.QI
                for nb in NEIGHBORS[act.to]
            )
            if not near_my_flag:
                adj -= 10.5

    return adj


def is_unfavorable_bomb_trade(state: GameState, act: Action) -> bool:
    """判定是否为主动耗费先手、用己方炸弹去撞击敌方低阶子力的亏本自爆。

    放行（返回 False）的合理战术情形：
      1. 非移动吃子，或己方移动子不是炸弹；
      2. 目标为司令、军长、师长、敌方炸弹或军旗（高价值兑子/扛旗）；
      3. 敌方司/军/师已全部阵亡时，炸掉敌方剩余最高阶主力（如仅存的旅长/团长）；
      4. 紧急护旗：该敌子一步可触达己方已暴露军旗，或敌工兵贴靠己方护旗地雷。
    """
    if act.kind != "move" or act.to is None:
        return False
    mover = state.board.get(act.frm)
    if mover is None or not mover.revealed or mover.rank != Rank.ZHA:
        return False
    my = state.my_color()
    if my is None or mover.color != my:
        return False
    target = state.board.get(act.to)
    if target is None or not target.revealed or target.color == my:
        return False
    if target.rank in (Rank.SI, Rank.JUN, Rank.SHI, Rank.ZHA, Rank.QI):
        return False

    # 临近 70 步无吃子判和生死线（剩余 <= 4 手）时，用炸弹吃子/排雷清零时钟续命属合理争胜手段
    if state.cfg.no_capture_draw_plies > 0 and state.quiet >= state.cfg.no_capture_draw_plies - 4:
        return False

    opp = other(my)
    my_counts, opp_counts = _get_alive_counts(state, my=my)

    # 若目标为敌方最后 1 枚地雷且我方仍有工兵存活，炸开孤雷可直接解锁拔旗通道
    if (state.cfg.flag_needs_mines_cleared
            and target.rank == Rank.LEI
            and opp_counts.get((opp, Rank.LEI), 0) <= 1
            and my_counts.get((my, Rank.GONG), 0) > 0):
        return False

    if target.rank in (Rank.LV, Rank.TUAN):
        has_top_brass = any(
            opp_counts.get((opp, rk), 0) > 0 for rk in (Rank.SI, Rank.JUN, Rank.SHI)
        )
        if not has_top_brass:
            max_rem = max(
                (rk for (c, rk), cnt in opp_counts.items()
                 if c == opp and cnt > 0 and rk not in (Rank.LEI, Rank.QI, Rank.ZHA)),
                default=Rank.PAI,
            )
            if target.rank >= max_rem:
                return False

    my_flag_pos = next(
        (p for p, pc in state.board.items()
         if pc.revealed and pc.color == my and pc.rank == Rank.QI),
        None,
    )
    if my_flag_pos is not None:
        for atk_sq in iter_direct_attack_targets(state.board, act.to):
            if atk_sq == my_flag_pos:
                return False
            if target.rank == Rank.GONG and atk_sq in NEIGHBORS[my_flag_pos]:
                g = state.board.get(atk_sq)
                if g is not None and g.revealed and g.color == my and g.rank == Rank.LEI:
                    return False

    return True


class ExpertSearchEngine:
    """专家级军棋翻棋搜索引擎。"""

    def __init__(self, weights: Optional[EvalWeights] = None,
                 tt_size_power: int = 18, seed: Optional[int] = None,
                 qsearch_depth: int = DEFAULT_QSEARCH_DEPTH,
                 use_qtt: bool = True, qtt_size_power: int = 16,
                 use_cpp_eval: Optional[bool] = None,
                 use_cpp_qsearch: Optional[bool] = None,
                 use_cpp_search: Optional[bool] = None,
                 use_lmr: Optional[bool] = None):
        self.w = weights or EvalWeights()
        self.use_lmr: Optional[bool] = use_lmr
        self._active_lmr: bool = bool(use_lmr) if use_lmr is not None else False
        self._root_lmr_reductions: int = 0
        self._root_lmr_researches: int = 0
        self.tt = TranspositionTable(size_power=tt_size_power)
        # 注：专家搜索核心（Expectiminimax + alpha-beta）为完全确定性算法，
        # self.rng 保留仅用于兼容外部调用；搜索过程不依赖伪随机数。
        self.rng = random.Random(seed)
        self.qsearch_depth = qsearch_depth

        # 切片 1：C++ evaluate_expert 快路径开关（None = 取模块默认）。
        # 权重对象需转成 C++ 结构，构造成本数微秒，故按 self.w 身份缓存。
        self.use_cpp_eval = DEFAULT_USE_CPP_EVAL if use_cpp_eval is None else use_cpp_eval
        self._cpp_w = None
        self._cpp_w_src = None

        # 切片 2：C++ QSearch 快路径开关。
        self.use_cpp_qsearch = (DEFAULT_USE_CPP_QSEARCH if use_cpp_qsearch is None
                                else use_cpp_qsearch)
        self._cpp_qs = None

        # 切片 3：C++ 搜索子树（negamax + Star1 机会节点）开关。
        self.use_cpp_search = (DEFAULT_USE_CPP_SEARCH if use_cpp_search is None
                               else use_cpp_search)
        self._cpp_search = None

        # QSearch 专用置换表（P1，2026-09-15）。
        # **必须与主表分离**：主表 TTEntry.depth 是"剩余搜索深度"，qsearch 的
        # depth_left 是"剩余吃子链长度"，语义不同。共用一张表会让 qsearch 写入的
        # depth_left=10 条目被 _negamax 的 depth=2 查询命中（entry.depth >= depth
        # ⇒ 10 >= 2），直接返回错误分数。
        # 实测（残局 ply=90）：(zobrist, depth_left) 重复率 54.3%（35538 → 16253），
        # 值得付出每次 7.4us 的 zobrist 成本，换取 evaluate_expert（104.7us）的命中豁免。
        self.use_qtt = use_qtt
        self.qtt = TranspositionTable(size_power=qtt_size_power)

        # 启发式表
        # killer_moves[depth] = list[Action]
        self.killers: list[list[Action]] = [[] for _ in range(MAX_SEARCH_DEPTH)]
        # history_table[(frm, to)] = score
        self.history: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
        self.countermoves: dict[tuple[tuple[int, int], tuple[int, int]], Action] = {}
        self._prev_move_stack: list[Optional[Action]] = [None] * MAX_SEARCH_DEPTH

        # 搜索状态与统计
        self.stats = SearchStats()
        self.deadline: float = float("inf")
        self.stopped = False

    def clear_heuristics(self):
        """清空杀手着法与历史表（含 QSearch 置换表）。"""
        self.killers = [[] for _ in range(MAX_SEARCH_DEPTH)]
        self.history.clear()
        self.countermoves.clear()
        self._prev_move_stack = [None] * MAX_SEARCH_DEPTH
        self.qtt.clear()
        if self._cpp_search is not None:
            self._cpp_search.clear_heuristics()

    # ------------------------------------------------------------- 估值派发

    def _cpp_weights(self):
        """返回 self.w 对应的 C++ 权重对象（按身份缓存）；不可用时关闭快路径。"""
        if self._cpp_w is None or self._cpp_w_src is not self.w:
            try:
                self._cpp_w = make_cpp_weights(self.w)
                self._cpp_w_src = self.w
            except Exception:  # noqa: BLE001 - 构建失败即永久退回 Python
                self.use_cpp_eval = False
                self._cpp_w = None
                self._cpp_w_src = None
        return self._cpp_w

    def _eval(self, state: GameState, seat: int) -> float:
        """叶子/机会节点估值：按 use_cpp_eval 在 C++ 与 Python 间派发。

        等价于 ``evaluate_expert(state, seat, self.w)``。C++ 侧不可用时
        ``eval_expert_auto`` 会自行透明降级，无需调用方处理。
        """
        if self.use_cpp_eval:
            return eval_expert_auto(state, seat, self.w,
                                    cpp_w=self._cpp_weights())
        return evaluate_expert(state, seat, self.w)

    # ------------------------------------------------------------- C++ 搜索子树（切片 3）

    def _cpp_search_engine(self):
        """返回复用的 C++ 搜索子树引擎；不可用时关闭开关。"""
        if self._cpp_search is None:
            try:
                self._cpp_search = make_cpp_search(self.w, self.qsearch_depth)
            except Exception:  # noqa: BLE001
                self.use_cpp_search = False
                self._cpp_search = None
        return self._cpp_search

    def _sync_cpp_search_stats(self):
        """把 C++ 子树的统计与 stopped 回写到 Python 侧 stats。"""
        cs = self._cpp_search
        if cs is None:
            return
        self.stats.nodes = cs.nodes
        self.stats.qnodes = cs.qnodes
        self.stats.chance_nodes = cs.chance_nodes
        self.stats.star1_cutoffs = cs.star1_cutoffs
        self.stats.pvs_researches = cs.pvs_researches
        self.stats.tt_hits = cs.tt_hits
        if hasattr(cs, "lmr_reductions"):
            self.stats.lmr_reductions = self._root_lmr_reductions + cs.lmr_reductions
        if hasattr(cs, "lmr_researches"):
            self.stats.lmr_researches = self._root_lmr_researches + cs.lmr_researches
        if cs.stopped:
            self.stopped = True

    # ------------------------------------------------------------- 走法排序

    def _score_action(self, act: Action, state: GameState, ply_depth: int,
                      tt_move: Optional[Action] = None) -> float:
        """为候选走法打分，实现高精度排序。"""
        # 1. 置换表最佳着法 (最高优先级)
        if tt_move is not None and act == tt_move:
            return 1_000_000.0

        my = state.my_color()

        if act.kind == "move":
            target = state.board.get(act.to)
            mover = state.board.get(act.frm)
            mover_rank = mover.rank if mover else Rank.PAI
            attacker_val = self.w.piece.get(mover_rank, 30.0)

            # 2. 吃明子: MVV-LVA 排序 (Most Valuable Victim - Least Valuable Attacker)
            if target is not None and target.revealed and target.color != my:
                res = battle(mover_rank, target.rank)
                victim_val = self.w.piece.get(target.rank, 30.0)

                # 2.1 行营单向打击特权与安全出营判定
                # (用户核心准则：若出营击杀不会导致丢营，严禁扣分，吃子后下步能回营即属完全控制)
                camp_outstrike_bonus = 0.0
                camp_lose_risk = False
                if is_camp(act.frm):
                    enemy_can_enter = False
                    opp = other(my) if my else None
                    if opp is not None:
                        for np in NEIGHBORS[act.frm]:
                            if np == act.to:
                                continue
                            e = state.board.get(np)
                            if e is not None and e.revealed and e.color == opp and e.rank not in (Rank.LEI, Rank.QI):
                                enemy_can_enter = True
                                break
                        if not enemy_can_enter and is_rail(act.frm):
                            for rk_pos, rk_pc in state.board.items():
                                if rk_pos == act.to:
                                    continue
                                if rk_pc.revealed and rk_pc.color == opp and is_rail(rk_pos) and rk_pc.rank not in (Rank.LEI, Rank.QI):
                                    if rk_pos[0] == act.frm[0] or rk_pos[1] == act.frm[1]:
                                        enemy_can_enter = True
                                        break
                    if enemy_can_enter:
                        camp_lose_risk = True
                    else:
                        camp_outstrike_bonus = getattr(self.w, "camp_outstrike_bias", 400_000.0)

                # 2.2 小子贴身拆弹定式 (2026-09-06 实证：炸弹 47.5% 杀伤连排团工营)
                # 当目标是敌方炸弹，且攻击方是小子（连/排/工/营/团），主动撞弹消灭敌核武器，属于战略必争定式
                bomb_suicide_bonus = 0.0
                if target.rank == Rank.ZHA and mover_rank in (
                    Rank.LIAN, Rank.PAI, Rank.GONG, Rank.YING, Rank.TUAN
                ):
                    bomb_suicide_bonus = getattr(self.w, "bomb_suicide_exchange", 150_000.0)

                if target.rank == Rank.QI:
                    # 一步扛旗直接制胜，赋予最高战术排序优先级
                    return 900_000.0

                if res == ATTACKER_WINS:
                    # 稳赚吃子: 目标越值钱、攻击者越廉价越优先
                    score = 500_000.0 + camp_outstrike_bonus + victim_val * 100.0 - attacker_val
                    if camp_lose_risk:
                        score -= 100_000.0
                    return score
                elif res == BOTH_DIE:
                    # 兑子: 炸弹或同级兑换 (含小子贴身拆弹战略加分)
                    score = 300_000.0 + camp_outstrike_bonus + bomb_suicide_bonus + victim_val * 100.0 - attacker_val
                    if camp_lose_risk:
                        score -= 100_000.0
                    return score
                else:
                    # 亏损/送吃
                    return -100_000.0 + victim_val - attacker_val

            # 3. 进行营避险 / 占营进驻核心据点 (实证：前 20 手走子 82.7% 为进营)
            if is_camp(act.to):
                if is_camp(act.frm):
                    # 3.0 营间互窜 (Camp-to-camp idle shuttle)：
                    # 在两营之间无吃子往复闲走，既不增加净占营数，又放弃既有据点与拓荒，赋予重度负优先级！
                    return -200_000.0
                # 进驻空行营是绝对免死与据点化的战略特权，优先级高于普通翻棋
                camp_prio = 250_000.0 if act.to not in state.board else 150_000.0
                # 若进营位置邻接敌方炸弹，具有"卡营逼弹"免死压制特权
                opp = other(my) if my else None
                pin_bomb_bonus = 0.0
                if opp is not None and act.to not in state.board:
                    for np in NEIGHBORS[act.to]:
                        e = state.board.get(np)
                        if e is not None and e.revealed and e.color == opp and e.rank == Rank.ZHA:
                            pin_bomb_bonus = 50_000.0
                            break
                side_pivot_bonus = 0.0
                if (my is not None and act.to not in state.board
                        and act.to not in ((3, 2), (8, 2))
                        and state.remaining_hidden_count() >= 20):
                    center_pos = (3, 2) if act.to[0] < 6 else (8, 2)
                    if center_pos not in state.board:
                        in_up = act.to[0] < 6
                        half_combat = sum(
                            1 for (pr, _pc_c), pc in state.board.items()
                            if ((pr < 6) if in_up else (pr >= 6))
                            and pc.revealed and pc.color == my
                            and pc.rank not in (Rank.LEI, Rank.QI)
                        )
                        if half_combat <= 1:
                            side_pivot_bonus = 6_000.0
                return camp_prio + pin_bomb_bonus + side_pivot_bonus + self.w.piece.get(mover_rank, 20.0)

            # 3.1 离开行营走入空地 (非吃子出营：除逃营外，无故弃营属于严重失误)
            if is_camp(act.frm) and not is_camp(act.to):
                if mover_rank == Rank.ZHA:
                    return -350_000.0  # 严禁炸弹弃营乱窜
                elif mover_rank >= Rank.SHI:
                    return -250_000.0  # 严禁大子弃营乱走
                else:
                    opp = other(my) if my else None
                    if opp is not None:
                        for np in NEIGHBORS[act.frm]:
                            e = state.board.get(np)
                            if e is not None and e.revealed and e.color == opp and e.rank not in (Rank.LEI, Rank.QI):
                                if battle(e.rank, mover_rank) in (ATTACKER_WINS, BOTH_DIE):
                                    return -350_000.0  # 敌大子窥视下出营送死严惩
                    return -200_000.0  # 普通弱子无故弃营也予重罚，优先于营内拓荒或伏击

            # 3.2 大子向空行营安全中继推进 (2026-09-06 实战修复：截图19手师长安全挺进 (6,1)->(6,2)->中营)
            if not is_camp(act.frm) and not is_camp(act.to) and mover_rank >= Rank.SHI:
                # 检查落点 act.to 是否是通达空行营的安全中继站 (1步或2步可达空营)
                reaches_empty_camp = False
                for n1 in NEIGHBORS[act.to]:
                    if is_camp(n1) and n1 not in state.board:
                        reaches_empty_camp = True
                        break
                    if n1 not in state.board:
                        for cp in NEIGHBORS[n1]:
                            if is_camp(cp) and cp not in state.board:
                                reaches_empty_camp = True
                                break
                    if reaches_empty_camp:
                        break

                if reaches_empty_camp:
                    opp = other(my) if my else None
                    is_safe = True
                    if opp is not None:
                        for np in NEIGHBORS[act.to]:
                            e = state.board.get(np)
                            if e is not None and e.revealed and e.color == opp and e.rank not in (Rank.LEI, Rank.QI):
                                if battle(e.rank, mover_rank) in (ATTACKER_WINS, BOTH_DIE):
                                    is_safe = False
                                    break
                    if is_safe:
                        return 200_000.0 + attacker_val * 100.0

            # 4. 杀手着法 (Killer Moves)
            if ply_depth < len(self.killers) and act in self.killers[ply_depth]:
                return 50_000.0

            # 4.5 反击启发 (Countermove Heuristic，仅限时模式启用以保持定深单测逐位兼容)
            if self._active_lmr and ply_depth > 0 and ply_depth - 1 < len(self._prev_move_stack):
                pm = self._prev_move_stack[ply_depth - 1]
                if pm is not None and pm.kind == "move":
                    cm = self.countermoves.get((pm.frm, pm.to))
                    if cm == act:
                        return 42_000.0

            # 5. 历史启发 (History Heuristic)
            h_score = self.history.get((act.frm, act.to), 0)
            if h_score > 0:
                return 10_000.0 + min(h_score, 30_000.0)

            # 6. 普通移动 (Quiet Move)
            # 偏好向铁路或中心靠拢
            r, c = act.to
            center_bias = 4 - abs(r - 5.5) - abs(c - 2)
            return 1000.0 + center_bias * 10.0

        elif act.kind == "flip":
            # 翻棋排序：根据周围邻域攻防态势、行营据点辐射度与领地偏好计算综合指数
            pos = act.frm
            r, c = pos
            safety_score = 0.0
            opp = other(my) if my else None
            
            # APK 开局库增强 (2026-09-16): 优先翻中心行营周围的黄金暗子格
            # 仅在纯开局阶段 (全盘无己方明子) 时生效，对齐官方 libjunqi.so 的 0x5a3c0 逻辑
            apk_flip_bonus = 0.0
            revealed_friendly_pieces = 0
            total_my_combat = 0
            for p in state.board.values():
                if p.revealed and p.color == my:
                    revealed_friendly_pieces += 1
                    if p.rank not in (Rank.LEI, Rank.QI):
                        total_my_combat += 1
            if revealed_friendly_pieces == 0 and pos in APK_CENTER_CAMP_FLIP_POSITIONS:
                apk_flip_bonus = APK_FLIP_ROOT_BONUS
            
            # 1. 依托行营辐射拓荒 (实证：96.2% 邻营翻棋，开局首翻即据点)
            # 用户核心战略：依托己方已控行营，向周围暗子辐射拓荒翻棋
            # 翻出自子可立即协同，翻出敌子被营内子单向就近扑杀无损失 (开局 50.1% 吃子源自行营扑杀)
            camp_expansion_bonus = 0.0
            has_friendly_camp = False
            friendly_camp_combat_rank = 0
            has_safe_empty_camp = False
            friendly_around_empty_camp = False
            empty_adj_camps = 0
            for np in NEIGHBORS[pos]:
                if is_camp(np):
                    cb = state.board.get(np)
                    if cb is not None and cb.revealed and cb.color == my:
                        has_friendly_camp = True
                        if cb.rank not in (Rank.LEI, Rank.QI):
                            friendly_camp_combat_rank = max(friendly_camp_combat_rank, cb.rank)
                    elif np not in state.board:
                        empty_adj_camps += 1
                        enemy_around_camp = False
                        for enp in NEIGHBORS[np]:
                            e = state.board.get(enp)
                            if e is not None and e.revealed:
                                if e.color == opp:
                                    enemy_around_camp = True
                                elif e.color == my and e.rank not in (Rank.LEI, Rank.QI):
                                    friendly_around_empty_camp = True
                        if not enemy_around_camp:
                            has_safe_empty_camp = True

            # 2. 开局领地与中前场咽喉偏好 (对称结构：避免盲目翻底线深处暗子)
            territory_bias = 0.0
            if 2 <= r <= 4 or 7 <= r <= 9:
                territory_bias = 25_000.0  # 行营核心辐射带
            elif r in (5, 6):
                territory_bias = 20_000.0  # 前线关隘与中路铁路
            elif r in (1, 10):
                territory_bias = 5_000.0   # 次底线
            elif r in (0, 11):
                territory_bias = -20_000.0 # 底线边角，开荒优先级较低

            friendly_guards = 0
            enemy_threats = 0

            for np in NEIGHBORS[pos]:
                nb = state.board.get(np)
                if nb is not None and nb.revealed:
                    if nb.color == my:
                        if nb.rank >= Rank.SHI:
                            friendly_guards += 2
                        elif nb.rank not in (Rank.LEI, Rank.QI):
                            friendly_guards += 1
                    elif nb.color == opp:
                        if nb.rank >= Rank.SHI:
                            enemy_threats += 2
                        elif nb.rank not in (Rank.LEI, Rank.QI):
                            enemy_threats += 1

            if has_friendly_camp:
                # 依托己方已控据点邻域拓荒：严格区分“锁口贴营翻棋”（零空营暴露）与“漏口翻棋”（50%翻敌直接送空营）
                # 注：上限严控在 < 200,000 之下，确保不压过大子向空营安全中继推进（200,000 + val*100）
                rank_boost = 15_000.0 if friendly_camp_combat_rank >= Rank.SHI else 5_000.0
                if empty_adj_camps == 0:
                    camp_expansion_bonus = 115_000.0 + rank_boost
                else:
                    camp_expansion_bonus = 80_000.0 + rank_boost - 6_000.0 * min(empty_adj_camps, 2)
            elif empty_adj_camps > 0:
                supported = (total_my_combat == 0 or friendly_guards > 0 or friendly_around_empty_camp)
                if has_safe_empty_camp:
                    camp_expansion_bonus = 40_000.0 if supported else -15_000.0
                elif not supported:
                    camp_expansion_bonus = -25_000.0

            if territory_bias < -50_000.0 and friendly_guards > 0:
                territory_bias = 10_000.0 * friendly_guards

            if friendly_guards > enemy_threats:
                safety_score = 60_000.0 + (friendly_guards - enemy_threats) * 5000.0
            elif enemy_threats > friendly_guards:
                safety_score = 500.0 - enemy_threats * 1000.0
            else:
                safety_score = 20_000.0

            # 合并 APK 开局库偏好 (纯开局阶段黄金格优先翻棋)
            total_score = safety_score + camp_expansion_bonus + territory_bias + apk_flip_bonus
            return total_score

        return 0.0

    def _order_actions(self, acts: list[Action], state: GameState,
                       ply_depth: int, tt_move: Optional[Action] = None) -> list[Action]:
        """对合法动作列表进行启发式评分与排序，并对翻棋分支做专家级候选剪枝。"""
        if len(acts) <= 1:
            return acts

        # 区分移动动作与翻棋动作
        moves: list[Action] = []
        flips: list[Action] = []
        for a in acts:
            if a.kind == "move":
                moves.append(a)
            else:
                flips.append(a)

        # 翻棋候选剪枝 (暗棋经典优化：大量暗子时保留局部安全度与据点价值最高的前 K 个翻棋格)
        # 性能备注：内层翻棋候选的几率解析期望是单局 ~50 万次 evaluate_expert 的
        # 来源。2026-09-13 曾试验内层收紧（2/3 得 58s/局、3/5 得 70s/局），
        # 但 2/3 会使深度 3 下用户复盘验证的战术场景（test_camp_tactics_fix
        # 第 19 手）决策翻转，3/5 仅多 4% 且引入行为差异面，均予回退。
        # 教师决策质量优先于延迟；大幅降耗需走 C++ 移植（见 CHANGELOG 第七节）。
        if len(flips) > 5:
            flips.sort(key=lambda a: self._score_action(a, state, ply_depth, tt_move), reverse=True)
            max_flips = 3 if moves else 8
            flips = flips[:max_flips]

        filtered_acts = moves + flips
        return sorted(filtered_acts,
                      key=lambda a: self._score_action(a, state, ply_depth, tt_move),
                      reverse=True)

    # ------------------------------------------------------------- 静态搜索 (QSearch)

    def _qsearch(self, state: GameState, alpha: float, beta: float,
                 depth_left: int = DEFAULT_QSEARCH_DEPTH, qply: int = 0) -> float:
        """静态搜索 (Quiescence Search)：专用于在叶子节点解决吃子与战术震荡。

        对齐原版 APK 0x5a678 + 0x591d8，并叠加 P1.C 增强：
        1. 生成吃子/吃旗动作（Captures Only）。**P1.C 例外**：在 QSearch 前两层（qply <= 1）
           对营外受直接致命威胁的高危大子或刚交火中小子，额外生成"退入空行营避险"的静步候选；
        2. Delta Pruning 剪枝加速。局部 delta 只作用于"有被吃目标"的走法，避险静步不受它影响；
           全局 big_delta 上界仍成立 —— 避险的收益不超过被救子力自身价值；
        3. 延伸至更深交火线（默认 16 ply），彻底消除地平线反杀盲区；
        4. **终止性**由 `depth_left <= 0` 与 `qply <= 1` 避险门控共同保证，杜绝深层静步组合爆炸。
        """
        # 切片 2：整棵静态搜索子树交给 C++（一次序列化，零每节点桥接开销）。
        # C++ 侧不实现 QTT（纯缓存，不改变返回值），故 qnodes 会比 Python 路径高。
        if self.use_cpp_qsearch and qply == 0:
            if self._cpp_qs is None:
                try:
                    self._cpp_qs = make_cpp_qsearch(self.w, self.qsearch_depth)
                except Exception:  # noqa: BLE001
                    self.use_cpp_qsearch = False
                    self._cpp_qs = None
            if self._cpp_qs is not None:
                val, qn = qsearch_auto(state, alpha, beta, depth_left,
                                       cpp_qs=self._cpp_qs)
                if val is not None:
                    self.stats.qnodes += qn
                    return val
                self.use_cpp_qsearch = False  # C++ 失败即永久退回 Python

        self.stats.qnodes += 1

        # 终局检查
        if state.is_terminal():
            if state.winner == -1:
                return 0.0
            win = WIN_SCORE - state.ply
            return win if state.winner == state.turn else -win

        tb_sc = probe_endgame_tb_state(state)
        if tb_sc is not None:
            return tb_sc

        # QSearch 置换表查询（与主表分离，理由见 __init__ 注释）。
        # 命中即省下一次 evaluate_expert（104.7us）与整棵吃子子树。
        orig_alpha = alpha
        zkey: Optional[int] = None
        allow_retreat = (qply <= 1)
        if self.use_qtt:
            zkey = compute_zobrist(state)
            zkey ^= ((state.quiet * 0x9E3779B97F4A7C15)
                     ^ (state.ply * 0xBF58476D1CE4E5B9)
                     ^ (0xD1B54A32D192ED03 if allow_retreat else 0)) & 0xFFFFFFFFFFFFFFFF
            tt_val, _ = self.qtt.lookup(zkey, depth_left, alpha, beta)
            if tt_val is not None:
                return tt_val

        # Stand-Pat 评估剪枝
        stand_pat = self._eval(state, state.turn)
        if stand_pat >= beta:
            if zkey is not None:
                self.qtt.store(zkey, depth_left, beta, FLAG_LOWER_BOUND)
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        if depth_left <= 0:
            # 静态近似值：既非上界也非下界，**不入表**（入了会污染真实分数）
            return stand_pat

        # Delta Pruning (大 Delta 剪枝；杀棋窗口或 <=5 机动子纯明残局禁剪，严防漏掉一步拔旗或吃子入逆推库必杀)
        rem_hid_qs = state.remaining_hidden_count()
        mob_cnt_qs = (
            sum(1 for pc in state.board.values() if pc.revealed and pc.rank not in (Rank.LEI, Rank.QI))
            if rem_hid_qs == 0
            else 99
        )
        tb_endgame_zone = (rem_hid_qs == 0 and mob_cnt_qs <= 5)
        mate_alpha = (alpha >= WIN_SCORE * 0.5)
        max_piece_val = max(self.w.piece.values()) if (self.w and self.w.piece) else 100.0
        big_delta = max_piece_val + 200.0
        if not tb_endgame_zone and not mate_alpha and stand_pat + big_delta < alpha:
            if zkey is not None:
                self.qtt.store(zkey, depth_left, alpha, FLAG_UPPER_BOUND)
            return alpha

        # 生成吃子动作（吃敌方明子或吃旗）与高危大子进营避难动作 (P1.C 增强)
        acts = state.legal_actions()
        tactical_moves: list[Action] = []
        my = state.my_color()

        for a in acts:
            if a.kind != "move":
                continue
            target = state.board.get(a.to)
            # 吃明子 (包含吃旗)
            if target is not None and target.revealed and target.color != my:
                tactical_moves.append(a)
            elif allow_retreat and is_camp(a.to) and not is_camp(a.frm):
                # P1.C 增强：仅在 QSearch 前两层（qply <= 1）允许受直接致命威胁的高危大子或刚交火中小子退入空营避险
                mover = state.board.get(a.frm)
                if (mover is not None and mover.revealed
                        and mover.rank not in (Rank.LEI, Rank.QI)
                        and (mover.rank >= Rank.SHI or mover.rank == Rank.ZHA or state.quiet <= 1)):
                    is_threatened = any(
                        (e := state.board.get(np)) is not None and e.revealed and e.color != my
                        and e.rank not in (Rank.QI, Rank.LEI)
                        and battle(e.rank, mover.rank) in ("attacker_wins", "both_die")
                        for np in iter_direct_attack_targets(state.board, a.frm)
                    )
                    if is_threatened:
                        tactical_moves.append(a)

        if not tactical_moves:
            if zkey is not None:
                # stand_pat < beta 已在上面保证；高于原 alpha ⇒ 精确值，否则 fail-low 上界
                flag = FLAG_EXACT if stand_pat > orig_alpha else FLAG_UPPER_BOUND
                self.qtt.store(zkey, depth_left, stand_pat, flag)
            return stand_pat

        # MVV-LVA 排序
        tactical_moves.sort(key=lambda a: self._score_action(a, state, 0, None), reverse=True)

        delta_pruned = False
        for a in tactical_moves:
            # 局部 Delta 剪枝 (纯明 <=5 机动子残局禁剪以防漏检 3v2->2v1 / 排雷入表必杀)
            target = state.board.get(a.to)
            if not tb_endgame_zone and target is not None and target.rank != Rank.QI:
                victim_val = self.w.piece.get(target.rank, 30.0)
                if stand_pat + victim_val + 75.0 < alpha:
                    delta_pruned = True
                    continue

            child = state.apply(a)
            score = -self._qsearch(child, -beta, -alpha, depth_left - 1, qply + 1)
            if score >= beta:
                if zkey is not None:
                    self.qtt.store(zkey, depth_left, beta, FLAG_LOWER_BOUND)
                return beta
            if score > alpha:
                alpha = score

        if zkey is not None and not delta_pruned:
            flag = FLAG_EXACT if alpha > orig_alpha else FLAG_UPPER_BOUND
            self.qtt.store(zkey, depth_left, alpha, flag)
        return alpha

    # ------------------------------------------------------------- 翻棋几率节点 (Chance Node / Star1)

    def _evaluate_chance_flip(self, state: GameState, flip_act: Action,
                             depth: int, ply_depth: int, alpha: float, beta: float,
                             path_history: set[int]) -> float:
        """对翻棋动作进行几率节点 (Chance Node) 期望计算与 Star1 剪枝。"""
        self.stats.chance_nodes += 1

        pos = flip_act.frm

        if self.use_cpp_search:
            cs = self._cpp_search_engine()
            if cs is not None:
                try:
                    val = cs.chance_flip_blob(encode_state_blob(state),
                                              pos[0] * 5 + pos[1], depth,
                                              ply_depth, alpha, beta)
                    self._sync_cpp_search_stats()
                    return val
                except Exception:  # noqa: BLE001
                    self.use_cpp_search = False
        rem = state.remaining_types()
        total_hidden = sum(rem.values())
        if total_hidden <= 0:
            # 无暗子构成，安全回退
            child = state.apply(flip_act)
            return -self._negamax(child, depth - 1, ply_depth + 1, -beta, -alpha, path_history)

        # 几率前沿截断判断 (P1.A 增强):
        # 1. depth <= 1 或 ply_depth >= 2: 无足够搜索预算，直接由公共状态求精确解析期望；
        # 2. ply_depth == 1 (根节点的下一回合):
        #    - 若处于战术交火区且 depth >= 3: 允许受限 Star1 展开 (Top-3 概率身份以 depth - 2 递归，其余长尾做静态估值)；
        #    - 其余远离战场的翻棋保持极速解析期望，彻底杜绝深层 (24)^d 指数爆炸。
        def _is_tactical_flip_zone(flip_p: tuple[int, int]) -> bool:
            for np_ in NEIGHBORS[flip_p]:
                if is_camp(np_):
                    return True
                nb = state.board.get(np_)
                if nb is not None and nb.revealed and nb.rank not in (Rank.LEI, Rank.QI):
                    return True
            return False

        in_tactical = _is_tactical_flip_zone(pos)
        allow_restricted_star1 = (ply_depth == 1 and depth >= 3 and in_tactical)

        flip_qdepth = min(1 if (ply_depth >= 2 or (ply_depth >= 1 and depth <= 1)) else 2,
                          self.qsearch_depth)
        rail_attack_link = False
        if is_rail(pos):
            r0, c0 = pos
            for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                cr, cc = r0, c0
                while True:
                    nr, nc = cr + dr, cc + dc
                    nxt_sq = (nr, nc)
                    if not (0 <= nr < 12 and 0 <= nc < 5) or not is_rail(nxt_sq):
                        break
                    from .rules import CROSS_BLOCKED
                    if frozenset(((cr, cc), nxt_sq)) in CROSS_BLOCKED:
                        break
                    hit_pc = state.board.get(nxt_sq)
                    if hit_pc is not None:
                        if hit_pc.revealed:
                            rail_attack_link = True
                        break
                    cr, cc = nr, nc

        local_needs_qs = (not state.first_flip_done) or in_tactical or rail_attack_link
        ambient_qdelta = 0.0
        quiet_1ply_delta = 0.0
        need_ply2_quiet = (ply_depth == 1 and depth >= 2)
        if state.first_flip_done and (flip_qdepth > 0 or need_ply2_quiet):
            null_b = GameState(
                board=dict(state.board), dead=state.dead, seat_color=dict(state.seat_color),
                turn=1 - state.turn, first_flip_done=state.first_flip_done,
                ply=state.ply + 1, winner=state.winner, win_reason=state.win_reason,
                cfg=state.cfg, quiet=state.quiet + 1,
            )
            base_opp = self._eval(null_b, null_b.turn)
            if flip_qdepth > 0:
                qs_opp = self._qsearch(null_b, -WIN_SCORE, WIN_SCORE, flip_qdepth)
                if qs_opp > base_opp:
                    ambient_qdelta = qs_opp - base_opp
            if need_ply2_quiet:
                sub_qd = (flip_qdepth - 1) if flip_qdepth > 1 else 1
                null_my = null_b.my_color()
                null_opp = other(null_my) if null_my is not None else None
                best_qm = base_opp
                for na in null_b.legal_actions():
                    if na.kind != "move" or na.to in null_b.board:
                        continue
                    if is_camp(na.frm) and is_camp(na.to):
                        continue
                    mv = null_b.board.get(na.frm)
                    if mv is None:
                        continue
                    keep = is_camp(na.to)
                    if (not keep and not is_camp(na.frm)
                            and (mv.rank >= Rank.SHI or mv.rank == Rank.ZHA)):
                        if any(is_camp(c2) and c2 not in null_b.board for c2 in NEIGHBORS[na.to]):
                            keep = True
                    if not keep and mv.rank == Rank.GONG and null_opp is not None:
                        if any(
                            (ep := null_b.board.get(nb)) is not None and ep.revealed
                            and ep.color == null_opp and ep.rank in (Rank.LEI, Rank.QI)
                            for nb in NEIGHBORS[na.to]
                        ):
                            keep = True
                    if not keep and is_camp(na.frm) and null_my is not None:
                        if any(
                            (fp := null_b.board.get(nb)) is not None and fp.revealed
                            and fp.color == null_my and fp.rank in (Rank.SI, Rank.JUN)
                            for nb in NEIGHBORS[na.frm]
                        ):
                            keep = True
                    if not keep:
                        continue
                    qchild = null_b.apply(na)
                    qv = -self._qsearch(qchild, -WIN_SCORE, -best_qm, sub_qd)
                    if qv > best_qm:
                        best_qm = qv
                if best_qm > base_opp:
                    quiet_1ply_delta = best_qm - base_opp

        def _child_quiescent_val(ch: GameState) -> float:
            if ch.is_terminal():
                if ch.winner == -1:
                    return 0.0
                win = WIN_SCORE - ch.ply
                return win if ch.winner == ch.turn else -win
            if flip_qdepth > 0:
                if local_needs_qs:
                    q_val = self._qsearch(ch, -WIN_SCORE, WIN_SCORE, flip_qdepth)
                    if quiet_1ply_delta > 0.0:
                        s_val = self._eval(ch, ch.turn)
                        return max(q_val, s_val + quiet_1ply_delta)
                    return q_val
                s_val = self._eval(ch, ch.turn)
                best_d = max(ambient_qdelta, quiet_1ply_delta)
                if s_val + best_d >= WIN_SCORE * 0.5:
                    return self._qsearch(ch, -WIN_SCORE, WIN_SCORE, flip_qdepth)
                return s_val + best_d
            return self._eval(ch, ch.turn)

        if (depth <= 1 or ply_depth >= 1) and not allow_restricted_star1:
            expected = 0.0
            for (clr, rk), cnt in rem.items():
                prob = cnt / total_hidden
                b = dict(state.board)
                b[pos] = Piece(clr, rk, revealed=True)
                sc = dict(state.seat_color)
                ffd = state.first_flip_done
                if not ffd:
                    sc[state.turn] = clr
                    sc[1 - state.turn] = other(clr)
                    ffd = True
                child = GameState(
                    board=b, dead=state.dead, seat_color=sc, turn=1 - state.turn,
                    first_flip_done=ffd, ply=state.ply + 1, winner=state.winner,
                    win_reason=state.win_reason, cfg=state.cfg, quiet=state.quiet + 1
                )
                # 检查翻开暗子后是否触发终局（如无暗子且对手无棋可走困毙）
                if not child.hidden_positions() and not child._has_any_move():
                    child.winner, child.win_reason = state.turn, "immobilized"

                child_val = _child_quiescent_val(child)
                expected += prob * (-child_val)
            return expected

        # 构建概率分布 [((color, rank), prob)]
        outcomes: list[tuple[str, Rank, float]] = []
        for (clr, rk), cnt in rem.items():
            prob = cnt / total_hidden
            outcomes.append((clr, rk, prob))

        # 按概率降序排序以提升 Star1 剪枝效率
        outcomes.sort(key=lambda item: item[2], reverse=True)

        expected_value = 0.0
        remaining_prob = 1.0

        # Star1 战术边界：残局（暗子<=6）可能一步触发拔旗/困毙终局，放宽至 WIN_SCORE；
        # 开中局按当前权重最大子力自适应定界（兼容百元分制与 APK 2560 等比尺度）。
        max_pv = max(self.w.piece.values()) if (self.w and self.w.piece) else 135.0
        v_bound = float(WIN_SCORE) if total_hidden <= 6 else max(600.0, max_pv * 8.0)
        v_max = v_bound
        v_min = -v_bound

        max_search_outcomes = 3 if allow_restricted_star1 else len(outcomes)
        root_full_slots = 8
        # 仅在 depth == 3 时紧邻空行营的翻棋禁用分层（此时 d-2=1 会只算对手 ply-1 进营、漏算己方 ply-2 进营，
        # 产生 -6 分偶数层单边截断误差；depth >= 4 时 d-2>=2 已同时覆盖双方进营回合，无单边偏差）
        has_adj_empty_camp = any(
            is_camp(np_) and np_ not in state.board for np_ in NEIGHBORS[pos]
        )
        stratify_root_star1 = (
            not allow_restricted_star1 and ply_depth == 0 and depth >= 3
            and not (depth == 3 and has_adj_empty_camp)
            and len(outcomes) > root_full_slots
        )
        sub_depth = (depth - 2) if allow_restricted_star1 else (depth - 1)

        # 受限展开 / 根层分层展开的**搜索子集**（与 C++ expert_search.cpp 逐项一致）
        search_slots: Optional[set[int]] = None
        outcome_depths: Optional[list[int]] = None
        if allow_restricted_star1 or stratify_root_star1:
            ranked = sorted(
                range(len(outcomes)),
                key=lambda i: (-_STAR1_IMPORTANCE[outcomes[i][1]],
                               -outcomes[i][2],
                               0 if outcomes[i][0] == "r" else 1,
                               _STAR1_KIND_INDEX[outcomes[i][1]]))
            if allow_restricted_star1:
                search_slots = set(ranked[:max_search_outcomes])
            else:
                outcome_depths = [depth - 2] * len(outcomes)
                for r_idx in ranked[:root_full_slots]:
                    outcome_depths[r_idx] = depth - 1

        for idx, (clr, rk, prob) in enumerate(outcomes):
            # Star1 几率剪枝检查
            # 1. Fail-Low 截断: 即使后续全取最好也无法达到 alpha
            if expected_value + remaining_prob * v_max <= alpha:
                self.stats.star1_cutoffs += 1
                return alpha

            # 2. Fail-High 截断: 即使后续全取最差也必定超过 beta
            if expected_value + remaining_prob * v_min >= beta:
                self.stats.star1_cutoffs += 1
                return beta

            # 实例化一个翻出 (clr, rk) 的具体状态
            b = dict(state.board)
            b[pos] = Piece(clr, rk, revealed=True)
            sc = dict(state.seat_color)
            ffd = state.first_flip_done
            if not ffd:
                sc[state.turn] = clr
                sc[1 - state.turn] = other(clr)
                ffd = True

            child = GameState(
                board=b,
                dead=state.dead,
                seat_color=sc,
                turn=1 - state.turn,
                first_flip_done=ffd,
                ply=state.ply + 1,
                winner=state.winner,
                win_reason=state.win_reason,
                cfg=state.cfg,
                quiet=state.quiet + 1
            )
            # 检查翻开暗子后是否触发终局
            if not child.hidden_positions() and not child._has_any_move():
                child.winner, child.win_reason = state.turn, "immobilized"

            # 递归搜索子节点或长尾静态吃子结算估值
            if search_slots is None or idx in search_slots:
                cur_sub_d = outcome_depths[idx] if outcome_depths is not None else sub_depth
                v = -self._negamax(child, cur_sub_d, ply_depth + 1, -WIN_SCORE, WIN_SCORE, path_history)
            else:
                v = -_child_quiescent_val(child)

            expected_value += prob * v
            remaining_prob -= prob

        return expected_value

    # ------------------------------------------------------------- 核心 Negamax 搜索

    def _negamax(self, state: GameState, depth: int, ply_depth: int,
                 alpha: float, beta: float,
                 path_history: list[tuple[int, int, bool]] | set[int]) -> float:
        """带置换表、静态搜索、杀手/历史启发与 Star1 几率剪枝的 Negamax 搜索。

        切片 3：`use_cpp_search` 时整棵子树交由 C++（Python 只保留根循环）。
        """
        if isinstance(path_history, set):
            path_history = [(int(k), -1, False) for k in path_history]
        if self.use_cpp_search:
            cs = self._cpp_search_engine()
            if cs is not None:
                try:
                    val = cs.negamax_blob(encode_state_blob(state), depth,
                                          ply_depth, alpha, beta)
                    self._sync_cpp_search_stats()
                    return val
                except Exception:  # noqa: BLE001
                    self.use_cpp_search = False

        self.stats.nodes += 1

        # 超时检查 (每 512 节点检查一次系统时间)
        if (self.stats.nodes & 511) == 0:
            if time.perf_counter() >= self.deadline:
                self.stopped = True
                return alpha

        # 1. 终局判断
        if state.is_terminal():
            if state.winner == -1:
                return 0.0
            win = WIN_SCORE - state.ply
            return win if state.winner == state.turn else -win

        # 2. 叶子节点转入静态搜索 (QSearch)
        # P3 性能（审查 P5）：原实现在 depth<=0 判定**之前**无条件算 Zobrist，
        # 而叶子节点既不需要重复检测也不需要置换表，等于每个叶子白算一次
        # （compute_zobrist 内部遍历全盘 + 剩余子力池指纹）。
        if depth <= 0:
            return self._qsearch(state, alpha, beta, self.qsearch_depth)

        # 3. 树内重复局面与长捉判负检测 (Repetition & Perpetual Chase Detection)
        zobrist_key = compute_zobrist(state)
        for idx in range(len(path_history) - 1, -1, -1):
            if path_history[idx][0] == zobrist_key:
                if getattr(state.cfg, "perpetual_chase_loss", True) and (len(path_history) - idx) >= 4:
                    chase0, chase1 = True, True
                    cnt0, cnt1 = 0, 0
                    for _k, s_seat, s_ch in path_history[idx:]:
                        if s_seat == 0:
                            cnt0 += 1
                            if not s_ch:
                                chase0 = False
                        else:
                            cnt1 += 1
                            if not s_ch:
                                chase1 = False
                    u0 = (cnt0 > 0 and chase0) and not (cnt1 > 0 and chase1)
                    u1 = (cnt1 > 0 and chase1) and not (cnt0 > 0 and chase0)
                    if u0:
                        win = WIN_SCORE - state.ply
                        return win if state.turn == 1 else -win
                    if u1:
                        win = WIN_SCORE - state.ply
                        return win if state.turn == 0 else -win
                return 0.0

        tb_sc = probe_endgame_tb_state(state)
        if tb_sc is not None:
            return tb_sc

        # 4. 置换表查询 (TT Lookup)
        orig_alpha = alpha
        tt_val, tt_move = self.tt.lookup(zobrist_key, depth, alpha, beta)
        if tt_val is not None and ply_depth > 0:
            return tt_val

        acts = state.legal_actions()
        if not acts:
            # 无子可动，判负
            return -(WIN_SCORE - state.ply)

        # 5. 走法排序 (Move Ordering)
        ordered_acts = self._order_actions(acts, state, ply_depth, tt_move)

        best_score = -math.inf
        best_act = ordered_acts[0]
        flag = FLAG_UPPER_BOUND

        for i, a in enumerate(ordered_acts):
            if self.stopped:
                break

            if a.kind == "flip":
                if ply_depth < len(self._prev_move_stack):
                    self._prev_move_stack[ply_depth] = None
                path_history.append((zobrist_key, state.turn, False))
                score = self._evaluate_chance_flip(state, a, depth, ply_depth, alpha, beta, path_history)
                path_history.pop()
            else:
                mover_pc = state.board.get(a.frm)
                dst_pc = state.board.get(a.to)
                rem_hid = state.remaining_hidden_count()
                tac_ext = (
                    1
                    if (
                        self._active_lmr
                        and depth == 1
                        and ply_depth <= 4
                        and dst_pc is not None
                        and (
                            rem_hid == 0
                            or (mover_pc is not None and mover_pc.rank == Rank.GONG and dst_pc.rank == Rank.LEI)
                        )
                    )
                    else 0
                )
                next_d = depth - 1 + tac_ext
                is_cm_hit = False
                if self._active_lmr and ply_depth > 0 and ply_depth - 1 < len(self._prev_move_stack):
                    pm = self._prev_move_stack[ply_depth - 1]
                    if pm is not None and pm.kind == "move":
                        is_cm_hit = (self.countermoves.get((pm.frm, pm.to)) == a)
                if ply_depth < len(self._prev_move_stack):
                    self._prev_move_stack[ply_depth] = a
                child = state.apply(a)
                is_chase_step = (
                    bool(getattr(state.cfg, "perpetual_chase_loss", True))
                    and dst_pc is None
                    and is_strict_chase_action(state, a, child)
                )
                path_history.append((zobrist_key, state.turn, is_chase_step))
                if i == 0:
                    # 主变例走法 (PV move): 全窗口搜索
                    score = -self._negamax(child, next_d, ply_depth + 1, -beta, -alpha, path_history)
                else:
                    h_sc = self.history.get((a.frm, a.to), 0)
                    is_lmr_quiet = (
                        self._active_lmr
                        and depth >= 3
                        and i >= 5
                        and not is_cm_hit
                        and dst_pc is None
                        and not is_camp(a.frm)
                        and not is_camp(a.to)
                        and not is_hq(a.to)
                        and mover_pc is not None
                        and mover_pc.rank != Rank.GONG
                    )
                    if is_lmr_quiet:
                        self.stats.lmr_reductions += 1
                        red = 2 if (depth >= 5 and i >= 10 and h_sc == 0) else 1
                        red_d = max(1, depth - 1 - red)
                        score = -self._negamax(child, red_d, ply_depth + 1, -alpha - 0.05, -alpha, path_history)
                        if score > alpha and not self.stopped:
                            self.stats.lmr_researches += 1
                            score = -self._negamax(child, next_d, ply_depth + 1, -beta, -alpha, path_history)
                    else:
                        # 非主变例走法 (Non-PV moves): 采用零窗口探测 (Null Window Search) 快速验证截断
                        score = -self._negamax(child, next_d, ply_depth + 1, -alpha - 0.05, -alpha, path_history)
                        if alpha < score < beta and not self.stopped:
                            # 探测击穿 (Fail-High): 该走法好于预期，触发全窗口重新搜索
                            self.stats.pvs_researches += 1
                            score = -self._negamax(child, next_d, ply_depth + 1, -beta, -alpha, path_history)
                path_history.pop()

            if self.stopped:
                break

            if score > best_score:
                best_score = score
                best_act = a

            if score > alpha:
                alpha = score
                flag = FLAG_EXACT

            if alpha >= beta:
                # Alpha-Beta 剪枝 (Cut-node)
                flag = FLAG_LOWER_BOUND

                # 更新杀手着法与历史启发 (仅对确定性移动有效)
                if a.kind == "move":
                    if ply_depth < len(self.killers):
                        if a not in self.killers[ply_depth]:
                            self.killers[ply_depth].insert(0, a)
                            if len(self.killers[ply_depth]) > MAX_KILLERS:
                                self.killers[ply_depth].pop()

                    h_key = (a.frm, a.to)
                    self.history[h_key] = min(self.history.get(h_key, 0) + depth * depth, MAX_HISTORY)
                    if self._active_lmr and ply_depth > 0 and ply_depth - 1 < len(self._prev_move_stack):
                        pm = self._prev_move_stack[ply_depth - 1]
                        if pm is not None and pm.kind == "move":
                            self.countermoves[(pm.frm, pm.to)] = a

                break

        # 6. 存入置换表 (TT Store)
        if not self.stopped:
            self.tt.store(zobrist_key, depth, best_score, flag, best_act)

        return best_score

    # ------------------------------------------------------------- 迭代加深与根决策 (IDS)

    def search(self, state: GameState, max_depth: int = 3,
               time_limit_ms: int = 0, avoid: Optional[set] = None,
               qsearch_depth: Optional[int] = None,
               as_evaluator: bool = False,
               exact_root_scores: bool = False
               ) -> tuple[Optional[Action], float, SearchStats]:
        """迭代加深搜索 (Iterative Deepening Search)。

        参数:
            state: 当前游戏局面
            max_depth: 最大搜索深度 (ply)
            time_limit_ms: 限时 (毫秒)，0 为不限时纯按深度
            avoid: 根节点需回避的可观察局面键集合 (防送循环)
            qsearch_depth: 自定义静态搜索深度上限 (None 则采用 self.qsearch_depth)
            as_evaluator: 估值器模式。作为子节点估值 oracle 调用时必须为 True：
                跳过"唯一合法走法直接返回 0 分"的决策捷径，返回该强制走法
                的真实搜索分（否则定化子局的必胜/必败线会被误估为 0）。
            exact_root_stats: 根节点每个动作都用**全窗口**搜索，得到可互相比较的
                精确分（C3 修复）。默认 False（PVS 收窄窗口，score 可能是上界，
                见 stats.root_scores_bounded）。需要 top-N 候选或做蒸馏教师
                软分布时必须设为 True，否则 fail-low 动作的上界会被误当精确分。

        返回:
            (best_action, score, stats)。**time_limit_ms > 0 时应先查 `stats.degraded`**：
            为 True 表示预算不足（根循环在层内被打断，或首层未完成），返回的
            (best_action, score) 是**最后一次有产出的层**的部分最优——它是真实值的
            有效下界估计，但该层的候选集合可能是**截断**的，即
            `stats.root_scores` 可能不覆盖全部合法动作（排序仍有效）。
            超时兜底时 score 为 0.0；**永不返回 ±inf**（C2 修复）。
        """
        self.stats = SearchStats()
        self.stopped = False
        self._active_lmr = (time_limit_ms > 0) if self.use_lmr is None else bool(self.use_lmr)
        self._root_lmr_reductions = 0
        self._root_lmr_researches = 0
        start_time = time.perf_counter()

        old_qdepth = self.qsearch_depth
        if qsearch_depth is not None:
            self.qsearch_depth = qsearch_depth

        # 切片 3：C++ 子树每轮搜索重置统计与停止位（置换表跨轮保留，与 Python 一致）
        cs = None
        if self.use_cpp_search:
            try:
                cs = self._cpp_search_engine()
                if cs is not None:
                    cs.reset_stats()
                    cs.stopped = False
                    cs.qsearch_depth = self.qsearch_depth
                    if hasattr(cs, "use_lmr"):
                        cs.use_lmr = bool(self._active_lmr)
                    if hasattr(cs, "perpetual_chase_loss"):
                        cs.perpetual_chase_loss = bool(getattr(state.cfg, "perpetual_chase_loss", True))
            except Exception:  # noqa: BLE001
                self.use_cpp_search = False
                cs = None

        try:
            if time_limit_ms > 0:
                self.deadline = start_time + (time_limit_ms / 1000.0)
            else:
                self.deadline = float("inf")

            if cs is not None:
                try:
                    # C++ 用自己的单调钟；这里给的是"从现在起"的预算，与 self.deadline 同刻
                    cs.set_deadline_ms(float(time_limit_ms or 0))
                    if hasattr(cs, "set_root_blob"):
                        cs.set_root_blob(encode_state_blob(state))
                except Exception:  # noqa: BLE001
                    self.use_cpp_search = False
                    cs = None

            acts = state.legal_actions()
            if not acts or state.is_terminal():
                return None, 0.0, self.stats
            if len(acts) == 1 and not as_evaluator:
                return acts[0], 0.0, self.stats

            best_action: Optional[Action] = None
            best_score: float = -math.inf
            ordered_acts: list[Action] = list(acts)   # 兜底路径的可用引用

            root_zobrist = compute_zobrist(state)
            path_history: list[tuple[int, int, bool]] = []

            # 战术确定性优先准则 (用户核心原则：杜绝盲目翻暗棋赌概率)
            # 仅当移动走法属于【实质性吃子/战术制胜】或【进驻空行营】时，享有 0.5 分
            # 确定性优先特权；普通静步闲走严禁压制翻开邻营暗子开拓据点的行动！
            # P3 性能（审查 P5）：原本定义在动作循环体内，每动作每深度重建一次闭包。
            def _min_empty_camp_steps(sq: tuple[int, int]) -> int:
                for n1 in NEIGHBORS[sq]:
                    if is_camp(n1) and n1 not in state.board:
                        return 1
                for n1 in NEIGHBORS[sq]:
                    if n1 not in state.board and not is_camp(n1):
                        for n2 in NEIGHBORS[n1]:
                            if is_camp(n2) and n2 not in state.board:
                                return 2
                return 99

            def _is_tactical(act: Action) -> bool:
                if act.kind != "move":
                    return False
                tgt = state.board.get(act.to)
                if tgt is not None and tgt.revealed:
                    if is_unfavorable_bomb_trade(state, act):
                        return False
                    return True
                if not is_camp(act.frm) and is_camp(act.to):
                    return True
                mover = state.board.get(act.frm)
                if (mover is not None and mover.revealed and mover.rank >= Rank.SHI
                        and not is_camp(act.frm) and act.to is not None
                        and _min_empty_camp_steps(act.to) < _min_empty_camp_steps(act.frm)):
                    my_c = state.my_color()
                    opp_c = other(my_c) if my_c else None
                    is_safe_sq = True
                    if opp_c is not None:
                        for np_ in iter_direct_attack_targets(state.board, act.to):
                            e = state.board.get(np_)
                            if (e is not None and e.revealed and e.color == opp_c
                                    and e.rank not in (Rank.LEI, Rank.QI)
                                    and battle(e.rank, mover.rank) in (ATTACKER_WINS, BOTH_DIE)):
                                is_safe_sq = False
                                break
                    if is_safe_sq:
                        return True
                return False

            # 每层实测耗时（毫秒），用于外推下一层是否超预算
            depth_ms: list[float] = []

            for d in range(1, max_depth + 1):
                if self.stopped or (time_limit_ms > 0 and time.perf_counter() >= self.deadline):
                    break
                d_start = time.perf_counter()

                # 根节点搜索
                zobrist_key = compute_zobrist(state)
                _, tt_move = self.tt.lookup(zobrist_key, d, -math.inf, math.inf)
                ordered_acts = self._order_actions(acts, state, 0, tt_move or best_action)

                current_d_best_act = ordered_acts[0]
                current_d_best_score = -math.inf
                alpha = -math.inf
                beta = math.inf
                d_scores: list[tuple[Action, float]] = []
                d_bounded: list[bool] = []
                # C13：本层是否在动作循环内被时限打断（区别于"本层完整跑完"）。
                interrupted = False

                a_idx = -1
                for a in ordered_acts:
                    a_idx += 1
                    if self.stopped or (time_limit_ms > 0 and time.perf_counter() >= self.deadline):
                        interrupted = True
                        break

                    root_move_adj = 0.0
                    root_avoid_hit = False
                    root_chase_forfeit = False
                    if a.kind == "move":
                        nxt_root = state.apply(a)
                        if avoid:
                            from .state import position_key
                            if position_key(nxt_root) in avoid:
                                rep_kind = classify_root_repetition_move(state, a, nxt_root)
                                if rep_kind == "loss_by_my_chase":
                                    root_chase_forfeit = True
                                elif rep_kind == "draw":
                                    root_avoid_hit = True
                        root_move_adj = compute_root_urgency_adjustment(state, a)
                        shuttle_pen = idle_camp_shuttle_penalty(state, a)
                        if shuttle_pen > 0.0:
                            root_move_adj -= shuttle_pen
                        if is_unfavorable_bomb_trade(state, a):
                            root_move_adj -= UNFAVORABLE_BOMB_TRADE_PENALTY

                    need_tac_bonus = (
                        a.kind == "move"
                        and current_d_best_act is not None
                        and current_d_best_act.kind == "flip"
                        and _is_tactical(a)
                    )
                    if root_chase_forfeit:
                        score = -(WIN_SCORE - (state.ply + 1))
                        bounded = False
                    elif exact_root_scores:
                        # C3 修复：多候选展示/蒸馏需要**可互相比较的精确分**。
                        # 默认路径用收窄后的 [alpha, beta) 窗口，fail-low 时返回的
                        # 只是上界；这里对每个根动作都用全窗口搜索。
                        if a.kind == "flip":
                            path_history.append((root_zobrist, state.turn, False))
                            score = self._evaluate_chance_flip(
                                state, a, d, 0, -math.inf, math.inf, path_history)
                            path_history.pop()
                        else:
                            child = nxt_root
                            r_ch = (
                                bool(getattr(state.cfg, "perpetual_chase_loss", True))
                                and a.to not in state.board
                                and is_strict_chase_action(state, a, child)
                            )
                            path_history.append((root_zobrist, state.turn, r_ch))
                            score = -self._negamax(child, d - 1, 1, -math.inf,
                                                   math.inf, path_history)
                            path_history.pop()
                        bounded = False
                    else:
                        if a.kind == "flip":
                            path_history.append((root_zobrist, state.turn, False))
                            score = self._evaluate_chance_flip(
                                state, a, d, 0, alpha, beta, path_history)
                            path_history.pop()
                            # Star1 界剪枝 fail-low 时返回 alpha（上界），必须置 bounded=True 防止伪战胜静步必杀着法
                            bounded = math.isfinite(alpha) and (score <= alpha)
                        else:
                            child = nxt_root
                            r_ch = (
                                bool(getattr(state.cfg, "perpetual_chase_loss", True))
                                and a.to not in state.board
                                and is_strict_chase_action(state, a, child)
                            )
                            s_alpha = alpha
                            if math.isfinite(s_alpha):
                                if root_move_adj > 0.0:
                                    s_alpha -= root_move_adj
                                if need_tac_bonus:
                                    s_alpha -= 0.5
                                if root_move_adj > 0.0 or need_tac_bonus:
                                    s_alpha -= 1e-4
                            mover_pc = state.board.get(a.frm)
                            is_root_lmr_quiet = (
                                self._active_lmr
                                and d >= 3
                                and a_idx >= 5
                                and math.isfinite(s_alpha)
                                and a.to not in state.board
                                and not is_camp(a.frm)
                                and not is_camp(a.to)
                                and not is_hq(a.to)
                                and mover_pc is not None
                                and mover_pc.rank != Rank.GONG
                            )
                            path_history.append((root_zobrist, state.turn, r_ch))
                            if is_root_lmr_quiet:
                                self._root_lmr_reductions += 1
                                self.stats.lmr_reductions += 1
                                score = -self._negamax(
                                    child, d - 2, 1, -s_alpha - 0.05, -s_alpha, path_history
                                )
                                if score > s_alpha and not self.stopped:
                                    self._root_lmr_researches += 1
                                    self.stats.lmr_researches += 1
                                    score = -self._negamax(
                                        child, d - 1, 1, -beta, -s_alpha, path_history
                                    )
                            else:
                                score = -self._negamax(child, d - 1, 1, -beta, -s_alpha,
                                                       path_history)
                            path_history.pop()
                            # fail-low（score <= s_alpha）时这个值只是上界，绝不得靠 -0.5 伪战胜当前最佳翻棋！
                            bounded = score <= s_alpha

                    # 避免命中 avoid 集合、无目的营间空窜、主动拿炸弹碰小子及无章法出营/路边逛街
                    if a.kind == "move":
                        if root_avoid_hit:
                            score -= 150.0
                        soft_scale = 0.0 if abs(score) >= WIN_SCORE * 0.5 else 1.0
                        score += soft_scale * root_move_adj

                    d_scores.append((a, score))
                    d_bounded.append(bounded)

                    is_better = False
                    if current_d_best_act is None:
                        is_better = True
                    elif bounded:
                        is_better = False
                    elif a.kind == "flip" and current_d_best_act.kind == "move":
                        if _is_tactical(current_d_best_act):
                            if score > current_d_best_score + 0.5:
                                is_better = True
                        else:
                            if score >= current_d_best_score:
                                is_better = True
                    elif a.kind == "move" and current_d_best_act.kind == "flip":
                        if _is_tactical(a):
                            if score >= current_d_best_score - 0.5:
                                is_better = True
                        else:
                            if score > current_d_best_score:
                                is_better = True
                    elif score > current_d_best_score:
                        is_better = True

                    if is_better:
                        current_d_best_score = score
                        current_d_best_act = a
                        if score > alpha:
                            alpha = score

                depth_ms.append((time.perf_counter() - d_start) * 1000.0)

                if self.stopped:
                    # 子搜索内部已置 stopped：整层作废（既有语义），不更新任何统计
                    break

                # C13：根循环在**层内**被时限打断 ⇒ 本层未搜完。
                # 与 self.stopped 不同，这条路径此前完全无人处理：本层被当作
                # "已完成"，于是 degraded 不置位，并以 FLAG_EXACT 写入 depth-d
                # 根节点置换表条目（实际只是下界）。
                partial_layer = interrupted
                if partial_layer:
                    # 若调用方请求全动作精确根分表（如 P2 蒸馏打标 exact_root_scores=True）且上一层 d-1 已完整搜完，
                    # 直接保留 d-1 完整精确分布退出，绝不用残缺的半层结果覆盖完整层并误标 degraded=True 丢弃样本！
                    if exact_root_scores and self.stats.root_scores:
                        break
                    self.stats.degraded = True

                if d_scores:
                    # 决策仍沿用本层的（部分）最优——这是迭代加深的既定语义：
                    # 层内首个动作是 tt_move/上一层最优，走全窗口搜索，其余动作也都会
                    # 被验证，故"部分最优"是真实值的有效**下界**估计，比退回浅一层
                    # 更接近真相。A/B 实测（`scripts/ab_search_compare.py`）证明退回
                    # 浅一层会丢信息：处女局面 d=1 的全部翻棋同分 0.0，退回即等于弃权。
                    best_action = current_d_best_act
                    best_score = current_d_best_score
                    self.stats.max_depth = d
                    bounded_by_act = {a: b for (a, _s), b in zip(d_scores, d_bounded)}
                    order = sorted(range(len(d_scores)), key=lambda i: d_scores[i][1],
                                   reverse=True)
                    sorted_roots = [d_scores[i] for i in order]
                    if best_action is not None:
                        best_tuple = next((t for t in sorted_roots if t[0] == best_action), (best_action, best_score))
                        sorted_roots = [best_tuple] + [t for t in sorted_roots if t[0] != best_action]
                    self.stats.root_scores = sorted_roots
                    self.stats.root_scores_bounded = [
                        bounded_by_act.get(a, False) for a, _s in sorted_roots]
                    # 未搜完的层只能记**下界**：未搜索的动作可能更优。绝不能标 EXACT，
                    # 否则后续对同一局面（作为子树出现）的搜索会在 TT 查询处把它当精确值
                    # 直接返回，污染真实分数与 PV。
                    if math.isfinite(best_score) and best_action is not None:
                        self.tt.store(zobrist_key, d, best_score,
                                      FLAG_LOWER_BOUND if partial_layer else FLAG_EXACT,
                                      best_action)
                    # 注意：partial_layer 时 root_scores 是**截断**的候选集合——
                    # 集合内每个分值本身有效，但不完整。消费方（GUI top-N、
                    # train_search_distill 的 softmax）应结合 stats.degraded 判断。

                if partial_layer:
                    # 本层一个动作都没搜完时 d_scores 为空：无新信息，保留上一层结果
                    # （若连一层都没有，best_action 为 None，走下方 C2 兜底）。
                    break

                # 动态时间预算早停控制（对齐原版 APK 0x5ac3a 的意图：
                # 下一深度预计会超时就安全退出，保留当前深度完整的最优决策）。
                # C1 修复：旧判据是"总耗时 > 预算 25%"，与上述语义完全不符，
                # 会把大部分预算白白浪费掉（详见 should_stop_ids 注释）。
                elapsed_now = (time.perf_counter() - start_time) * 1000.0
                if should_stop_ids(elapsed_now, float(time_limit_ms or 0),
                                   depth_ms[-1],
                                   depth_ms[-2] if len(depth_ms) > 1 else 0.0):
                    break

            # C2 修复：首层未跑完就超时时，旧实现返回 (acts[0], -inf)；
            # 该 -inf 会在 hybrid_engine 取负成 +inf 参与排序，并被
            # train_search_distill 的全量 softmax 蒸馏，直接污染教师标签。
            if best_action is None or not math.isfinite(best_score):
                self.stats.degraded = True
                fallback = best_action or ordered_acts[0] or acts[0]
                self.stats.time_elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                return fallback, 0.0, self.stats

            self.stats.time_elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return best_action, best_score, self.stats
        finally:
            self.qsearch_depth = old_qdepth
            if cs is not None and hasattr(cs, "clear_root_path"):
                cs.clear_root_path()
