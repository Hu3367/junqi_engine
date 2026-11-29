"""四大宏观大局观战略沙盒生成器（阶段：P2 / P3）。

用于系统训练神经网络涌现难以靠局部浅层子力搜索算清的四大宏观能力（100% 遵守 50 子编制守恒与纯公共态零泄漏）：
  1. `sapper_mine_fortress`（雷阵铁桶攻防）：强攻方死保唯一活工兵破雷 vs 守和方诱兑工兵锁死铁桶和棋；
  2. `bomb_draw_salvage`（劣势持炸拆梯队求拖和）：劣势双营守军利用活炸弹双捉/换掉敌军长或师长，大幅拉升 70 步守和率；
  3. `opening_tempo_flip`（开局弃无害小子抢翻占营）：开局空营竞速期不为边角无威胁排/连耗费两步先手，优先邻营辐射翻棋；
  4. `saturated_camp_cross_flip`（己方满营跨界拓荒）：己方半场行营饱和稳固后，主动跨过河界向敌方空营邻域翻棋施压。
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import RuleConfig
from .encoder import ACTION_SPACE_SIZE, NUM_CHANNELS_V6, action_to_index, encode_state_np
from .eval_expert import iter_direct_attack_targets
from .micro_sandbox import make_conserved_state
from .p2_dual_distill import scrub_public_state
from .rules import CAMPS, HQS, NEIGHBORS, PLAY_POSITIONS, Rank, battle, is_camp, is_rail, other
from .state import Action, GameState, Piece, deal

TOP_CAMPS = ((2, 1), (2, 3), (3, 2), (4, 1), (4, 3))
BOT_CAMPS = ((7, 1), (7, 3), (8, 2), (9, 1), (9, 3))


def _random_flip_sides(rng: random.Random) -> Tuple[str, str, Dict[int, str]]:
    if rng.random() < 0.5:
        return "r", "b", {0: "r", 1: "b"}
    return "b", "r", {0: "b", 1: "r"}


def gen_sapper_mine_fortress_pair(
    rng: random.Random,
    cfg: Optional[RuleConfig] = None,
) -> List[Tuple[GameState, List[Action], List[Action], np.ndarray, str]]:
    """生成『强攻雷阵唯一活工兵保命 vs 守方诱兑工兵锁和』对比样本组（含兑子后铁桶死和态 WDL 锚点）。"""
    cfg = cfg or RuleConfig()
    atk_c, def_c, sc = _random_flip_sides(rng)
    atk_seat = 0 if sc[0] == atk_c else 1
    def_seat = 1 - atk_seat

    # 随机选择上方或下方作为守方铁桶阵大本营
    def_top = rng.random() < 0.5
    if def_top:
        def_hq, def_other_hq = ((0, 1), (0, 3)) if rng.random() < 0.5 else ((0, 3), (0, 1))
        atk_hq = (11, 1) if rng.random() < 0.5 else (11, 3)
        mine_candidates = [(1, 1), (1, 3), (0, 0), (0, 2), (0, 4), (1, 2), (2, 4), (2, 0)]
        def_camps = TOP_CAMPS
        atk_camps = BOT_CAMPS
        rail_col = 0 if rng.random() < 0.5 else 4
        def_sap_row = rng.choice((2, 3, 4))
        atk_sap_row = rng.choice((7, 8, 9))
    else:
        def_hq, def_other_hq = ((11, 1), (11, 3)) if rng.random() < 0.5 else ((11, 3), (11, 1))
        atk_hq = (0, 1) if rng.random() < 0.5 else (0, 3)
        mine_candidates = [(10, 1), (10, 3), (11, 0), (11, 2), (11, 4), (10, 2), (9, 4), (9, 0)]
        def_camps = BOT_CAMPS
        atk_camps = TOP_CAMPS
        rail_col = 0 if rng.random() < 0.5 else 4
        def_sap_row = rng.choice((7, 8, 9))
        atk_sap_row = rng.choice((2, 3, 4))

    board: Dict[Tuple[int, int], Piece] = {
        def_hq: Piece(def_c, Rank.QI, True),
        atk_hq: Piece(atk_c, Rank.QI, True),
    }
    # 布置守方 2~3 颗护旗明雷（确保中间 rail_col 畅通供双方工兵对望）
    valid_mines = [p for p in mine_candidates if p not in board and p[1] != rail_col]
    rng.shuffle(valid_mines)
    n_mines = rng.choice((2, 3))
    for mp in valid_mines[:n_mines]:
        board[mp] = Piece(def_c, Rank.LEI, True)

    # 守方少量弱守军驻营（总子力远逊于强攻方）
    dc_list = list(def_camps)
    rng.shuffle(dc_list)
    board[dc_list[0]] = Piece(def_c, rng.choice((Rank.LV, Rank.TUAN, Rank.YING)), True)
    if rng.random() < 0.6:
        board[dc_list[1]] = Piece(def_c, rng.choice((Rank.PAI, Rank.LIAN)), True)
    if rng.random() < 0.5:
        board[def_other_hq] = Piece(def_c, Rank.ZHA, True)

    # 强攻方拥有压倒性重兵主力（司+军+师），且我方亦有 2~3 颗地雷（复刻 Game 2 Ply 143 诱兑工兵陷阱）
    ac_list = list(atk_camps)
    rng.shuffle(ac_list)
    board[ac_list[0]] = Piece(atk_c, Rank.SI, True)
    board[ac_list[1]] = Piece(atk_c, Rank.JUN, True)
    board[ac_list[2]] = Piece(atk_c, Rank.SHI, True)
    atk_mine_pool = [(10, 1), (10, 3), (11, 0), (11, 4)] if atk_hq[0] == 11 else [(1, 1), (1, 3), (0, 0), (0, 4)]
    rng.shuffle(atk_mine_pool)
    for amp in atk_mine_pool:
        if amp not in board and amp[1] != rail_col:
            board[amp] = Piece(atk_c, Rank.LEI, True)
            if sum(1 for pc in board.values() if pc.color == atk_c and pc.rank == Rank.LEI) >= rng.choice((1, 2, 3)):
                break
    # 50% 概率存在 1 颗被困敌阵边缘的暗工兵（复刻 Game 2 Ply 143：1 明工 + 1 暗工，严禁因此把唯一活明工兑掉！）
    if rng.random() < 0.5:
        dark_sap_opts = [(4, 4 - rail_col), (7, 4 - rail_col), (3, 4 - rail_col), (8, 4 - rail_col)]
        for dsp in dark_sap_opts:
            if dsp not in board:
                board[dsp] = Piece(atk_c, Rank.GONG, False)
                break

    def_sap_pos = (def_sap_row, rail_col)
    atk_sap_pos = (atk_sap_row, rail_col)
    board[def_sap_pos] = Piece(def_c, Rank.GONG, True)
    board[atk_sap_pos] = Piece(atk_c, Rank.GONG, True)

    out_items: List[Tuple[GameState, List[Action], List[Action], np.ndarray, str]] = []
    ply_val = rng.randint(110, 165)
    quiet_val = rng.randint(2, 18)

    # 视角 A：强攻方行棋 —— 严禁拿唯一活工兵去撞守方工兵同归于尽，必须退入行营或转轨避战！
    st_atk = scrub_public_state(
        make_conserved_state(board, turn=atk_seat, seat_color=sc, quiet=quiet_val, ply=ply_val, cfg=cfg)
    )
    trade_act = Action("move", atk_sap_pos, def_sap_pos)
    acts_atk = st_atk.legal_actions()
    if trade_act in acts_atk:
        safe_sap_escapes = []
        for a in acts_atk:
            if a.kind == "move" and a.frm == atk_sap_pos and a.to != def_sap_pos:
                nxt_b = st_atk.apply(a).board
                if is_camp(a.to) or def_sap_pos not in iter_direct_attack_targets(nxt_b, a.to):
                    safe_sap_escapes.append(a)
        if safe_sap_escapes:
            out_items.append(
                (st_atk, safe_sap_escapes, [trade_act], np.array([0.82, 0.16, 0.02], dtype=np.float32), "sapper_keep_atk")
            )
            # 同时收录“一旦盲目兑掉唯一工兵后”的后继残局：虽净多 +250 分大子，但面对护旗雷阵 96% 铁桶死和！
            st_after_trade = scrub_public_state(st_atk.apply(trade_act))
            if not st_after_trade.is_terminal():
                out_items.append(
                    (st_after_trade, [], [], np.array([0.02, 0.96, 0.02], dtype=np.float32), "no_sapper_draw_lock")
                )

    # 视角 B：守和方行棋 —— 主动拿守方工兵兑掉强攻方唯一工兵，一举锁死 95% 铁桶和棋！
    st_def = scrub_public_state(
        make_conserved_state(board, turn=def_seat, seat_color=sc, quiet=quiet_val, ply=ply_val, cfg=cfg)
    )
    def_trade = Action("move", def_sap_pos, atk_sap_pos)
    acts_def = st_def.legal_actions()
    if def_trade in acts_def:
        non_trades = [
            a for a in acts_def
            if not (a.kind == "move" and a.frm == def_sap_pos and a.to == atk_sap_pos)
        ][:5]
        if non_trades:
            out_items.append(
                (st_def, [def_trade], non_trades, np.array([0.03, 0.92, 0.05], dtype=np.float32), "sapper_snipe_def")
            )
    return out_items


def gen_bomb_draw_salvage_pair(
    rng: random.Random,
    cfg: Optional[RuleConfig] = None,
) -> List[Tuple[GameState, List[Action], List[Action], np.ndarray, str]]:
    """生成『劣势双营守军主动用炸弹双捉/兑掉敌军长或师长求拖和』对比样本组（复刻第三局核心母题）。"""
    cfg = cfg or RuleConfig()
    def_c, atk_c, sc = _random_flip_sides(rng)
    def_seat = 0 if sc[0] == def_c else 1

    def_bot = rng.random() < 0.5
    if def_bot:
        def_hq, atk_hq = (11, 2), (11, 4) if rng.random() < 0.5 else (0, 1)
        def_mine, atk_mine = (11, 1), (11, 0) if atk_hq == (11, 4) else (1, 1)
        hold_camps = ((7, 1), (8, 2)) if rng.random() < 0.5 else ((7, 3), (8, 2))
        if rng.random() < 0.5:
            bomb_camp, rail_step, direct_adj = (4, 1), (5, 0), (5, 2)
            col_r, cross_shi_sq = 0, (5, 4)
        else:
            bomb_camp, rail_step, direct_adj = (4, 3), (5, 4), (5, 2)
            col_r, cross_shi_sq = 4, (5, 0)
        opp_jun_sq = (1, col_r)
        opp_shi_sq = cross_shi_sq
        opp_other_shi = (6, 2)
    else:
        def_hq, atk_hq = (0, 1), (11, 1)
        def_mine, atk_mine = (1, 1), (10, 1)
        hold_camps = ((4, 1), (3, 2)) if rng.random() < 0.5 else ((4, 3), (3, 2))
        if rng.random() < 0.5:
            bomb_camp, rail_step, direct_adj = (7, 1), (6, 0), (6, 2)
            col_r, cross_shi_sq = 0, (6, 4)
        else:
            bomb_camp, rail_step, direct_adj = (7, 3), (6, 4), (6, 2)
            col_r, cross_shi_sq = 4, (6, 0)
        opp_jun_sq = (10, col_r)
        opp_shi_sq = cross_shi_sq
        opp_other_shi = (5, 2)

    guard_rk = rng.choice((Rank.SHI, Rank.LV))
    atk_top_rk = rng.choice((Rank.SI, Rank.JUN))
    atk_sec_rk = Rank.SHI if guard_rk == Rank.SHI else Rank.LV

    # 形态 1：炸弹已在铁道 (rail_step)，可直接炸掉敌军长/师长，消除敌方多路破营梯队
    board_direct: Dict[Tuple[int, int], Piece] = {
        def_hq: Piece(def_c, Rank.QI, True),
        def_mine: Piece(def_c, Rank.LEI, True),
        atk_hq: Piece(atk_c, Rank.QI, True),
        atk_mine: Piece(atk_c, Rank.LEI, True),
        hold_camps[0]: Piece(def_c, guard_rk, True),
        hold_camps[1]: Piece(def_c, guard_rk, True),
        rail_step: Piece(def_c, Rank.ZHA, True),
        opp_jun_sq: Piece(atk_c, atk_top_rk, True),
        opp_other_shi: Piece(atk_c, atk_sec_rk, True),
    }
    opp_zha_camp = (2, 3) if def_bot else (9, 3)
    if opp_zha_camp not in board_direct:
        board_direct[opp_zha_camp] = Piece(atk_c, Rank.ZHA, True)

    out_items: List[Tuple[GameState, List[Action], List[Action], np.ndarray, str]] = []
    ply_v = rng.randint(145, 195)
    st_dir = scrub_public_state(
        make_conserved_state(board_direct, turn=def_seat, seat_color=sc, quiet=rng.randint(4, 20), ply=ply_v, cfg=cfg)
    )
    bomb_hit = Action("move", rail_step, opp_jun_sq)
    acts_dir = st_dir.legal_actions()
    if bomb_hit in acts_dir:
        retreats = [
            a for a in acts_dir
            if a != bomb_hit and not (a.kind == "move" and a.to == opp_other_shi)
        ][:5]
        if retreats:
            out_items.append(
                (st_dir, [bomb_hit], retreats, np.array([0.02, 0.80, 0.18], dtype=np.float32), "bomb_trade_for_draw")
            )
            st_post = scrub_public_state(st_dir.apply(bomb_hit))
            if not st_post.is_terminal():
                out_items.append(
                    (st_post, [], [], np.array([0.02, 0.84, 0.14], dtype=np.float32), "double_camp_draw_fortress")
                )

    # 形态 2：炸弹在行营 (bomb_camp)，迈出一步踏上 (rail_step) 纵横双捉敌主力（即使军长躲开也能换师长）
    board_fork = dict(board_direct)
    board_fork.pop(rail_step, None)
    board_fork[bomb_camp] = Piece(def_c, Rank.ZHA, True)
    board_fork[opp_shi_sq] = Piece(atk_c, atk_sec_rk, True)
    st_fork = scrub_public_state(
        make_conserved_state(board_fork, turn=def_seat, seat_color=sc, quiet=rng.randint(4, 18), ply=ply_v, cfg=cfg)
    )
    fork_act = Action("move", bomb_camp, rail_step)
    acts_fork = st_fork.legal_actions()
    if fork_act in acts_fork:
        passive_acts = [
            a for a in acts_fork
            if a != fork_act and a.kind == "move" and a.frm in hold_camps and not is_camp(a.to)
        ]
        if not passive_acts:
            passive_acts = [a for a in acts_fork if a != fork_act][:4]
        if passive_acts:
            out_items.append(
                (st_fork, [fork_act], passive_acts[:5], np.array([0.02, 0.74, 0.24], dtype=np.float32), "bomb_fork_for_draw")
            )

    # 形态 3：驻营炸弹一步直接轰掉贴营师长/军长（复刻第三局 idx=136/138 走(4,1)->(5,2) 炸师长求拖和）
    board_camp_hit = dict(board_direct)
    board_camp_hit.pop(rail_step, None)
    board_camp_hit.pop(opp_other_shi, None)
    board_camp_hit[bomb_camp] = Piece(def_c, Rank.ZHA, True)
    board_camp_hit[direct_adj] = Piece(atk_c, atk_sec_rk, True)
    st_chit = scrub_public_state(
        make_conserved_state(board_camp_hit, turn=def_seat, seat_color=sc, quiet=rng.randint(2, 16), ply=ply_v, cfg=cfg)
    )
    camp_hit_act = Action("move", bomb_camp, direct_adj)
    acts_chit = st_chit.legal_actions()
    if camp_hit_act in acts_chit:
        other_chit = [a for a in acts_chit if a != camp_hit_act][:5]
        if other_chit:
            out_items.append(
                (st_chit, [camp_hit_act], other_chit, np.array([0.02, 0.78, 0.20], dtype=np.float32), "camp_bomb_hit_shi")
            )
    return out_items


def gen_opening_tempo_flip_pair(
    rng: random.Random,
    cfg: Optional[RuleConfig] = None,
) -> List[Tuple[GameState, List[Action], List[Action], np.ndarray, str]]:
    """生成『开局抢翻占营节奏 vs 出营花两步贪吃边角无害排长/连长』对比样本（复刻第二局 Ply 15 母题）。"""
    cfg = cfg or RuleConfig()
    st = deal(rng, cfg)
    # 模拟开局前 6~12 手正常翻棋定色
    n_pre = rng.randint(6, 12)
    for _ in range(n_pre):
        flips = [a for a in st.legal_actions() if a.kind == "flip"]
        if not flips:
            break
        st = st.apply(rng.choice(flips))

    my = st.my_color()
    if my is None:
        return []
    opp = other(my)
    b = dict(st.board)

    # 选择一个己方行营置入营/团/旅，并在其邻接边列 (col 0 或 4) 放置一颗毫无威胁的敌方排长
    camp_pair_opts = [
        ((7, 1), (7, 0)),
        ((7, 3), (7, 4)),
        ((9, 1), (9, 0)),
        ((9, 3), (9, 4)),
        ((4, 1), (4, 0)),
        ((4, 3), (4, 4)),
        ((2, 1), (2, 0)),
        ((2, 3), (2, 4)),
    ]
    camp_sq, edge_sq = rng.choice(camp_pair_opts)
    # 保留 0~3 个已入营棋子、清空至少 6 个空营，覆盖真实开局部分进营后的抢营竞速期（如 Game 2 idx=14）
    other_camps = [c_sq for c_sq in CAMPS if c_sq != camp_sq]
    rng.shuffle(other_camps)
    for c_sq in other_camps:
        b.pop(c_sq, None)
    for occ_c in other_camps[:rng.choice((0, 1, 2, 3))]:
        b[occ_c] = Piece(my if rng.random() < 0.5 else opp, rng.choice((Rank.TUAN, Rank.LV, Rank.YING)), True)

    b[camp_sq] = Piece(my, rng.choice((Rank.YING, Rank.TUAN, Rank.LV)), True)
    b[edge_sq] = Piece(opp, Rank.PAI, True)

    # 确保至少有 2~4 个黄金邻营暗子格可供翻棋拓荒
    golden_flips = [(7, 2), (6, 2), (5, 2), (4, 2), (8, 1), (8, 3), (3, 1), (3, 3)]
    for gp in golden_flips:
        if gp != edge_sq and gp not in b:
            b[gp] = Piece(my, Rank.LIAN, False)

    try:
        pub = scrub_public_state(
            make_conserved_state(b, turn=st.turn, seat_color=st.seat_color, quiet=rng.randint(1, 6), ply=rng.randint(10, 22), cfg=cfg)
        )
    except ValueError:
        return []

    petty_eat = Action("move", camp_sq, edge_sq)
    acts = pub.legal_actions()
    if petty_eat not in acts:
        return []
    good_flips = [
        Action("flip", gp) for gp in golden_flips
        if Action("flip", gp) in acts
    ]
    if not good_flips:
        return []
    return [(pub, good_flips[:3], [petty_eat], np.array([0.42, 0.36, 0.22], dtype=np.float32), "opening_flip_over_petty_pai")]


def gen_saturated_camp_cross_flip_pair(
    rng: random.Random,
    cfg: Optional[RuleConfig] = None,
) -> List[Tuple[GameState, List[Action], List[Action], np.ndarray, str]]:
    """生成『己方半场五营占满稳固后，主动跨界向敌方空营邻域冒险翻棋施压』对比样本。"""
    cfg = cfg or RuleConfig()
    my, opp, sc = _random_flip_sides(rng)
    turn_seat = 0 if sc[0] == my else 1
    my_bot = rng.random() < 0.5
    home_camps = BOT_CAMPS if my_bot else TOP_CAMPS
    enemy_camps = TOP_CAMPS if my_bot else BOT_CAMPS
    my_hq = (11, 1) if my_bot else (0, 1)
    opp_hq = (0, 1) if my_bot else (11, 1)
    back_row = 11 if my_bot else 0

    b: Dict[Tuple[int, int], Piece] = {
        my_hq: Piece(my, Rank.QI, True),
        opp_hq: Piece(opp, Rank.QI, True),
    }
    # 己方 4~5 个行营已稳固占满
    home_ranks = [Rank.JUN, Rank.SHI, Rank.LV, Rank.TUAN, Rank.YING]
    rng.shuffle(home_ranks)
    n_fill = rng.choice((4, 5))
    for c_sq, rk in zip(home_camps[:n_fill], home_ranks[:n_fill]):
        b[c_sq] = Piece(my, rk, True)

    # 敌方仅占 1 个行营，其余敌方行营为空且周围全是暗子可去抢翻争夺
    b[enemy_camps[0]] = Piece(opp, Rank.LV, True)
    enemy_adj_dark: List[Tuple[int, int]] = []
    for ec in enemy_camps[1:]:
        for nb in NEIGHBORS[ec]:
            if not is_camp(nb) and nb not in b and nb not in HQS:
                b[nb] = Piece(opp if rng.random() < 0.5 else my, Rank.LIAN, False)
                enemy_adj_dark.append(nb)
                if len(enemy_adj_dark) >= 8:
                    break
        if len(enemy_adj_dark) >= 8:
            break

    # 自家底线死角还有几个无价值暗格
    dead_back_dark: List[Tuple[int, int]] = []
    for col in (0, 2, 4):
        sq = (back_row, col)
        if sq not in b:
            b[sq] = Piece(my, Rank.LEI, False)
            dead_back_dark.append(sq)

    try:
        pub = scrub_public_state(
            make_conserved_state(b, turn=turn_seat, seat_color=sc, quiet=rng.randint(2, 12), ply=rng.randint(36, 68), cfg=cfg)
        )
    except ValueError:
        return []

    acts = set(pub.legal_actions())
    good_cross = [Action("flip", sq) for sq in enemy_adj_dark if Action("flip", sq) in acts]
    bad_passive = [Action("flip", sq) for sq in dead_back_dark if Action("flip", sq) in acts]
    # 无故把已占满行营里的子走出来逛街也属劣着
    for a in acts:
        if a.kind == "move" and a.frm in home_camps and not is_camp(a.to) and a.to not in pub.board:
            bad_passive.append(a)
    if not good_cross or not bad_passive:
        return []
    return [(pub, good_cross[:4], bad_passive[:5], np.array([0.48, 0.34, 0.18], dtype=np.float32), "cross_river_camp_flip")]


def _materialize_selfplay_start(pub_st: GameState, rng: random.Random) -> GameState:
    """将纯公共态沙盒起点实例化为满足 50 子编制守恒的可推演暗子发牌态（`reveal=False`）：
    1. 先经 `scrub_public_state` 抹除任何生成期残余底牌；
    2. 再从公开剩余池 `remaining_types()` 独立随机采样合法暗子排布（`revealed=False`），
       确保自博弈外层 `GameState.apply(flip)` 翻出合法守恒兵种（杜绝翻出全工兵占位符），
       而树搜索与编码器全程保持 `world=None` 零暗子窥探。
    """
    clean_pub = scrub_public_state(pub_st)
    if clean_pub.remaining_hidden_count() <= 0:
        return clean_pub
    w = clean_pub.sample_world(rng, reveal=False)
    return clean_pub.instantiate(w)


def sample_strategic_curriculum_state(
    rng: random.Random,
    cfg: Optional[RuleConfig] = None,
) -> Tuple[GameState, str]:
    """供 P3 自博弈强化学习按权重抽取高信息密度宏观战略沙盒起点（打满真实 70 步 + 长捉禁手终局）。"""
    r = rng.random()
    if r < 0.38:
        items = gen_sapper_mine_fortress_pair(rng, cfg=cfg)
        if items:
            pick = rng.choice([it for it in items if it[4] in ("sapper_keep_atk", "sapper_snipe_def")] or items)
            return _materialize_selfplay_start(pick[0], rng), pick[4]
    elif r < 0.72:
        items = gen_bomb_draw_salvage_pair(rng, cfg=cfg)
        if items:
            pick = rng.choice(
                [it for it in items if it[4] in ("bomb_trade_for_draw", "bomb_fork_for_draw", "camp_bomb_hit_shi")]
                or items
            )
            return _materialize_selfplay_start(pick[0], rng), pick[4]
    elif r < 0.86:
        for _ in range(4):
            items = gen_opening_tempo_flip_pair(rng, cfg=cfg)
            if items:
                return _materialize_selfplay_start(items[0][0], rng), items[0][4]
    else:
        for _ in range(4):
            items = gen_saturated_camp_cross_flip_pair(rng, cfg=cfg)
            if items:
                return _materialize_selfplay_start(items[0][0], rng), items[0][4]
    return deal(rng, cfg or RuleConfig()), "standard_fallback"


def build_macro_contrastive_tensors(
    n_groups: int = 900,
    seed: int = 20261129,
) -> Dict[str, np.ndarray]:
    """批量构建纯公共态 74ch 四大宏观母题对比 DPO + WDL 数据集（零暗子泄漏 ch35 == 0.0）。"""
    rng = random.Random(seed)
    states_list: List[np.ndarray] = []
    masks_list: List[np.ndarray] = []
    pi_list: List[np.ndarray] = []
    best_idx_list: List[int] = []
    bmask_list: List[np.ndarray] = []
    margin_list: List[float] = []
    has_dpo_list: List[bool] = []
    wdl_list: List[np.ndarray] = []
    tags_list: List[str] = []

    gens = (
        gen_sapper_mine_fortress_pair,
        gen_bomb_draw_salvage_pair,
        gen_opening_tempo_flip_pair,
        gen_saturated_camp_cross_flip_pair,
    )
    for g_i in range(n_groups):
        gen_fn = gens[g_i % len(gens)]
        items = gen_fn(rng)
        for st, good_acts, bad_acts, wdl_vec, tag in items:
            pub = scrub_public_state(st)
            legal = pub.legal_actions()
            if not legal:
                continue
            arr = encode_state_np(pub, seat=pub.turn, world=None, in_channels=NUM_CHANNELS_V6)
            mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
            for la in legal:
                mask[action_to_index(la)] = True

            pi = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
            bmask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
            if good_acts and bad_acts:
                g_idxs = [action_to_index(a) for a in good_acts if mask[action_to_index(a)]]
                b_idxs = [action_to_index(a) for a in bad_acts if mask[action_to_index(a)]]
                if not g_idxs or not b_idxs:
                    continue
                w_each = 1.0 / len(g_idxs)
                for gi in g_idxs:
                    pi[gi] = w_each
                for bi in b_idxs:
                    if bi not in g_idxs:
                        bmask[bi] = True
                if not bmask.any():
                    continue
                best_i = g_idxs[0]
                has_dpo = True
                m_val = 2.35 if "sapper" in tag or "bomb" in tag else 1.65
            else:
                # 纯 WDL 相变锚点态（如兑光工兵后的铁桶死和态）：均匀分布在合法着法上，专门锚定 WDL 价值头
                l_idxs = np.where(mask)[0]
                pi[l_idxs] = 1.0 / len(l_idxs)
                best_i = int(l_idxs[0])
                has_dpo = False
                m_val = 0.0

            states_list.append(arr)
            masks_list.append(mask)
            pi_list.append(pi)
            best_idx_list.append(best_i)
            bmask_list.append(bmask)
            margin_list.append(m_val)
            has_dpo_list.append(has_dpo)
            wdl_list.append(wdl_vec.astype(np.float32))
            tags_list.append(tag)

    states_np = np.stack(states_list).astype(np.float32)
    assert float(np.abs(states_np[:, 35]).max()) == 0.0, "致命违规：strategic_sandbox ch35 != 0.0！"
    return {
        "states": states_np,
        "masks": np.stack(masks_list).astype(bool),
        "pi": np.stack(pi_list).astype(np.float32),
        "best_idx": np.array(best_idx_list, dtype=np.int64),
        "blunder_mask": np.stack(bmask_list).astype(bool),
        "dpo_margin": np.array(margin_list, dtype=np.float32),
        "has_dpo": np.array(has_dpo_list, dtype=bool),
        "soft_wdl": np.stack(wdl_list).astype(np.float32),
        "is_blunder": np.array(has_dpo_list, dtype=bool),
        "tags": np.array(tags_list),
    }
