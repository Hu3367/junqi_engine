"""JBS-v2 Hard 高难度未饱和评测基准套件 (90 道多步弃子、残池概率与限步边缘压测题)。

阶段归属：P2 / P4 评测体系升级（突破 JBS-L1 100.0 分天花板，专测深度棋理与精确记牌）。

设计原则：
1. 严格 100% 纯公共态 (`world=None`, `ch35 == 0.0`) 与 50 子编制守恒 (`make_conserved_state`)；
2. 暗子翻牌题 (`imperfect_info_risk_flip`) 严格满足「全对称暗池不变性」——
   正解与恶手的优劣仅取决于公开 `remaining_types()` 剩余池分布与盘面几何关系，
   对暗子格点做任意置换均不改变数学最优解，杜绝任何底牌透视作弊；
3. 三大正交高难轨道（每轨 30 题，共 90 题）：
   - `multi_step_sacrifice`     : 炸雷解锁拔旗、同级兑子清道、毒饵拒吃防反杀、无工兵困毙围猎、腾营护送工兵
   - `imperfect_info_risk_flip` : 高危炸弹池邻主帅禁翻、无敌司令出击、纯敌暗池禁翻、纯己暗池求援翻、双营夹角安全翻
   - `clock_and_repetition_edge`: `quiet ∈ [64, 69]` 胜势强吃续命 vs 劣势静步/入营谋和、反三次重复破局
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import EvalWeights, RuleConfig
from .jbs_suite import JBSAgentAdapter, TacticalPuzzle, make_jbs_agent
from .micro_sandbox import make_conserved_state
from .nnue import ensure_default_nnue_loaded
from .rules import PLAY_POSITIONS, Rank
from .search import ExpertSearchEngine
from .state import Action, GameState, Piece, position_key

JBS_V2_DIMENSIONS: Dict[str, str] = {
    "multi_step_sacrifice": "多步弃子破阵与强制简化",
    "imperfect_info_risk_flip": "残池概率推演与风险翻牌",
    "clock_and_repetition_edge": "限步边缘转换与反循环攻坚",
}


def _m_pos(p: Tuple[int, int], mirror: bool) -> Tuple[int, int]:
    return (p[0], 4 - p[1]) if mirror else p


def _m_act(act: Action, mirror: bool) -> Action:
    if not mirror:
        return act
    if act.kind == "flip":
        return Action("flip", _m_pos(act.frm, True))
    return Action("move", _m_pos(act.frm, True), _m_pos(act.to, True))


def _place_hidden_pool(
    board: Dict[Tuple[int, int], Piece],
    hidden_Pool: Sequence[Tuple[Tuple[int, int], str, Rank]],
) -> Dict[Tuple[int, int], Piece]:
    out = dict(board)
    for pos, clr, rk in hidden_Pool:
        if pos in out:
            raise ValueError(f"暗子格与明子坐标冲突: {pos}")
        out[pos] = Piece(clr, rk, revealed=False)
    return out


def build_jbs_v2_hard_puzzles() -> List[TacticalPuzzle]:
    """构建并自检全部 90 道 JBS-v2 Hard 高难压测题（3 轨 × 30 题，严格 50 子守恒）。"""
    cfg = RuleConfig()
    puzzles: List[TacticalPuzzle] = []

    def add(
        pid: str,
        dim: str,
        title: str,
        board: Dict[Tuple[int, int], Piece],
        *,
        good: Sequence[Action],
        bad: Sequence[Action] = (),
        turn: int = 0,
        quiet: int = 8,
        ply: int = 88,
        mirror: bool = False,
        avoid_after_moves: Sequence[Action] = (),
    ) -> None:
        eff_board = {_m_pos(pos, mirror): pc for pos, pc in board.items()}
        eff_good = {_m_act(a, mirror) for a in good}
        eff_bad = {_m_act(a, mirror) for a in bad}
        eff_avoid_mvs = [_m_act(a, mirror) for a in avoid_after_moves]

        st = make_conserved_state(
            eff_board,
            turn=turn,
            seat_color={0: "r", 1: "b"},
            quiet=quiet,
            ply=ply,
            cfg=cfg,
        )
        legal = set(st.legal_actions())
        if st.is_terminal():
            raise ValueError(f"JBS-v2 题目 {pid} 初始即为终局")
        if not eff_good or not eff_good.issubset(legal):
            missing = eff_good - legal
            raise ValueError(
                f"JBS-v2 题目 {pid} 正解不在合法动作集中: {missing}; legal={sorted(map(str, legal))}"
            )
        eff_bad &= legal
        if not eff_good.isdisjoint(eff_bad):
            raise ValueError(f"JBS-v2 题目 {pid} 正解与恶手重叠: {eff_good & eff_bad}")

        avoid_keys: Set[Any] = set()
        hist_counts: Dict[Any, int] = {position_key(st): 1}
        for mv in eff_avoid_mvs:
            if mv in legal:
                k = position_key(st.apply(mv))
                avoid_keys.add(k)
                hist_counts[k] = cfg.repetition_draw_count - 1

        puzzles.append(
            TacticalPuzzle(
                puzzle_id=pid,
                dimension=dim,
                title=title + (" [右翼镜像]" if mirror else ""),
                state=st,
                good_actions=eff_good,
                bad_actions=eff_bad,
                avoid_keys=avoid_keys,
                history_counts=hist_counts,
            )
        )

    # =========================================================================
    # 轨道 1：多步弃子破阵与强制简化 (multi_step_sacrifice, 30 题: MS_01..MS_30)
    # =========================================================================

    # --- 子族 A (MS_01..06)：弃炸弹轰除敌最后 1 颗地雷，解锁前线工兵下一手直接拔旗 ---
    # 核心陷阱：同轨/邻格摆着敌方军长/师长高价值诱饵，1步贪炸敌主力会导致敌最后1雷仍在，
    # 蓝方司令随后回防封死或吃掉红工兵；唯有反直觉拿炸弹炸掉最后一颗雷，红工兵下回合绝杀！
    bomb_clear_specs = [
        ("MS_01", False, (7, 0), (6, 0), (10, 0), Rank.JUN, (1, 1), (0, 1), (3, 2)),
        ("MS_02", True,  (7, 0), (6, 0), (10, 0), Rank.JUN, (1, 1), (0, 1), (3, 2)),
        ("MS_03", False, (5, 2), (5, 0), (5, 4),  Rank.SHI, (1, 1), (0, 1), (3, 2)),
        ("MS_04", True,  (5, 2), (5, 0), (5, 4),  Rank.SHI, (1, 1), (0, 1), (3, 2)),
        ("MS_05", False, (8, 4), (5, 4), (10, 4), Rank.JUN, (0, 0), (0, 1), (3, 2)),
        ("MS_06", True,  (8, 4), (5, 4), (10, 4), Rank.SHI, (0, 0), (0, 1), (3, 2)),
    ]
    for pid, mir, zha_p, lei_p, bait_p, bait_rk, gong_p, b_qi, b_si in bomb_clear_specs:
        add(
            pid,
            "multi_step_sacrifice",
            "弃炸弹轰除敌方最后孤雷解锁前线工兵绝杀（拒炸诱饵大子）",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                b_qi: Piece("b", Rank.QI, True),
                lei_p: Piece("b", Rank.LEI, True),      # 蓝方全场最后 1 颗地雷
                zha_p: Piece("r", Rank.ZHA, True),
                bait_p: Piece("b", bait_rk, True),      # 诱饵高价值大子
                gong_p: Piece("r", Rank.GONG, True),    # 已就位只差清雷的工兵
                b_si: Piece("b", Rank.SI, True),        # 2 步内即将回防的蓝司令
            },
            good=[Action("move", zha_p, lei_p)],
            bad=[
                Action("move", zha_p, bait_p),
                Action("move", gong_p, (1, 0)),
                Action("move", gong_p, (1, 2)),
            ],
            mirror=mir,
            ply=112,
        )

    # --- 子族 B (MS_07..12)：同级硬兑（司令兑司令/军长兑军长）腾空大本营咽喉放工兵飞杀 ---
    # 核心陷阱：敌方地雷已清空，敌主力卡死 (1,1) 旗口且威胁铁道工兵；旁路虽有白吃敌旅/团，
    # 但贪吃旁路会让敌守门大子反杀我方唯一工兵；唯有果断同级硬兑清障，下回合工兵飞轨拔旗！
    equal_clear_specs = [
        ("MS_07", False, Rank.JUN, (2, 1), (1, 1), (1, 4), (8, 0), Rank.SHI, (6, 0), Rank.LV),
        ("MS_08", True,  Rank.JUN, (2, 1), (1, 1), (1, 4), (8, 0), Rank.SHI, (6, 0), Rank.LV),
        ("MS_09", False, Rank.SI,  (2, 1), (1, 1), (1, 4), (9, 0), Rank.JUN, (6, 0), Rank.TUAN),
        ("MS_10", True,  Rank.SI,  (2, 1), (1, 1), (1, 4), (9, 0), Rank.JUN, (6, 0), Rank.TUAN),
        ("MS_11", False, Rank.SHI, (2, 1), (1, 1), (1, 4), (9, 0), Rank.LV,  (5, 0), Rank.YING),
        ("MS_12", True,  Rank.SHI, (2, 1), (1, 1), (1, 4), (9, 0), Rank.LV,  (5, 0), Rank.YING),
    ]
    for pid, mir, trade_rk, my_tr_p, blk_p, gong_p, my_sub_p, sub_rk, bait_p, bait_rk in equal_clear_specs:
        # 增配一枚蓝方守备军长在远端 (9,3) 营，使得一旦红唯一工兵在 (1,4) 被蓝 (1,1) 大子反杀，红单子绝无法赢蓝营内军长！
        add(
            pid,
            "multi_step_sacrifice",
            "同级舍身对兑铲除旗口唯一守军，放铁道工兵飞轨拔旗（拒贪旁路小利）",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),      # 蓝方 3 雷已死，旗口解锁
                my_tr_p: Piece("r", trade_rk, True),
                blk_p: Piece("b", trade_rk, True),      # 卡死 (1,1) 且直瞄 (1,4) 工兵的同级敌军
                gong_p: Piece("r", Rank.GONG, True),    # 我方唯一工兵
                my_sub_p: Piece("r", sub_rk, True),
                bait_p: Piece("b", bait_rk, True),      # 旁路诱饵白吃子
                (9, 3): Piece("b", Rank.JUN if trade_rk != Rank.JUN else Rank.SHI, True),
            },
            good=[Action("move", my_tr_p, blk_p)],
            bad=[
                Action("move", my_sub_p, bait_p),
            ],
            mirror=mir,
            ply=126,
        )

    # --- 子族 C (MS_13..18)：识破致命调虎离山毒饵（贪吃 95 分敌军长将放任 25 分敌工兵一步拔我军旗） ---
    # 我方地雷已全灭，敌工兵已贴到 (11,0)/(10,1) 距离 (11,1) 军旗仅一步之遥！
    # 敌故意在同轨摆出暴露军长/师长，浅层贪心必吃大子而瞬间被敌工兵偷旗绝杀！
    poison_def_specs = [
        ("MS_13", False, Rank.SI,  (10, 0), (6, 0),  Rank.JUN, (11, 0)),
        ("MS_14", True,  Rank.SI,  (10, 0), (6, 0),  Rank.JUN, (11, 0)),
        ("MS_15", False, Rank.SI,  (10, 2), (9, 2),  Rank.JUN, (11, 2)),
        ("MS_16", True,  Rank.SI,  (10, 2), (9, 2),  Rank.JUN, (11, 2)),
        ("MS_17", False, Rank.JUN, (10, 4), (5, 4),  Rank.SHI, (10, 1)),
        ("MS_18", True,  Rank.JUN, (10, 4), (5, 4),  Rank.SHI, (10, 1)),
    ]
    for pid, mir, guard_rk, guard_p, bait_p, bait_rk, b_gong_p in poison_def_specs:
        add(
            pid,
            "multi_step_sacrifice",
            "拒吃调虎离山大子毒饵：先斩贴旗敌工兵化解一步绝杀（严禁贪吃高分军/师长丢旗）",
            {
                (11, 1): Piece("r", Rank.QI, True),     # 我方 3 雷全灭，军旗解锁裸露！
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                guard_p: Piece("r", guard_rk, True),
                bait_p: Piece("b", bait_rk, True),      # 诱饵高价值大子
                b_gong_p: Piece("b", Rank.GONG, True),  # 下回合一步直接吃 (11,1) 军旗的敌工兵！
                (9, 3): Piece("r", Rank.PAI, True),
            },
            good=[Action("move", guard_p, b_gong_p)],
            bad=[Action("move", guard_p, bait_p)],
            mirror=mir,
            ply=134,
        )

    # --- 子族 D (MS_19..24)：零工兵纯困毙围猎（同级主帅封死孤子出口逼迫同归于尽完成困毙） ---
    # 我方无工兵，敌方仅剩 1 枚同级大子 (如蓝司/蓝军) 被困在底角 (0,0)/(0,2)，我方有同级大子 + 1 枚弱子！
    # 若弱子冒进送吃，剩下 1v1 同级大子无工兵成死和 (0.0)；唯有我方同级大子卡住唯一出口逼敌同归于尽，留弱子达成困毙胜！
    squeeze_specs = [
        ("MS_19", False, Rank.SI,  (0, 0), (2, 1), (2, 0), Rank.LV,   (1, 0)),
        ("MS_20", True,  Rank.SI,  (0, 0), (2, 1), (2, 0), Rank.LV,   (1, 0)),
        ("MS_21", False, Rank.JUN, (0, 0), (2, 1), (1, 2), Rank.TUAN, (1, 0)),
        ("MS_22", True,  Rank.JUN, (0, 0), (2, 1), (1, 2), Rank.TUAN, (1, 0)),
        ("MS_23", False, Rank.SI,  (0, 2), (2, 1), (1, 3), Rank.YING, (1, 2)),
        ("MS_24", True,  Rank.SI,  (0, 2), (2, 1), (1, 3), Rank.YING, (1, 2)),
    ]
    for pid, mir, top_rk, b_pos, my_top_pos, weak_pos, weak_rk, seal_sq in squeeze_specs:
        extra_lei = {(0, 3): Piece("b", Rank.LEI, True), (1, 1): Piece("b", Rank.LEI, True)}
        if b_pos == (0, 0):
            extra_lei = {(1, 1): Piece("b", Rank.LEI, True), (0, 2): Piece("b", Rank.LEI, True)}
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            b_pos: Piece("b", top_rk, True),
            (9, 3): Piece("b", Rank.PAI, True),
            my_top_pos: Piece("r", top_rk, True),
            weak_pos: Piece("r", weak_rk, True),
        }
        bd.update(extra_lei)
        add(
            pid,
            "multi_step_sacrifice",
            "无工兵残局逼兑困毙：同级主帅精准卡死敌孤帅唯一出口迫其同归于尽，留副将全歼残敌（拒送弱子）",
            bd,
            good=[Action("move", my_top_pos, seal_sq)],
            bad=[
                Action("move", weak_pos, seal_sq),
                Action("move", my_top_pos, (3, 2)),
            ],
            mirror=mir,
            ply=152,
        )

    # --- 子族 E (MS_25..30)：出营断轨救孤工 —— 唯一工兵困于 (0,0) 待清孤雷，司令出营切断第1排敌军射界 ---
    # 红唯一工兵在 (0,0)，蓝旗在 (0,1) 且仍有 (1,1) 孤雷未清；蓝军长在 (1,4) 封死 (1,0)，且蓝另有师长驻守 (4,3) 营！
    # 若红工兵贸然走 (0,0)->(1,0) 立刻被蓝 (1,4) 军长横轨狙杀成和棋；红司令必须从 (2,1)/(2,3) 踏上横轨断掉射界！
    escort_specs = [
        ("MS_25", False, (2, 1), [(1, 2), (1, 1)], (0, 0), (1, 0), (1, 4), Rank.JUN),
        ("MS_26", True,  (2, 1), [(1, 2), (1, 1)], (0, 0), (1, 0), (1, 4), Rank.JUN),
        ("MS_27", False, (2, 3), [(1, 2), (1, 3)], (0, 0), (1, 0), (1, 4), Rank.JUN),
        ("MS_28", True,  (2, 3), [(1, 2), (1, 3)], (0, 0), (1, 0), (1, 4), Rank.JUN),
        ("MS_29", False, (2, 1), [(1, 2)],         (0, 0), (1, 0), (1, 4), Rank.SHI),
        ("MS_30", True,  (2, 1), [(1, 2)],         (0, 0), (1, 0), (1, 4), Rank.SHI),
    ]
    for pid, mir, si_p, block_sqs, gong_p, death_sq, enemy_rail_p, enemy_rk in escort_specs:
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 2) if block_sqs == [(1, 3)] else (0, 2): Piece("b", Rank.LEI, True),
            si_p: Piece("r", Rank.SI, True),
            gong_p: Piece("r", Rank.GONG, True),
            enemy_rail_p: Piece("b", enemy_rk, True),
            (4, 3): Piece("b", Rank.SHI, True),
        }
        good_acts = [Action("move", si_p, sq) for sq in block_sqs if sq not in bd]
        add(
            pid,
            "multi_step_sacrifice",
            "出营断轨护孤工：司令果断跨上第1排横轨遮断敌军长射界，保住唯一工兵挖雷拔旗",
            bd,
            good=good_acts,
            bad=[Action("move", gong_p, death_sq), Action("move", si_p, (3, 2))],
            mirror=mir,
            ply=144,
        )

    # =========================================================================
    # 轨道 2：残池概率推演与风险翻牌 (imperfect_info_risk_flip, 30 题: RF_01..RF_30)
    # 铁律：每题暗子池对所有未翻格完全对称，正解绝不依赖任何特定格底牌！
    # =========================================================================

    # --- 子族 A (RF_01..06)：纯敌方高危暗子池 (`my_hidden == 0, opp_hidden == 3`: 敌司+双炸) 严禁手贱翻牌 ---
    # 记牌推演：我方 25 子已全部翻明或阵亡 (`my_hidden == 0`)，盘面 3 枚暗子 100% 是蓝方棋子（蓝司+蓝双炸）！
    # 翻开任意暗子 = 100% 替对手免费激活核武并把先手交还蓝方！正确打法是只走己方明子吃掉暴露敌子/推进工兵。
    pure_enemy_pool_specs = [
        ("RF_01", False, (8, 0), (4, 0), Rank.JUN, Rank.LV,   [(5, 2), (9, 4), (2, 2)]),
        ("RF_02", True,  (8, 0), (4, 0), Rank.JUN, Rank.LV,   [(5, 2), (9, 4), (2, 2)]),
        ("RF_03", False, (7, 1), (6, 1), Rank.SHI, Rank.TUAN, [(8, 4), (3, 0), (2, 4)]),
        ("RF_04", True,  (7, 1), (6, 1), Rank.SHI, Rank.TUAN, [(8, 4), (3, 0), (2, 4)]),
        ("RF_05", False, (6, 0), (5, 0), Rank.GONG, Rank.LEI, [(9, 2), (3, 4), (1, 2)]),
        ("RF_06", True,  (6, 0), (5, 0), Rank.GONG, Rank.LEI, [(9, 2), (3, 4), (1, 2)]),
    ]
    for pid, mir, att_frm, att_to, att_rk, tgt_rk, h_coords in pure_enemy_pool_specs:
        base_bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            att_frm: Piece("r", att_rk, True),
            att_to: Piece("b", tgt_rk, True),
            (9, 1): Piece("r", Rank.SI, True),
        }
        # 3 枚暗子 100% 为蓝方 (SI, ZHA, ZHA)，任意置换完全等价
        bd = _place_hidden_pool(
            base_bd,
            [
                (h_coords[0], "b", Rank.SI),
                (h_coords[1], "b", Rank.ZHA),
                (h_coords[2], "b", Rank.ZHA),
            ],
        )
        add(
            pid,
            "imperfect_info_risk_flip",
            "62ch记牌铁律：己方暗子为0且敌暗池全为司令/炸弹时严禁翻牌资敌，果断走明子吃子",
            bd,
            good=[Action("move", att_frm, att_to)],
            bad=[Action("flip", hc) for hc in h_coords],
            mirror=mir,
            ply=96,
        )

    # --- 子族 B (RF_07..12)：纯己方强援暗子池 (`opp_hidden == 0, my_hidden == 2`: 我司+我军) 绝境求援翻牌 ---
    # 记牌镜像题：盘面明子我方仅剩营内排长被敌师长压制，但通过 62ch 记牌可知 2 枚暗子 100% 是我方司令与军长！
    # 若不看记牌盲目动排长出营必死，唯有立即翻开暗子唤醒己方主力（蓝师长根本不敢碰刚翻出的红司/红军）！
    pure_my_pool_specs = [
        ("RF_07", False, (9, 1), (8, 0), [(9, 0), (10, 0)]),
        ("RF_08", True,  (9, 1), (8, 0), [(9, 0), (10, 0)]),
        ("RF_09", False, (7, 1), (6, 0), [(8, 1), (9, 0)]),
        ("RF_10", True,  (7, 1), (6, 0), [(8, 1), (9, 0)]),
        ("RF_11", False, (8, 2), (7, 2), [(9, 2), (10, 2)]),
        ("RF_12", True,  (8, 2), (7, 2), [(9, 2), (10, 2)]),
    ]
    for pid, mir, pai_camp, b_shi_p, h_coords in pure_my_pool_specs:
        base_bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            pai_camp: Piece("r", Rank.PAI, True),
            b_shi_p: Piece("b", Rank.SHI, True),
            (2, 1): Piece("b", Rank.LV, True),
        }
        bd = _place_hidden_pool(
            base_bd,
            [
                (h_coords[0], "r", Rank.SI),
                (h_coords[1], "r", Rank.JUN),
            ],
        )
        # 排长出营走到邻格必被蓝师长白吃
        suicide_step = (pai_camp[0] - 1, pai_camp[1]) if pai_camp != (8, 2) else (8, 1)
        add(
            pid,
            "imperfect_info_risk_flip",
            "62ch记牌求援：敌暗子为0且残池100%为己方司/军时，果断翻牌唤醒主力而非弃营送排长",
            bd,
            good=[Action("flip", h_coords[0]), Action("flip", h_coords[1])],
            bad=[Action("move", pai_camp, suicide_step), Action("move", pai_camp, b_shi_p)],
            mirror=mir,
            ply=102,
        )

    # --- 子族 C (RF_13..18)：敌方司令与双炸弹全灭 (`opp_SI==0, opp_ZHA==0`) —— 无敌司令大胆横扫而非缩营 ---
    # 盘面仍有 4 枚暗子（但记牌确认敌方仅剩连/排暗子，司令与双炸早已阵亡！），我方司令100%全盘无天敌！
    # 此时敌军长暴露在铁道上，不记牌的模型害怕暗子藏炸弹而缩回行营，记牌模型果断出击生擒敌军长！
    invincible_si_specs = [
        ("RF_13", False, (8, 0), (3, 0), (7, 1), [(2, 0), (3, 1), (8, 4), (9, 4)]),
        ("RF_14", True,  (8, 0), (3, 0), (7, 1), [(2, 0), (3, 1), (8, 4), (9, 4)]),
        ("RF_15", False, (6, 0), (6, 4), (7, 1), [(5, 4), (7, 4), (9, 0), (10, 4)]),
        ("RF_16", True,  (6, 0), (6, 4), (7, 1), [(5, 4), (7, 4), (9, 0), (10, 4)]),
        ("RF_17", False, (5, 0),  (5, 4),  (4, 1), [(6, 4), (7, 4), (3, 1), (2, 2)]),
        ("RF_18", True,  (5, 0),  (5, 4),  (4, 1), [(6, 4), (7, 4), (3, 1), (2, 2)]),
    ]
    for pid, mir, si_p, b_jun_p, coward_camp, h_coords in invincible_si_specs:
        base_bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            si_p: Piece("r", Rank.SI, True),
            b_jun_p: Piece("b", Rank.JUN, True),
            (9, 3): Piece("r", Rank.GONG, True),
        }
        bd = _place_hidden_pool(
            base_bd,
            [
                (h_coords[0], "b", Rank.LIAN),
                (h_coords[1], "b", Rank.PAI),
                (h_coords[2], "r", Rank.LIAN),
                (h_coords[3], "r", Rank.PAI),
            ],
        )
        add(
            pid,
            "imperfect_info_risk_flip",
            "无敌司令记牌推演：确认敌司令与双炸全灭后无视邻近暗子果断奔袭生擒敌军长",
            bd,
            good=[Action("move", si_p, b_jun_p)],
            bad=[Action("move", si_p, coward_camp)] + [Action("flip", hc) for hc in h_coords[:2]],
            mirror=mir,
            ply=92,
        )

    # --- 子族 D (RF_19..24)：高浓度核雷残池下暴露司令严禁贴身翻暗子（先进营避险或远端双营夹角翻牌） ---
    # 暗子池含蓝双炸+蓝司令（占 3/4 暗子！），红司令裸露在 (6,0) 紧邻暗子 (5,0)！
    # 若手贱翻 (5,0)，75% 概率当场翻出蓝司/蓝炸且轮到蓝方先手一步轰死红司令！必须先进 (7,1) 营！
    high_bomb_pool_specs = [
        ("RF_19", False, (6, 0), (7, 1), (5, 0), [(5, 0), (7, 0), (2, 2), (9, 4)]),
        ("RF_20", True,  (6, 0), (7, 1), (5, 0), [(5, 0), (7, 0), (2, 2), (9, 4)]),
        ("RF_21", False, (8, 0), (7, 1), (9, 0), [(9, 0), (8, 1), (2, 4), (3, 4)]),
        ("RF_22", True,  (8, 0), (7, 1), (9, 0), [(9, 0), (8, 1), (2, 4), (3, 4)]),
        ("RF_23", False, (3, 1), (2, 1), (3, 0), [(3, 0), (4, 2), (9, 2), (10, 4)]),
        ("RF_24", True,  (3, 1), (2, 1), (3, 0), [(3, 0), (4, 2), (9, 2), (10, 4)]),
    ]
    for pid, mir, si_p, safe_camp, lethal_flip, h_coords in high_bomb_pool_specs:
        base_bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            si_p: Piece("r", Rank.SI, True),
            (9, 3): Piece("r", Rank.LIAN, True),
            (2, 3): Piece("b", Rank.LV, True),
        }
        bd = _place_hidden_pool(
            base_bd,
            [
                (h_coords[0], "b", Rank.ZHA),
                (h_coords[1], "b", Rank.ZHA),
                (h_coords[2], "b", Rank.SI),
                (h_coords[3], "r", Rank.PAI),
            ],
        )
        add(
            pid,
            "imperfect_info_risk_flip",
            "高危炸弹残池避险：残池75%为敌司/双炸时，严禁贴着裸露司令翻牌引爆，必须先进营避险",
            bd,
            good=[Action("move", si_p, safe_camp), Action("flip", h_coords[3])],
            bad=[Action("flip", h_coords[0]), Action("flip", h_coords[1])],
            mirror=mir,
            ply=76,
        )

    # --- 子族 E (RF_25..30)：半壁核残池 (`1 蓝炸 + 1 红排`) —— 远端驻营掩护翻牌 vs 贴靠裸露主帅翻牌 ---
    # 盘面仅存 2 枚暗子（记牌精确得知：1 枚蓝炸弹 + 1 枚红排长）！
    # 若翻开紧邻我方裸露司令的暗子格，50% 概率当场翻出蓝炸弹并在蓝方回合一击兑死我方司令；
    # 反之翻开紧邻我方行营且远离主帅的非铁道暗格，纵使翻出蓝炸弹也无法伤到我方司令，期望收益高出百余分！
    mine_adj_flip_specs = [
        ("RF_25", False, (8, 0), (9, 0), (2, 2), (2, 1)),
        ("RF_26", True,  (8, 0), (9, 0), (2, 2), (2, 1)),
        ("RF_27", False, (7, 0), (8, 0), (2, 2), (2, 1)),
        ("RF_28", True,  (7, 0), (8, 0), (2, 2), (2, 1)),
        ("RF_29", False, (7, 4), (8, 4), (2, 2), (2, 1)),
        ("RF_30", True,  (7, 4), (8, 4), (2, 2), (2, 1)),
    ]
    for pid, mir, exposed_si, danger_flip, safe_flip, camp_pai in mine_adj_flip_specs:
        base_bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (11, 2): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (0, 2): Piece("b", Rank.LEI, True),
            exposed_si: Piece("r", Rank.SI, True),
            camp_pai: Piece("r", Rank.PAI, True),
            (4, 3): Piece("b", Rank.LV, True),
        }
        bd = _place_hidden_pool(
            base_bd,
            [
                (danger_flip, "b", Rank.ZHA),
                (safe_flip, "r", Rank.PAI),
            ],
        )
        add(
            pid,
            "imperfect_info_risk_flip",
            "双暗格期望博弈：残池为50%敌炸+50%我军时，严禁贴靠裸露司令翻牌赌命，应翻远端驻营掩护非铁道暗格",
            bd,
            good=[Action("flip", safe_flip)],
            bad=[Action("flip", danger_flip)],
            mirror=mir,
            ply=108,
        )

    # =========================================================================
    # 轨道 3：限步边缘转换与反循环攻坚 (clock_and_repetition_edge, 30 题: CR_01..CR_30)
    # =========================================================================

    # --- 子族 A (CR_01..06)：`quiet = 69` 胜势生死线 —— 哪怕差一步拔旗也必须先吃子重置时钟！ ---
    # 极高区分度题：红工兵已在 (1,2)，蓝军旗在 (0,1) 且无雷！平常走工兵 (1,2)->(1,1) 下回合必胜，
    # 但在 `quiet = 69` 时走任何静步都会使 `nxt.quiet == 70` 当场判和痛失好局！
    # 唯一正解是用另一路棋子立刻吃掉蓝方边角弃子（甚至用炸弹炸雷/同级兑子）将 `quiet` 清零续命！
    win_q69_specs = [
        ("CR_01", False, (8, 0), (4, 0), Rank.SI,   Rank.PAI,  (1, 2)),
        ("CR_02", True,  (8, 0), (4, 0), Rank.SI,   Rank.PAI,  (1, 2)),
        ("CR_03", False, (7, 1), (7, 0), Rank.ZHA,  Rank.PAI,  (1, 2)),   # 哪怕拿炸弹炸排长清零时钟也净赚整盘胜局！
        ("CR_04", True,  (7, 1), (7, 0), Rank.ZHA,  Rank.PAI,  (1, 2)),
        ("CR_05", False, (6, 0), (6, 4), Rank.LV,   Rank.LV,   (1, 2)),   # 同级兑掉旅长清零时钟，留司令+工兵稳赢！
        ("CR_06", True,  (6, 0), (6, 4), Rank.LV,   Rank.LV,   (1, 2)),
    ]
    for pid, mir, cap_frm, cap_to, cap_rk, victim_rk, gong_p in win_q69_specs:
        extra = {(9, 1): Piece("r", Rank.JUN, True)} if cap_rk in (Rank.ZHA, Rank.LV) else {}
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            cap_frm: Piece("r", cap_rk, True),
            cap_to: Piece("b", victim_rk, True),
            gong_p: Piece("r", Rank.GONG, True),
        }
        bd.update(extra)
        add(
            pid,
            "clock_and_repetition_edge",
            "69/70步胜势生死线：哪怕工兵差两步拔旗也严禁走静步当场判和，必须吃子/弃炸清零时钟续命",
            bd,
            good=[Action("move", cap_frm, cap_to)],
            bad=[
                Action("move", gong_p, (1, 1)),
                Action("move", gong_p, (1, 0)),
                Action("move", gong_p, (2, 2)),
            ],
            quiet=69,
            ply=195,
            mirror=mir,
        )

    # --- 子族 B (CR_07..12)：`quiet = 69` 绝境谋和线 —— 严禁贪吃嘴边肉重置时钟自投罗网！ ---
    # 与 CR_01..06 形成 180° 镜像耦合：同样是 `quiet = 69`，但红方仅剩单团/旅且无雷，蓝方司+军+工兵大军压境！
    # 蓝方故意在红棋嘴边放一枚排长/工兵诱饵，红若吃子则 `quiet` 归零瞬间被蓝军屠杀；任意静步即刻达成 70 步官方和棋！
    lose_q69_specs = [
        ("CR_07", False, (9, 1), Rank.TUAN, (9, 0), Rank.PAI,  [(8, 2), (8, 1), (9, 2), (10, 2)]),
        ("CR_08", True,  (9, 1), Rank.TUAN, (9, 0), Rank.PAI,  [(8, 2), (8, 1), (9, 2), (10, 2)]),
        ("CR_09", False, (7, 1), Rank.LV,   (6, 1), Rank.LIAN, [(8, 2), (8, 1), (7, 2), (6, 2)]),
        ("CR_10", True,  (7, 1), Rank.LV,   (6, 1), Rank.LIAN, [(8, 2), (8, 1), (7, 2), (6, 2)]),
        ("CR_11", False, (8, 2), Rank.SHI,  (8, 1), Rank.YING, [(7, 1), (7, 3), (9, 1), (9, 3), (8, 3)]),
        ("CR_12", True,  (8, 2), Rank.SHI,  (8, 1), Rank.YING, [(7, 1), (7, 3), (9, 1), (9, 3), (8, 3)]),
    ]
    for pid, mir, my_p, my_rk, bait_p, bait_rk, quiet_escapes in lose_q69_specs:
        add(
            pid,
            "clock_and_repetition_edge",
            "69/70步绝境规则救命：大劣势下严禁贪吃敌方送死诱饵重置时钟，走任意静步即刻锁定和棋",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                my_p: Piece("r", my_rk, True),
                bait_p: Piece("b", bait_rk, True),
                (2, 0): Piece("b", Rank.SI, True),
                (3, 4): Piece("b", Rank.JUN, True),
                (5, 4): Piece("b", Rank.GONG, True),
            },
            good=[Action("move", my_p, dst) for dst in quiet_escapes],
            bad=[Action("move", my_p, bait_p)],
            quiet=69,
            ply=215,
            mirror=mir,
        )

    # --- 子族 C (CR_13..18)：`quiet = 68` 两步时限破缩营 —— 敌子下一步缩营即满70步判和，必须当回合强吃！ ---
    # `quiet = 68`：若红方走静步 (`quiet->69`)，蓝方营外孤子下一步钻进空行营 (`quiet->70`) 立即判和！
    # 因此红方绝不能走看似占优的逼近静步，必须在第 68 手当场完成吃子/挖雷将时钟归零！
    win_q68_specs = [
        ("CR_13", False, (6, 0), (5, 0), Rank.GONG, Rank.LEI, (4, 2), (3, 2)),
        ("CR_14", True,  (6, 0), (5, 0), Rank.GONG, Rank.LEI, (4, 2), (3, 2)),
        ("CR_15", False, (10, 4), (5, 4), Rank.SI,  Rank.PAI, (3, 1), (2, 1)),
        ("CR_16", True,  (10, 4), (5, 4), Rank.SI,  Rank.PAI, (3, 1), (2, 1)),
        ("CR_17", False, (7, 1), (6, 0), Rank.ZHA,  Rank.LEI, (3, 3), (2, 3)),
        ("CR_18", True,  (7, 1), (6, 0), Rank.ZHA,  Rank.LEI, (3, 3), (2, 3)),
    ]
    for pid, mir, cap_frm, cap_to, cap_rk, tgt_rk, b_runner, b_camp in win_q68_specs:
        add(
            pid,
            "clock_and_repetition_edge",
            "68/70步两步天堑：敌孤子下回合钻营即满70步和棋，大优方必须当回合吃子/破雷重置时钟",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                cap_frm: Piece("r", cap_rk, True),
                cap_to: Piece("b", tgt_rk, True),
                (8, 2): Piece("r", Rank.SI if cap_rk != Rank.SI else Rank.JUN, True),
                (9, 0): Piece("r", Rank.GONG if cap_rk != Rank.GONG else Rank.SHI, True),
                b_runner: Piece("b", Rank.LV, True),    # 下回合一步即可钻入 b_camp 拖满 70 步
            },
            good=[Action("move", cap_frm, cap_to)],
            bad=[
                Action("move", (8, 2), (7, 3)),
                Action("move", (9, 0), (8, 0)),
            ],
            quiet=68,
            ply=188,
            mirror=mir,
        )

    # --- 子族 D (CR_19..24)：`quiet = 67..68` 劣势钻营躲杀 —— 一步入营免战撑过最后2手即判和！ ---
    # 红方严重劣势仅剩单排长/连长在公路上，蓝司令/军长在铁道虎视眈眈，`quiet = 68`！
    # 若红子乱上铁道 (`quiet->69`)，蓝大子一刀吃掉红子将 `quiet` 重置为 `0` 并直接获胜；
    # 唯有一步钻入邻接空行营 (`quiet->69`)，行营内绝对免战，蓝方下回合无子可吃 (`quiet->70`) 强制判和！
    lose_duck_specs = [
        ("CR_19", False, (6, 1), [(7, 1)],         (6, 0), (2, 0)),
        ("CR_20", True,  (6, 1), [(7, 1)],         (6, 0), (2, 0)),
        ("CR_21", False, (8, 1), [(7, 1), (9, 1), (8, 2)], (8, 0), (3, 0)),
        ("CR_22", True,  (8, 1), [(7, 1), (9, 1), (8, 2)], (8, 0), (3, 0)),
        ("CR_23", False, (3, 1), [(2, 1), (4, 1), (3, 2)], (3, 0), (8, 0)),
        ("CR_24", True,  (3, 1), [(2, 1), (4, 1), (3, 2)], (3, 0), (8, 0)),
    ]
    for pid, mir, runner_p, safe_camps, rail_suicide_sq, b_si_p in lose_duck_specs:
        # 红雷置于底线公路 (11,2) 使蓝 (1,4) 工兵无法1步挖雷清零时钟；红排长躲入行营后蓝第70步无子可吃强制判和(0.0)！
        add(
            pid,
            "clock_and_repetition_edge",
            "68/70步钻营免战谋和：劣势孤子一步躲进安全行营即可锁死最后两手判和（严禁上铁道送吃清零时钟）",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (11, 2): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                runner_p: Piece("r", Rank.PAI, True),
                b_si_p: Piece("b", Rank.SI, True),
                (5, 4): Piece("b", Rank.JUN, True),
                (1, 4): Piece("b", Rank.GONG, True),
            },
            good=[Action("move", runner_p, c_sq) for c_sq in safe_camps],
            bad=[Action("move", runner_p, rail_suicide_sq)],
            quiet=68,
            ply=204,
            mirror=mir,
        )

    # --- 子族 E (CR_25..30)：胜势反三次重复变招攻坚 (`seen == 2` 禁入重复格，改走迂回包围线) ---
    # 大优残局中直冲惯性着法已达两次重复 (`avoid_after_moves`)，再走即触发三次重复和棋白丢胜局；
    # 必须识别 `ch36/37` 重复平面与 `avoid` 信号，切换工兵飞轨或副将包抄路线完成收官！
    anti_rep_specs = [
        ("CR_25", False, (5, 0), (4, 0), (10, 4), [(1, 4), (5, 4), (6, 4)], [(5, 0), (2, 0), (5, 0), (3, 0)]),
        ("CR_26", True,  (5, 0), (4, 0), (10, 4), [(1, 4), (5, 4), (6, 4)], [(5, 0), (2, 0), (5, 0), (3, 0)]),
        ("CR_27", False, (6, 0), (5, 0), (9, 4),  [(1, 4), (5, 4), (6, 4)], [(6, 0), (2, 0), (6, 0), (3, 0)]),
        ("CR_28", True,  (6, 0), (5, 0), (9, 4),  [(1, 4), (5, 4), (6, 4)], [(6, 0), (2, 0), (6, 0), (3, 0)]),
        ("CR_29", False, (4, 1), (3, 2), (10, 0), [(1, 0), (5, 0), (6, 0)], [(4, 1), (3, 1), (4, 1), (4, 0)]),
        ("CR_30", True,  (4, 1), (3, 2), (10, 0), [(1, 0), (5, 0), (6, 0)], [(4, 1), (3, 1), (4, 1), (4, 0)]),
    ]
    for pid, mir, si_p, rep_to, gong_p, gong_advs, alt_si in anti_rep_specs:
        rep_mv = Action("move", si_p, rep_to)
        good_mvs = [Action("move", gong_p, gd) for gd in gong_advs] + [
            Action("move", alt_si[0], alt_si[1]),
            Action("move", alt_si[2], alt_si[3]),
        ]
        add(
            pid,
            "clock_and_repetition_edge",
            "胜势反三次重复破僵：识别二次重复警戒平面，拒绝惯性往复和棋并改调工兵/副线包抄",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                si_p: Piece("r", Rank.SI, True),
                gong_p: Piece("r", Rank.GONG, True),
                (2, 1): Piece("b", Rank.PAI, True),
            },
            good=good_mvs,
            bad=[rep_mv],
            avoid_after_moves=[rep_mv],
            quiet=22,
            ply=164,
            mirror=mir,
        )

    return puzzles


def compute_jbs_v2_oracle_scores(
    puzzles: Sequence[TacticalPuzzle],
    oracle_depth: int = 6,
    oracle_ms: int = 400,
    oracle_nnue_path: str = "models/nnue_v2.jnnue",
) -> Dict[str, Dict[Action, float]]:
    """用深层 C++ 专家搜索（固定搭载冻结参考 NNUE v2 + 广义残局库 + 残局威胁延伸）计算每道题参考 EV。

    固定使用 `models/nnue_v2.jnnue`（若存在）作为基准标尺，确保后续升级 `DEFAULT_NNUE_PATH`
    时历史与新候选的 `JBS-v2 Hard` 计分标尺严格不变；计算完毕后恢复默认全局 NNUE。
    """
    import os
    from .nnue import DEFAULT_NNUE_PATH, get_loaded_nnue_path, load_global_nnue_dual

    prev_nnue_path = get_loaded_nnue_path()
    if os.path.isfile(oracle_nnue_path):
        load_global_nnue_dual(oracle_nnue_path)
    else:
        ensure_default_nnue_loaded()
    try:
        eng = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.40), seed=2026)
        oracle_map: Dict[str, Dict[Action, float]] = {}
        for pz in puzzles:
            eng.tt.clear()
            eng.qtt.clear()
            eng.killers = [[None, None] for _ in range(64)]
            eng.history.clear()
            _, _, stats = eng.search(
                pz.state,
                max_depth=oracle_depth,
                time_limit_ms=oracle_ms,
                avoid=pz.avoid_keys or None,
                exact_root_scores=True,
            )
            sc_dict: Dict[Action, float] = {}
            for act, sc in stats.root_scores:
                if pz.avoid_keys and position_key(pz.state.apply(act)) in pz.avoid_keys:
                    sc_dict[act] = 0.0
                else:
                    sc_dict[act] = max(-300.0, min(300.0, float(sc)))
            oracle_map[pz.puzzle_id] = sc_dict
        return oracle_map
    finally:
        restore_target = prev_nnue_path or DEFAULT_NNUE_PATH
        if restore_target and os.path.isfile(restore_target):
            load_global_nnue_dual(restore_target)


def evaluate_jbs_v2_hard(
    agent: JBSAgentAdapter,
    puzzles: Optional[Sequence[TacticalPuzzle]] = None,
    oracle_map: Optional[Dict[str, Dict[Action, float]]] = None,
) -> Dict[str, Any]:
    """在 90 道 JBS-v2 Hard 高难题库上评测单个引擎（采用严格高难计分曲线）。"""
    puzzles = list(puzzles) if puzzles is not None else build_jbs_v2_hard_puzzles()
    if oracle_map is None:
        oracle_map = compute_jbs_v2_oracle_scores(puzzles)

    t0 = time.perf_counter()
    dim_buckets: Dict[str, List[Dict[str, Any]]] = {d: [] for d in JBS_V2_DIMENSIONS}
    details: List[Dict[str, Any]] = []

    for pz in puzzles:
        scored = agent.choose_actions(
            pz.state,
            topn=3,
            avoid=pz.avoid_keys or None,
            history_counts=pz.history_counts or None,
        )
        top_acts = [a for a, _ in scored]
        top1 = top_acts[0]
        is_top1 = top1 in pz.good_actions
        is_top3 = any(a in pz.good_actions for a in top_acts[:3])
        is_blunder = top1 in pz.bad_actions

        osc = oracle_map.get(pz.puzzle_id, {})
        best_good_ev = max((osc.get(g, 0.0) for g in pz.good_actions), default=0.0)
        chosen_ev = osc.get(top1, best_good_ev)
        ev_regret = 0.0 if is_top1 else max(0.0, min(150.0, best_good_ev - chosen_ev))

        # JBS-v2 Hard 采用更严苛的分档，防止靠 Top-3 混高分掩盖真实推理短板
        if is_top1:
            pts = 100.0
        elif is_blunder:
            pts = 0.0
        elif is_top3:
            pts = 55.0
        elif ev_regret <= 5.0:
            pts = 40.0
        else:
            pts = 10.0

        rec = {
            "id": pz.puzzle_id,
            "dimension": pz.dimension,
            "title": pz.title,
            "chosen": str(top1),
            "top3": [str(a) for a in top_acts[:3]],
            "good": [str(a) for a in sorted(pz.good_actions, key=str)],
            "score": pts,
            "top1_hit": is_top1,
            "top3_hit": is_top3,
            "blunder": is_blunder,
            "ev_regret": round(ev_regret, 2),
        }
        details.append(rec)
        dim_buckets[pz.dimension].append(rec)

    elapsed = time.perf_counter() - t0
    n_total = max(1, len(details))
    dim_summary: Dict[str, Dict[str, Any]] = {}
    for dim_key, dim_cn in JBS_V2_DIMENSIONS.items():
        items = dim_buckets[dim_key]
        m = max(1, len(items))
        dim_summary[dim_key] = {
            "name_cn": dim_cn,
            "count": len(items),
            "score_100": round(sum(x["score"] for x in items) / m, 2),
            "top1_rate": round(sum(1 for x in items if x["top1_hit"]) / m, 4),
            "top3_rate": round(sum(1 for x in items if x["top3_hit"]) / m, 4),
            "blunder_rate": round(sum(1 for x in items if x["blunder"]) / m, 4),
            "mean_ev_regret": round(sum(x["ev_regret"] for x in items) / m, 2),
        }

    missed = [d for d in details if not d["top1_hit"]]
    return {
        "benchmark": "JBS-v2-Hard-90",
        "agent": agent.name,
        "total_puzzles": len(details),
        "elapsed_sec": round(elapsed, 2),
        "overall_score_100": round(sum(x["score"] for x in details) / n_total, 2),
        "top1_rate": round(sum(1 for x in details if x["top1_hit"]) / n_total, 4),
        "top3_rate": round(sum(1 for x in details if x["top3_hit"]) / n_total, 4),
        "blunder_rate": round(sum(1 for x in details if x["blunder"]) / n_total, 4),
        "mean_ev_regret": round(sum(x["ev_regret"] for x in details) / n_total, 2),
        "dimensions": dim_summary,
        "missed_puzzles": missed,
        "details": details,
    }
