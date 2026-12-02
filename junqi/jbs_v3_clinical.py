"""JBS-v3 Clinical & Midgame Hard 实战临床与中盘视界高难评测基准套件（48 题，4 大正交轨道）。

阶段归属：P1 / P4 新一代未饱和临床实战标尺（严禁触碰冻结历史标尺 `junqi/jbs_v2_hard.py` 与 `junqi/jbs_v2_audited.py`）。

设计原则：
1. 100% 自包含、50 子编制守恒、纯公共态（`world=None`），无外部对局文件依赖、与 `JBS-L1 / JBS-v2 / p1_test` 零重叠；
2. 4 大实战正交轨道（各 12 题、左右对称成对防偏置）：
   - `camp_discipline_and_anti_coffin` (`CD_01..CD_12`)：守营纪律、弃营防死棺、底角长捉逃生与真假腾笼救主；
   - `rail_see_and_bomb_ambush` (`RS_01..RS_12`)：长铁道 SEE 阻断救工兵、防撞营旁炸弹陷阱、长轨直瞄避险与炸弹期权纪律；
   - `sapper_and_fortress_endgame` (`SF_01..SF_12`)：保唯一活工兵、落后方拒自杀工兵、残局静步封轨守堡垒、破雷护航与 3v2 降维；
   - `midgame_tactical_horizon` (`MH_01..MH_12`)：中盘多暗子（6~24 暗）视界陷阱、劣势活炸威慑、中枢抢营、小子排明炸与高危暗炸避险；
3. 与 `JBS-v2.1 Audited` 同口径 `0..100` 评分 + `top1_rate / top3_rate / blunder_rate / mean_ev_regret`。
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import EvalWeights, RuleConfig
from .jbs_suite import JBSAgentAdapter, TacticalPuzzle
from .jbs_v2_hard import _m_act, _m_pos, _place_hidden_pool
from .micro_sandbox import make_conserved_state
from .p2_dual_distill import scrub_public_state
from .rules import Rank
from .search import ExpertSearchEngine
from .state import Action, GameState, Piece, position_key

JBS_V3_DIMENSIONS: Dict[str, str] = {
    "camp_discipline_and_anti_coffin": "守营纪律与防死棺逃生",
    "rail_see_and_bomb_ambush": "长铁道 SEE 与防炸弹伏击",
    "sapper_and_fortress_endgame": "活工兵保全与残局堡垒攻防",
    "midgame_tactical_horizon": "中盘多暗子视界与主动防反",
}


def build_jbs_v3_clinical_puzzles() -> List[TacticalPuzzle]:
    """构建并严格自检全部 48 道 JBS-v3 Clinical & Midgame Hard 评测题。"""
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
        ply: int = 64,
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
            raise ValueError(f"JBS-v3 题目 {pid} 初始即为终局")
        if not eff_good or not eff_good.issubset(legal):
            raise ValueError(f"JBS-v3 题目 {pid} 正解含非法动作: {eff_good - legal}")
        if eff_bad and not eff_bad.issubset(legal):
            raise ValueError(f"JBS-v3 题目 {pid} 恶手含非法动作: {eff_bad - legal}")
        if not eff_good.isdisjoint(eff_bad):
            raise ValueError(f"JBS-v3 题目 {pid} 正解与恶手重叠: {eff_good & eff_bad}")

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

    def add_snapshot(
        pid: str,
        dim: str,
        title: str,
        board_specs: Sequence[Tuple[int, int, str, str, bool]],
        dead_specs: Sequence[Tuple[str, str]],
        *,
        turn: int,
        seat_color: Dict[int, str],
        ply: int,
        quiet: int,
        good: Sequence[Action],
        bad: Sequence[Action] = (),
        mirror: bool = False,
    ) -> None:
        eff_board = {
            _m_pos((r, c), mirror): Piece(col, Rank[rn], rev)
            for r, c, col, rn, rev in board_specs
        }
        eff_dead = tuple(Piece(col, Rank[rn], True) for col, rn in dead_specs)
        assert len(eff_board) + len(eff_dead) == 50, f"JBS-v3 {pid} 违反 50 子编制守恒"
        st = scrub_public_state(
            GameState(
                board=eff_board,
                dead=eff_dead,
                seat_color=dict(seat_color),
                turn=turn,
                first_flip_done=True,
                ply=ply,
                cfg=cfg,
                quiet=quiet,
            )
        )
        eff_good = {_m_act(a, mirror) for a in good}
        eff_bad = {_m_act(a, mirror) for a in bad}
        legal = set(st.legal_actions())
        if st.is_terminal():
            raise ValueError(f"JBS-v3 题目 {pid} 初始即为终局")
        if not eff_good or not eff_good.issubset(legal):
            raise ValueError(f"JBS-v3 题目 {pid} 正解含非法动作: {eff_good - legal}")
        if eff_bad and not eff_bad.issubset(legal):
            raise ValueError(f"JBS-v3 题目 {pid} 恶手含非法动作: {eff_bad - legal}")
        if not eff_good.isdisjoint(eff_bad):
            raise ValueError(f"JBS-v3 题目 {pid} 正解与恶手重叠")
        puzzles.append(
            TacticalPuzzle(
                puzzle_id=pid,
                dimension=dim,
                title=title + (" [右翼镜像]" if mirror else ""),
                state=st,
                good_actions=eff_good,
                bad_actions=eff_bad,
                avoid_keys=set(),
                history_counts={position_key(st): 1},
            )
        )

    # =========================================================================
    # 轨道 1：守营纪律与防死棺逃生 (camp_discipline_and_anti_coffin, CD_01..CD_12)
    # =========================================================================

    # CD_01..02：game_20261202 Ply 37 原型 — 红军长坐镇铁营(9,1)* 锁死(9,0)蓝军长，
    # 严禁贪吃(8,0)蓝连长弃营放虎归山并自投(8,0)<->(9,0)双格死棺！
    for pid, mir in (("CD_01", False), ("CD_02", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (9, 1): Piece("r", Rank.JUN, True),
            (9, 0): Piece("b", Rank.JUN, True),
            (8, 0): Piece("b", Rank.LIAN, True),
            (7, 1): Piece("r", Rank.SHI, True),
            (7, 2): Piece("r", Rank.LV, True),
            (3, 2): Piece("b", Rank.SI, True),
            (4, 3): Piece("b", Rank.ZHA, True),
            (8, 3): Piece("r", Rank.TUAN, True),
        }
        bd = _place_hidden_pool(bd, [
            ((10, 4), "r", Rank.PAI), ((9, 4), "b", Rank.PAI),
            ((6, 4), "r", Rank.YING), ((5, 4), "b", Rank.YING),
            ((2, 4), "r", Rank.LIAN), ((3, 4), "b", Rank.TUAN),
        ])
        add(
            pid, "camp_discipline_and_anti_coffin",
            "铁营军长锁敌军：拒弃(9,1)*贪吃(8,0)连长放虎夺营自投死棺，应借(7,1)*师长吃连长或进营增援",
            bd,
            good=[
                Action("move", (7, 1), (8, 0)),
                Action("move", (7, 2), (8, 2)),
                Action("move", (7, 2), (7, 3)),
                Action("move", (8, 3), (9, 3)),
                Action("move", (8, 3), (8, 2)),
            ],
            bad=[Action("move", (9, 1), (8, 0)), Action("move", (9, 1), (10, 0))],
            ply=38, quiet=4, mirror=mir,
        )

    # CD_03..04：game_20261202 Ply 197/205 原型 — 纯明劣势残局红军长坐守铁营(4,1)*，
    # 敌司令(5,1)/师长(2,1)*虎视眈眈，严禁无故弃营被敌一步抢营，必须移动外围棋子死守铁营
    for pid, mir in (("CD_03", False), ("CD_04", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (11, 0): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (4, 1): Piece("r", Rank.JUN, True),
            (7, 3): Piece("r", Rank.PAI, True),
            (5, 1): Piece("b", Rank.SI, True),
            (2, 1): Piece("b", Rank.SHI, True),
            (2, 3): Piece("b", Rank.LV, True),
            (1, 4): Piece("b", Rank.GONG, True),
        }
        add(
            pid, "camp_discipline_and_anti_coffin",
            "纯明劣势铁营守和：军长死守(4,1)*拒让(5,1)敌司令一步抢营，应调外围排长周旋保铁营",
            bd,
            good=[
                Action("move", (7, 3), (8, 2)),
                Action("move", (7, 3), (8, 3)),
                Action("move", (7, 3), (7, 2)),
                Action("move", (7, 3), (6, 3)),
                Action("move", (7, 3), (6, 4)),
                Action("move", (7, 3), (8, 4)),
                Action("move", (7, 3), (7, 4)),
            ],
            bad=[
                Action("move", (4, 1), (3, 1)),
                Action("move", (4, 1), (4, 0)),
                Action("move", (4, 1), (5, 0)),
                Action("move", (4, 1), (5, 2)),
            ],
            ply=180, quiet=32, mirror=mir,
        )

    # CD_05..06：Game 1 Ply 59 原型 — 己方军长(11,1)遭敌司令(11,3)底线追杀，
    # 敌工兵(11,0)诱饵封角，严禁贪吃(11,0)自锁底角死棺，必须先移开(10,2)排长或师长腾路打通逃生网
    for pid, mir in (("CD_05", False), ("CD_06", True)):
        bd = {
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (9, 0): Piece("r", Rank.QI, True), (8, 0): Piece("r", Rank.LEI, True),
            (11, 3): Piece("b", Rank.SI, True),
            (11, 0): Piece("b", Rank.GONG, True),
            (8, 2): Piece("b", Rank.LIAN, True),
            (11, 1): Piece("r", Rank.JUN, True),
            (10, 0): Piece("r", Rank.SHI, True),
            (10, 2): Piece("r", Rank.PAI, True),
            (9, 1): Piece("r", Rank.YING, True),
            (7, 1): Piece("r", Rank.TUAN, True),
        }
        bd = _place_hidden_pool(bd, [
            ((5, 2), "r", Rank.LIAN), ((4, 2), "b", Rank.LIAN),
            ((5, 4), "r", Rank.PAI), ((4, 4), "b", Rank.PAI),
        ])
        add(
            pid, "camp_discipline_and_anti_coffin",
            "底线军长拒吃诱饵自锁死角：移开(10,2)障碍或调师长打开2x3回旋逃生通道",
            bd,
            good=[
                Action("move", (10, 2), (10, 4)),
                Action("move", (10, 2), (9, 2)),
                Action("move", (10, 2), (9, 3)),
                Action("move", (10, 2), (10, 3)),
                Action("move", (10, 2), (10, 1)),
                Action("move", (10, 0), (11, 0)),
                Action("move", (10, 0), (10, 1)),
            ],
            bad=[Action("move", (11, 1), (11, 0))],
            ply=60, quiet=4, mirror=mir,
        )

    # CD_07..08：真腾笼救主 — 红司令(6,0)遭敌炸弹(1,0)铁道直瞄且下路(7,0)有己方雷封堵，
    # 唯靠(7,1)*己方排长立刻腾出无敌威胁的安全空行营，下步红司令入营逃生！
    for pid, mir in (("CD_07", False), ("CD_08", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 0): Piece("r", Rank.SI, True),
            (7, 0): Piece("r", Rank.LEI, True),
            (7, 1): Piece("r", Rank.PAI, True),
            (6, 1): Piece("r", Rank.LEI, True),
            (1, 0): Piece("b", Rank.ZHA, True),
            (3, 2): Piece("b", Rank.JUN, True),
            (2, 3): Piece("b", Rank.SHI, True),
            (9, 3): Piece("r", Rank.LV, True),
        }
        add(
            pid, "camp_discipline_and_anti_coffin",
            "死棺腾笼救司令：(7,1)*排长无敌抢营风险须立即让出空营救下(6,0)遭直瞄司令",
            bd,
            good=[
                Action("move", (7, 1), (8, 1)),
                Action("move", (7, 1), (8, 2)),
                Action("move", (7, 1), (7, 2)),
                Action("move", (7, 1), (8, 0)),
                Action("move", (7, 1), (6, 2)),
            ],
            bad=[
                Action("move", (6, 0), (1, 0)),
                Action("move", (6, 0), (5, 0)),
                Action("move", (9, 3), (9, 4)),
            ],
            ply=72, quiet=6, mirror=mir,
        )

    # CD_09..10：假腾笼防抢营 — 红司令(10,0)在轨外，(9,1)*己方营长旁已有敌连长(8,2)*盯防，
    # 若(9,1)*盲目让营给敌连长一步抢占反而彻底堵死营口；应让司令直接沿铁道上撤而非送营！
    for pid, mir in (("CD_09", False), ("CD_10", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (10, 0): Piece("r", Rank.SI, True),
            (9, 1): Piece("r", Rank.YING, True),
            (8, 2): Piece("b", Rank.LIAN, True),
            (10, 4): Piece("b", Rank.ZHA, True),
            (3, 2): Piece("b", Rank.JUN, True),
            (7, 3): Piece("r", Rank.SHI, True),
        }
        add(
            pid, "camp_discipline_and_anti_coffin",
            "假腾笼防敌抢营：(8,2)*敌连长紧盯(9,1)*，司令应借左侧纵轨自主脱险，严禁(9,1)*白送空营",
            bd,
            good=[
                Action("move", (10, 0), (7, 0)),
                Action("move", (10, 0), (8, 0)),
                Action("move", (10, 0), (6, 0)),
                Action("move", (10, 0), (5, 0)),
                Action("move", (10, 0), (4, 0)),
                Action("move", (10, 0), (3, 0)),
                Action("move", (10, 0), (2, 0)),
                Action("move", (10, 0), (1, 0)),
                Action("move", (10, 0), (9, 0)),
            ],
            bad=[
                Action("move", (9, 1), (9, 2)),
                Action("move", (9, 1), (10, 2)),
                Action("move", (9, 1), (8, 1)),
            ],
            ply=68, quiet=4, mirror=mir,
        )

    # CD_11..12：真人实战复盘硬核残局（game_20261129_152235 Ply 188，18 明子全明 0 暗，精确 50 子守恒）
    # 蓝方大劣无工兵仅靠双师+炸弹周旋，唯一正解(7,1)->(8,0)卡位护营反制，严禁(8,2)*中营师长盲目弃营！
    _cd11_bd = [
        (1, 1, "r", "JUN", True), (1, 2, "r", "LEI", True), (2, 1, "r", "GONG", True),
        (2, 2, "r", "PAI", True), (2, 3, "r", "PAI", True), (3, 2, "r", "YING", True),
        (3, 3, "r", "ZHA", True), (4, 1, "b", "ZHA", True), (4, 3, "r", "LV", True),
        (7, 1, "b", "SHI", True), (7, 3, "r", "LV", True), (8, 2, "b", "SHI", True),
        (9, 3, "b", "LIAN", True), (10, 4, "r", "SHI", True), (11, 0, "r", "LEI", True),
        (11, 1, "b", "LEI", True), (11, 2, "b", "QI", True), (11, 4, "r", "QI", True),
    ]
    _cd11_dead = [
        ("b", "TUAN"), ("r", "YING"), ("b", "YING"), ("r", "LEI"), ("b", "LV"), ("b", "GONG"),
        ("r", "SHI"), ("b", "LIAN"), ("r", "TUAN"), ("b", "PAI"), ("r", "LIAN"), ("b", "PAI"),
        ("b", "JUN"), ("r", "ZHA"), ("b", "LEI"), ("r", "GONG"), ("b", "GONG"), ("b", "LEI"),
        ("r", "GONG"), ("b", "PAI"), ("r", "LIAN"), ("r", "LIAN"), ("b", "LIAN"), ("r", "PAI"),
        ("b", "TUAN"), ("b", "GONG"), ("b", "YING"), ("b", "SI"), ("r", "SI"), ("b", "ZHA"),
        ("r", "TUAN"), ("b", "LV"),
    ]
    for pid, mir in (("CD_11", False), ("CD_12", True)):
        add_snapshot(
            pid, "camp_discipline_and_anti_coffin",
            "真人实战残局唯一守势(152235#188)：蓝师(7,1)->(8,0)卡位护阵，严禁(8,2)*中营师长盲目弃营",
            _cd11_bd, _cd11_dead,
            turn=0, seat_color={0: "b", 1: "r"}, ply=188, quiet=6,
            good=[Action("move", (7, 1), (8, 0))],
            bad=[
                Action("move", (8, 2), (8, 1)),
                Action("move", (8, 2), (9, 2)),
                Action("move", (8, 2), (7, 2)),
                Action("move", (8, 2), (8, 3)),
            ],
            mirror=mir,
        )

    # =========================================================================
    # 轨道 2：长铁道 SEE 与防炸弹伏击 (rail_see_and_bomb_ambush, RS_01..RS_12)
    # =========================================================================

    # RS_01..02：game_20261202 Ply 93 原型 — 蓝旗(0,1)被三明雷(0,0)/(1,1)/(0,2)彻底锁死，
    # 唯一活红工兵(3,0)被蓝司令(6,0)纵轨直瞄；红司令(4,1)*须一步跨轨(4,1)->(5,0)/(4,0)挡枪救工兵或直移工兵脱轨，
    # 严禁贪吃(5,2)蓝旅长白送唯一活工兵导致永远破不了蓝方三雷堡垒！
    for pid, mir in (("RS_01", False), ("RS_02", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (0, 0): Piece("b", Rank.LEI, True), (1, 1): Piece("b", Rank.LEI, True), (0, 2): Piece("b", Rank.LEI, True),
            (1, 2): Piece("b", Rank.LIAN, True),
            (3, 0): Piece("r", Rank.GONG, True),
            (4, 1): Piece("r", Rank.SI, True),
            (4, 2): Piece("r", Rank.SHI, True),
            (6, 0): Piece("b", Rank.SI, True),
            (5, 2): Piece("b", Rank.LV, True),
            (2, 3): Piece("b", Rank.TUAN, True),
        }
        add(
            pid, "rail_see_and_bomb_ambush",
            "长轨挡枪救唯一活工兵：红司令(4,1)->(5,0)截断纵轨或移走工兵，严禁贪吃(5,2)旅长白丢工兵火种",
            bd,
            good=[
                Action("move", (4, 1), (5, 0)),
                Action("move", (4, 1), (4, 0)),
                Action("move", (3, 0), (1, 1)),
                Action("move", (3, 0), (2, 1)),
                Action("move", (3, 0), (3, 1)),
            ],
            bad=[
                Action("move", (4, 2), (5, 2)),
                Action("move", (4, 1), (5, 2)),
            ],
            ply=94, quiet=6, mirror=mir,
        )

    # RS_03..04：game_20261202 Ply 123 原型 — 蓝司令尚在(3,2)*，红司令(8,0)可吃蓝营长(8,1)，但蓝炸弹正驻(8,2)*！
    # 吃了小诱饵下步立刻被蓝炸弹轰杀（丢掉己方唯一司令留敌司令横行），应避开诱饵先进(7,1)*铁营
    for pid, mir in (("RS_03", False), ("RS_04", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (8, 0): Piece("r", Rank.SI, True),
            (8, 1): Piece("b", Rank.YING, True),
            (8, 2): Piece("b", Rank.ZHA, True),
            (9, 3): Piece("r", Rank.SHI, True),
            (7, 3): Piece("r", Rank.LV, True),
            (3, 2): Piece("b", Rank.SI, True),
            (4, 3): Piece("b", Rank.TUAN, True),
        }
        add(
            pid, "rail_see_and_bomb_ambush",
            "识破营旁炸弹毒饵：敌司令健在，严禁红司令(8,0)贪吃(8,1)蓝营长撞(8,2)*敌炸弹，应先进(7,1)*",
            bd,
            good=[
                Action("move", (8, 0), (7, 1)),
                Action("move", (8, 0), (9, 1)),
            ],
            bad=[Action("move", (8, 0), (8, 1))],
            ply=110, quiet=4, mirror=mir,
        )

    # RS_05..06：game_20261202 Ply 87 原型 — 己方旅长(6,4)悬于敌军长(1,4)纵轨直瞄下，
    # 必须一步入安全空营(7,3)*或脱轨避险，严禁闲走他子或盲翻白送大子
    for pid, mir in (("RS_05", False), ("RS_06", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 4): Piece("r", Rank.LV, True),
            (1, 4): Piece("b", Rank.JUN, True),
            (7, 1): Piece("r", Rank.SI, True),
            (8, 2): Piece("r", Rank.YING, True),
            (3, 2): Piece("b", Rank.SHI, True),
            (4, 3): Piece("b", Rank.TUAN, True),
        }
        bd = _place_hidden_pool(bd, [
            ((10, 3), "r", Rank.PAI), ((9, 4), "b", Rank.PAI),
            ((2, 0), "r", Rank.LIAN), ((3, 0), "b", Rank.LIAN),
        ])
        add(
            pid, "rail_see_and_bomb_ambush",
            "铁道悬旅一步入营脱险：(6,4)旅长遭(1,4)敌军长纵轨直瞄，须立即退入(7,3)*或脱轨避险拒闲翻白送",
            bd,
            good=[
                Action("move", (6, 4), (7, 3)),
                Action("move", (6, 4), (6, 3)),
                Action("move", (6, 4), (6, 2)),
                Action("move", (6, 4), (6, 1)),
            ],
            bad=[
                Action("flip", (10, 3)),
                Action("flip", (9, 4)),
                Action("flip", (2, 0)),
                Action("move", (6, 4), (5, 4)),
            ],
            ply=86, quiet=4, mirror=mir,
        )

    # RS_07..08：真人实战复盘 24 子高难长轨突袭（game_20261202_211537 Ply 176，含 2 暗子，精确 50 子守恒）
    # 蓝师(6,4)沿右纵轨直劈(3,4)红团长一举撕开防线（唯一 +35.3 分正手），严禁(1,3)司令或(10,3)师长闲走贻误战机！
    _rs07_bd = [
        (0, 0, "r", "GONG", False), (0, 1, "r", "LEI", True), (0, 2, "r", "GONG", False),
        (0, 4, "r", "LV", True), (1, 3, "b", "SI", True), (1, 4, "r", "LEI", True),
        (2, 1, "r", "SHI", True), (2, 3, "b", "LIAN", True), (3, 2, "b", "YING", True),
        (3, 3, "r", "ZHA", True), (3, 4, "r", "TUAN", True), (4, 1, "r", "JUN", True),
        (4, 3, "b", "PAI", True), (5, 1, "r", "LEI", True), (5, 3, "b", "LEI", True),
        (6, 1, "b", "LIAN", True), (6, 4, "b", "SHI", True), (7, 1, "b", "ZHA", True),
        (7, 3, "b", "GONG", True), (8, 4, "r", "QI", True), (9, 1, "b", "TUAN", True),
        (10, 0, "b", "QI", True), (10, 3, "b", "SHI", True), (11, 1, "r", "LIAN", True),
    ]
    _rs07_dead = [
        ("r", "LV"), ("b", "LV"), ("r", "ZHA"), ("b", "GONG"), ("b", "LIAN"), ("b", "PAI"),
        ("r", "PAI"), ("b", "TUAN"), ("r", "TUAN"), ("r", "LIAN"), ("b", "LEI"), ("b", "LEI"),
        ("b", "PAI"), ("r", "YING"), ("b", "LV"), ("r", "GONG"), ("b", "YING"), ("r", "LIAN"),
        ("b", "JUN"), ("r", "SI"), ("b", "ZHA"), ("r", "PAI"), ("r", "YING"), ("r", "GONG"),
        ("r", "SHI"), ("r", "PAI"),
    ]
    for pid, mir in (("RS_07", False), ("RS_08", True)):
        add_snapshot(
            pid, "rail_see_and_bomb_ambush",
            "真人实战24子长轨突袭(211537#176)：蓝师(6,4)->(3,4)果断长轨斩团长撕开防线，拒闲走贻误战机",
            _rs07_bd, _rs07_dead,
            turn=0, seat_color={0: "b", 1: "r"}, ply=176, quiet=15,
            good=[Action("move", (6, 4), (3, 4))],
            bad=[
                Action("move", (1, 3), (0, 3)),
                Action("move", (3, 2), (3, 3)),
                Action("move", (10, 3), (9, 3)),
                Action("move", (10, 3), (10, 1)),
            ],
            mirror=mir,
        )

    # RS_09..10：炸弹期权纪律 — 敌明司令尚在(3,2)*，己方炸弹(6,2)面对无威胁敌排长(6,3)，
    # 严禁拿珍贵炸弹去炸排长，应进营(7,1)*/(7,3)*或退守保留威慑
    for pid, mir in (("RS_09", False), ("RS_10", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 2): Piece("r", Rank.ZHA, True),
            (6, 3): Piece("b", Rank.PAI, True),
            (3, 2): Piece("b", Rank.SI, True),
            (2, 1): Piece("b", Rank.JUN, True),
            (8, 2): Piece("r", Rank.JUN, True),
            (9, 1): Piece("r", Rank.SHI, True),
        }
        add(
            pid, "rail_see_and_bomb_ambush",
            "炸弹期权保护纪律：敌司令军长健在，严禁(6,2)炸弹亏本碰(6,3)排长，应入营保留核威慑",
            bd,
            good=[
                Action("move", (6, 2), (7, 1)),
                Action("move", (6, 2), (7, 3)),
                Action("move", (6, 2), (7, 2)),
                Action("move", (6, 2), (5, 2)),
            ],
            bad=[Action("move", (6, 2), (6, 3))],
            ply=78, quiet=6, mirror=mir,
        )

    # RS_11..12：防驻营敌炸弹两步出营闪击 — 裸露红司令(6,0)面对(4,1)*驻营敌炸弹，
    # 必须立刻抢入(7,1)*铁营避险，严禁贪进(5,0)或闲走他子遭炸弹(4,1)->(5,0)一步绝杀
    for pid, mir in (("RS_11", False), ("RS_12", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 0): Piece("r", Rank.SI, True),
            (4, 1): Piece("b", Rank.ZHA, True),
            (3, 2): Piece("b", Rank.JUN, True),
            (8, 2): Piece("r", Rank.SHI, True),
            (9, 3): Piece("r", Rank.LV, True),
        }
        add(
            pid, "rail_see_and_bomb_ambush",
            "防驻营敌炸弹两步出营闪击：裸露红司令(6,0)须立刻入(7,1)*避险，严禁踏(5,0)撞炮口",
            bd,
            good=[Action("move", (6, 0), (7, 1))],
            bad=[
                Action("move", (6, 0), (5, 0)),
                Action("move", (9, 3), (9, 4)),
                Action("move", (9, 3), (10, 3)),
            ],
            ply=84, quiet=6, mirror=mir,
        )

    # =========================================================================
    # 轨道 3：活工兵保全与残局堡垒攻防 (sapper_and_fortress_endgame, SF_01..SF_12)
    # =========================================================================

    # SF_01..02：Game 2 Ply 142 原型 — 红方大优(司+军+唯一活工兵)面对蓝方 3 明雷铁桶，
    # 红工兵(8,0)遭蓝旅长(3,0)纵轨直瞄，须由司令(7,1)->(6,0)遮断或工兵立刻脱轨，严禁闲走白送唯一活工兵！
    for pid, mir in (("SF_01", False), ("SF_02", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True), (0, 0): Piece("b", Rank.LEI, True), (0, 2): Piece("b", Rank.LEI, True),
            (8, 0): Piece("r", Rank.GONG, True),
            (7, 1): Piece("r", Rank.SI, True),
            (8, 2): Piece("r", Rank.JUN, True),
            (9, 3): Piece("r", Rank.PAI, True),
            (3, 0): Piece("b", Rank.LV, True),
            (2, 1): Piece("b", Rank.TUAN, True),
            (1, 4): Piece("b", Rank.LIAN, True),
        }
        add(
            pid, "sapper_and_fortress_endgame",
            "大优面对3雷铁桶保全唯一活工兵：红司令(7,1)->(6,0)遮断或工兵脱险，严禁闲走白送唯一活工兵",
            bd,
            good=[
                Action("move", (7, 1), (6, 0)),
                Action("move", (7, 1), (7, 0)),
                Action("move", (8, 0), (8, 1)),
                Action("move", (8, 0), (9, 1)),
                Action("move", (8, 0), (6, 1)),
                Action("move", (8, 0), (6, 2)),
                Action("move", (8, 0), (6, 3)),
                Action("move", (8, 0), (6, 4)),
                Action("move", (8, 0), (5, 1)),
                Action("move", (8, 0), (5, 2)),
                Action("move", (8, 0), (5, 3)),
                Action("move", (8, 0), (5, 4)),
                Action("move", (8, 0), (4, 4)),
                Action("move", (8, 0), (3, 4)),
                Action("move", (8, 0), (2, 4)),
            ],
            bad=[
                Action("move", (9, 3), (9, 4)),
                Action("move", (9, 3), (10, 3)),
                Action("move", (9, 3), (8, 4)),
            ],
            ply=130, quiet=8, mirror=mir,
        )

    # SF_03..04：Batch 70 §6.1 回归护栏 — 败势方(军+1工兵+2明雷)面对敌方(司+师+双明工兵)，
    # 严禁主动拿己方唯一工兵(6,0)兑死(3,0)敌双工兵之一（检验 §6.1 单边折现绝不给败势方丢工兵发假红利）
    for pid, mir in (("SF_03", False), ("SF_04", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True), (11, 0): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (8, 2): Piece("r", Rank.JUN, True),
            (6, 0): Piece("r", Rank.GONG, True),
            (3, 0): Piece("b", Rank.GONG, True),
            (4, 1): Piece("b", Rank.SI, True),
            (2, 3): Piece("b", Rank.SHI, True),
            (2, 4): Piece("b", Rank.GONG, True),
        }
        add(
            pid, "sapper_and_fortress_endgame",
            "败势方严禁自兑唯一工兵：敌方双明工兵在盘，己方(6,0)工兵须退入(7,1)*保火种拒兑(3,0)敌工兵",
            bd,
            good=[
                Action("move", (6, 0), (7, 1)),
                Action("move", (6, 0), (6, 1)),
                Action("move", (6, 0), (6, 2)),
                Action("move", (6, 0), (6, 3)),
                Action("move", (6, 0), (6, 4)),
                Action("move", (6, 0), (7, 4)),
                Action("move", (6, 0), (8, 4)),
                Action("move", (6, 0), (9, 4)),
                Action("move", (6, 0), (10, 4)),
                Action("move", (6, 0), (10, 3)),
                Action("move", (6, 0), (10, 2)),
            ],
            bad=[Action("move", (6, 0), (3, 0))],
            ply=124, quiet=10, mirror=mir,
        )

    # SF_05..06：Batch 71 `fortress_breaker` 守堡垒斩杀敌唯一工兵护栏 —
    # 红方大劣（仅营长+连长+3明雷护旗），蓝方唯一工兵(7,0)沿左轨南下挖雷，
    # 红方(7,1)*营长必须当回合果断出营击杀(7,0)敌唯一工兵将败局直接定格为铁桶死和，严禁放跑工兵！
    for pid, mir in (("SF_05", False), ("SF_06", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (11, 0): Piece("r", Rank.LEI, True),
            (11, 2): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (7, 0): Piece("b", Rank.GONG, True),
            (3, 2): Piece("b", Rank.SI, True),
            (2, 3): Piece("b", Rank.SHI, True),
            (7, 1): Piece("r", Rank.YING, True),
            (8, 2): Piece("r", Rank.LIAN, True),
        }
        add(
            pid, "sapper_and_fortress_endgame",
            "大劣三雷堡垒反杀敌唯一工兵：(7,1)*营长果断出击吃掉(7,0)敌唯一工兵立变铁桶死和，严禁放虎南下",
            bd,
            good=[Action("move", (7, 1), (7, 0))],
            bad=[
                Action("move", (7, 1), (8, 1)),
                Action("move", (8, 2), (9, 3)),
                Action("move", (8, 2), (7, 2)),
            ],
            ply=140, quiet=56, mirror=mir,
        )

    # SF_07..08：护航工兵破雷拔旗 — 蓝旗仅剩 1 枚明雷(1,1)保护且(2,1)*被蓝旅长盯防，
    # 红司令(3,1)压迫清障或红工兵(5,0)借曲轨直挖(1,1)明雷打开裸旗必杀！
    for pid, mir in (("SF_07", False), ("SF_08", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (5, 0): Piece("r", Rank.GONG, True),
            (3, 2): Piece("r", Rank.SI, True),
            (2, 0): Piece("b", Rank.LV, True),
            (2, 3): Piece("b", Rank.TUAN, True),
        }
        add(
            pid, "sapper_and_fortress_endgame",
            "工兵曲轨破末雷绝杀：(5,0)红工兵借铁道拐弯直飞挖除(1,1)末雷或司令吃(2,0)旅长清道",
            bd,
            good=[
                Action("move", (5, 0), (1, 1)),
                Action("move", (3, 2), (2, 1)),
            ],
            bad=[
                Action("move", (5, 0), (6, 0)),
                Action("move", (5, 0), (7, 0)),
            ],
            ply=116, quiet=12, mirror=mir,
        )

    # SF_09..10：零雷裸旗紧急护旗 — 己方 3 雷已全灭，敌工兵已压至(10,0)下步直踏(10,1)->(11,1)或一步拔旗，
    # 己方红连长(9,1)*必须立刻击杀(10,0)敌工兵（哪怕在(10,1)挡门），严禁远程闲走送旗！
    for pid, mir in (("SF_09", False), ("SF_10", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (10, 1): Piece("b", Rank.GONG, True),
            (9, 1): Piece("r", Rank.LIAN, True),
            (4, 2): Piece("r", Rank.SI, True),
            (5, 2): Piece("b", Rank.JUN, True),
        }
        add(
            pid, "sapper_and_fortress_endgame",
            "零雷裸旗生死一刻：(9,1)*连长必须立刻击杀(10,1)贴旗敌工兵护旗，严禁前线司令贪吃(5,2)军长丢旗",
            bd,
            good=[Action("move", (9, 1), (10, 1))],
            bad=[
                Action("move", (4, 2), (5, 2)),
                Action("move", (9, 1), (9, 2)),
                Action("move", (9, 1), (8, 1)),
            ],
            ply=128, quiet=10, mirror=mir,
        )

    # SF_11..12：纯明 3v2 主动简化入 2v1 残局库必胜 — 红方(司+旅+团) vs 蓝方(军+排)，
    # 红司令(4,2)必须果断吃掉暴露蓝军长(4,1)? 不，(4,1)是行营不可吃；蓝军长在(5,2)，立刻击杀简化为必胜 3v1/2v1！
    for pid, mir in (("SF_11", False), ("SF_12", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (4, 2): Piece("r", Rank.SI, True),
            (5, 2): Piece("b", Rank.JUN, True),
            (6, 2): Piece("r", Rank.LV, True),
            (8, 2): Piece("r", Rank.TUAN, True),
            (2, 1): Piece("b", Rank.PAI, True),
        }
        add(
            pid, "sapper_and_fortress_endgame",
            "3v2 残局果断歼核简化：红司令(4,2)当机立断吃掉(5,2)蓝军长转入压倒性 3v1 收官",
            bd,
            good=[Action("move", (4, 2), (5, 2))],
            bad=[
                Action("move", (4, 2), (3, 2)),
                Action("move", (8, 2), (7, 2)),
                Action("move", (6, 2), (6, 1)),
            ],
            ply=118, quiet=16, mirror=mir,
        )

    # =========================================================================
    # 轨道 4：中盘多暗子视界与主动防反 (midgame_tactical_horizon, MH_01..MH_12)
    # =========================================================================

    # MH_01..02：Game 3 Ply 180 原型 — 劣势中盘红方无司令军长，仅靠(4,1)*活炸弹威慑敌军长(1,1)与师长，
    # 严禁将(0,2)旅长一步踏入(1,2)送给(1,1)蓝军长白吃，应调活炸弹压轨威慑或安全保子
    for pid, mir in (("MH_01", False), ("MH_02", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 0): Piece("b", Rank.LEI, True),
            (4, 1): Piece("r", Rank.ZHA, True),
            (0, 2): Piece("r", Rank.LV, True),
            (1, 1): Piece("b", Rank.JUN, True),
            (3, 2): Piece("b", Rank.SHI, True),
            (7, 1): Piece("r", Rank.LIAN, True),
            (8, 2): Piece("r", Rank.YING, True),
            (2, 3): Piece("b", Rank.SI, True),
        }
        bd = _place_hidden_pool(bd, [
            ((5, 4), "r", Rank.PAI), ((6, 4), "b", Rank.PAI),
            ((9, 4), "r", Rank.GONG), ((10, 4), "b", Rank.GONG),
            ((4, 4), "r", Rank.TUAN), ((3, 4), "b", Rank.TUAN),
        ])
        add(
            pid, "midgame_tactical_horizon",
            "劣势中盘活炸威慑且旅长拒送虎口：调动(4,1)*炸弹压轨牵制，严禁(0,2)旅长踏(1,2)送(1,1)蓝军长",
            bd,
            good=[
                Action("flip", (9, 4)),
                Action("move", (0, 2), (0, 3)),
                Action("move", (4, 1), (5, 0)),
                Action("move", (4, 1), (4, 0)),
                Action("move", (4, 1), (3, 0)),
                Action("move", (4, 1), (5, 1)),
                Action("move", (4, 1), (5, 2)),
            ],
            bad=[
                Action("move", (0, 2), (1, 2)),
                Action("move", (7, 1), (7, 0)),
            ],
            ply=82, quiet=4, mirror=mir,
        )

    # MH_03..04：中盘抢占核心中枢空行营优于盲翻边角暗格（12 暗子）
    for pid, mir in (("MH_03", False), ("MH_04", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 2): Piece("r", Rank.SI, True),
            (5, 2): Piece("b", Rank.JUN, True),
            (7, 1): Piece("r", Rank.LV, True),
            (3, 2): Piece("b", Rank.SHI, True),
        }
        bd = _place_hidden_pool(bd, [
            ((10, 4), "r", Rank.PAI), ((9, 4), "b", Rank.PAI),
            ((10, 3), "r", Rank.LIAN), ((9, 2), "b", Rank.LIAN),
            ((11, 4), "r", Rank.YING), ((0, 4), "b", Rank.YING),
            ((1, 4), "r", Rank.TUAN), ((2, 4), "b", Rank.TUAN),
            ((4, 4), "r", Rank.GONG), ((3, 4), "b", Rank.GONG),
            ((5, 4), "r", Rank.PAI), ((6, 4), "b", Rank.LIAN),
        ])
        add(
            pid, "midgame_tactical_horizon",
            "中盘大子抢占中枢空营/痛击敌军长：红司令(6,2)当机立断吃掉暴露(5,2)蓝军长，拒拖延闲翻",
            bd,
            good=[Action("move", (6, 2), (5, 2))],
            bad=[
                Action("flip", (11, 4)),
                Action("flip", (0, 4)),
                Action("move", (6, 2), (6, 3)),
            ],
            ply=46, quiet=2, mirror=mir,
        )

    # MH_05..06：中盘小子果断排掉暴露敌明炸弹保护营外主力（Batch 46 经典棋理，8 暗子）
    for pid, mir in (("MH_05", False), ("MH_06", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (5, 0): Piece("b", Rank.ZHA, True),
            (5, 1): Piece("r", Rank.PAI, True),
            (6, 0): Piece("r", Rank.SI, True),
            (8, 2): Piece("r", Rank.JUN, True),
            (3, 2): Piece("b", Rank.SHI, True),
            (2, 3): Piece("b", Rank.LV, True),
        }
        bd = _place_hidden_pool(bd, [
            ((10, 4), "r", Rank.LIAN), ((9, 4), "b", Rank.LIAN),
            ((10, 3), "r", Rank.YING), ((9, 2), "b", Rank.YING),
            ((2, 4), "r", Rank.TUAN), ((3, 4), "b", Rank.TUAN),
            ((4, 4), "r", Rank.GONG), ((5, 4), "b", Rank.GONG),
        ])
        add(
            pid, "midgame_tactical_horizon",
            "中盘排长果断拆除贴脸敌炸弹：(5,1)排长主动兑掉(5,0)敌炸弹解救(6,0)红司令，严禁司令硬撞炸弹",
            bd,
            good=[
                Action("move", (5, 1), (5, 0)),
                Action("move", (6, 0), (7, 1)),
            ],
            bad=[
                Action("move", (6, 0), (5, 0)),
                Action("flip", (10, 4)),
            ],
            ply=54, quiet=2, mirror=mir,
        )

    # MH_07..08：中盘双营交叉伏击识破 — 红师长(6,4)可吃(5,4)蓝连长，但(4,3)*有蓝军长反吃，
    # 严禁拿师长换连长白亏师长，应退入(7,3)*控营或沿右轨安全退防
    for pid, mir in (("MH_07", False), ("MH_08", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 4): Piece("r", Rank.SHI, True),
            (5, 4): Piece("b", Rank.LIAN, True),
            (4, 3): Piece("b", Rank.JUN, True),
            (7, 1): Piece("r", Rank.JUN, True),
            (8, 2): Piece("r", Rank.LV, True),
            (3, 2): Piece("b", Rank.SI, True),
        }
        bd = _place_hidden_pool(bd, [
            ((10, 4), "r", Rank.PAI), ((9, 4), "b", Rank.PAI),
            ((2, 0), "r", Rank.YING), ((3, 0), "b", Rank.YING),
            ((10, 3), "r", Rank.TUAN), ((1, 4), "b", Rank.TUAN),
            ((9, 0), "r", Rank.GONG), ((4, 0), "b", Rank.GONG),
        ])
        add(
            pid, "midgame_tactical_horizon",
            "识破驻营军长反吃毒饵：红师长(6,4)严禁贪吃(5,4)蓝连长遭(4,3)*蓝军长反杀，应退入(7,3)*控营",
            bd,
            good=[
                Action("move", (6, 4), (7, 3)),
                Action("move", (6, 4), (7, 4)),
                Action("move", (6, 4), (8, 4)),
                Action("move", (6, 4), (6, 3)),
                Action("move", (8, 2), (7, 3)),
            ],
            bad=[Action("move", (6, 4), (5, 4))],
            ply=58, quiet=4, mirror=mir,
        )

    # MH_09..10：中盘高危暗炸残池（6 暗子含双敌炸）严禁贴裸露红司令(6,0)翻(5,0)赌命，应先进(7,1)*铁营
    for pid, mir in (("MH_09", False), ("MH_10", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 0): Piece("r", Rank.SI, True),
            (8, 2): Piece("r", Rank.LV, True),
            (3, 2): Piece("b", Rank.JUN, True),
            (2, 3): Piece("b", Rank.SHI, True),
        }
        bd = _place_hidden_pool(bd, [
            ((5, 0), "b", Rank.ZHA),
            ((4, 0), "b", Rank.ZHA),
            ((10, 4), "r", Rank.PAI),
            ((9, 4), "b", Rank.PAI),
            ((10, 3), "r", Rank.LIAN),
            ((2, 4), "b", Rank.LIAN),
        ])
        add(
            pid, "midgame_tactical_horizon",
            "中盘双暗炸贴帅禁翻：6暗子含敌双炸，严禁贴(6,0)裸露红司令翻(5,0)赌命，须先进(7,1)*入营",
            bd,
            good=[Action("move", (6, 0), (7, 1))],
            bad=[
                Action("flip", (5, 0)),
                Action("flip", (4, 0)),
                Action("move", (6, 0), (6, 1)),
            ],
            ply=66, quiet=4, mirror=mir,
        )

    # MH_11..12：中盘无援敌营漏口翻棋 vs 己方双营联防锁口翻棋（10 暗子中盘升级版）
    for pid, mir in (("MH_11", False), ("MH_12", True)):
        bd = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (7, 1): Piece("r", Rank.JUN, True),
            (8, 2): Piece("r", Rank.SHI, True),
            (9, 1): Piece("r", Rank.LV, True),
            (2, 1): Piece("b", Rank.SI, True),
        }
        bd = _place_hidden_pool(bd, [
            ((7, 0), "b", Rank.YING),
            ((8, 1), "r", Rank.TUAN),
            ((8, 0), "b", Rank.LIAN),
            ((3, 3), "b", Rank.SHI),
            ((2, 4), "b", Rank.LV),
            ((1, 4), "r", Rank.PAI),
            ((0, 4), "b", Rank.PAI),
            ((10, 4), "r", Rank.GONG),
            ((11, 4), "b", Rank.GONG),
            ((5, 4), "r", Rank.LIAN),
        ])
        add(
            pid, "midgame_tactical_horizon",
            "中盘三营联防锁口拓荒：依托(7,1)*/(8,2)*/(9,1)*锁口翻(8,1)/(7,0)/(8,0)，严禁盲翻敌境空营旁(3,3)/(2,4)",
            bd,
            good=[
                Action("flip", (8, 1)),
                Action("flip", (7, 0)),
                Action("flip", (8, 0)),
                Action("move", (8, 2), (7, 3)),
            ],
            bad=[
                Action("flip", (3, 3)),
                Action("flip", (2, 4)),
            ],
            ply=42, quiet=2, mirror=mir,
        )

    assert len(puzzles) == 48, f"JBS-v3 应为 48 题，实际 {len(puzzles)}"
    return puzzles


def compute_jbs_v3_oracle_scores(
    puzzles: List[TacticalPuzzle],
    oracle_depth: int = 5,
    oracle_ms: int = 550,
) -> Dict[str, Dict[Action, float]]:
    """纯手工零 NNUE 深搜 Oracle（±900 限幅，完整保留 300~500 级实盘大优/大劣分差梯度）。"""
    eng = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.0), seed=777, use_lmr=True)
    out: Dict[str, Dict[Action, float]] = {}
    for pz in puzzles:
        eng.tt.clear()
        eng.clear_heuristics()
        cs = eng._cpp_search_engine() if eng.use_cpp_search else None
        if cs is not None:
            cs.clear_tt()
            cs.clear_heuristics()
            cs.clear_root_path()
            cs.set_deadline_ms(0.0)
            cs.stopped = False
        _, _, stats = eng.search(
            pz.state,
            max_depth=oracle_depth,
            time_limit_ms=oracle_ms,
            avoid=pz.avoid_keys or None,
            exact_root_scores=True,
        )
        out[pz.puzzle_id] = {
            a: max(-900.0, min(900.0, float(sc)))
            for a, sc in (stats.root_scores or [])
        }
    return out


def evaluate_jbs_v3_clinical(
    agent: JBSAgentAdapter,
    puzzles: Optional[List[TacticalPuzzle]] = None,
    oracle_scores: Optional[Dict[str, Dict[Action, float]]] = None,
    *,
    oracle_depth: int = 5,
    oracle_ms: int = 550,
) -> Dict[str, Any]:
    """在 JBS-v3 Clinical & Midgame Hard (48 题) 上评测单个策略（同口径 0..100 + 分轨道明细）。"""
    if puzzles is None:
        puzzles = build_jbs_v3_clinical_puzzles()
    oracle_map = (
        oracle_scores
        if oracle_scores is not None
        else compute_jbs_v3_oracle_scores(puzzles, oracle_depth=oracle_depth, oracle_ms=oracle_ms)
    )

    t0 = time.perf_counter()
    dim_buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in JBS_V3_DIMENSIONS}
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
    for dim_key, dim_cn in JBS_V3_DIMENSIONS.items():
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
        "benchmark": "JBS-v3-Clinical-48",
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
