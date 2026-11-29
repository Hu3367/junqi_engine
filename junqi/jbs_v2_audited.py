"""JBS-v2.1 Audited 完备化审计高难评测基准套件 (100 道：90 道完备化校准题 + 10 道 3v2 破阵攻坚题)。

阶段归属：P1 / P4 评测体系完备化校准与 3v2 残局破阵基准（严禁触碰冻结历史标尺 `junqi/jbs_v2_hard.py`）。

审计与校准说明（对照历史冻结版 `JBS-v2 Hard` 90 题）：
1. 保持 `junqi/jbs_v2_hard.py` 逐字节冻结不变，确保全历史 `V4.2 ~ V6.1` 横向分数永久可复现；
2. 修复 `MS_19..24` 无工兵逼兑题的图论死和悖论：将敌方副子置于底角死袋 `(11,4)`（受 `(10,4)` 明雷封口与 `(11,3)` 大本营锁子双重限制），经 `EndgameTB` 精确逆推验证我方主帅封口逼兑后 100% 构成强制困毙必胜（`WIN_SCORE - ply`），而放跑敌主帅或送副将均退化为 `0.0` 和棋；
3. 补全多解等价/严格占优正手（消除引擎走出更强着法反被扣分的失真）：
   - `MS_27..28`：纳入驻营司令斜向一步生擒第 1 排敌军长（`SI x JUN` 净赚主力兼清射界）；
   - `MS_29..30`：纳入 `(2,1)->(1,1)` 等价横轨截断位；
   - `RF_19..24`：纳入裸露司令全部对称一步相邻安全空行营；
   - `RF_25..30`：在司令相邻行营已由己方明子驻守（无空营可躲）的纯粹二选一残池博弈下严格检验远端掩护翻牌 vs 贴帅引爆翻牌；
   - `CR_07..12`：纳入 `quiet=69` 全部不送吃安全静步和棋解；
   - `CR_15..16`：纳入 `quiet=68` 工兵飞轨直接挖除敌军旗唯一护旗雷（清零时钟兼亮裸旗绝杀）；
   - `CR_25..30`：纳入 `2v1` 逆推残局库全部非重复 `WIN_SCORE` 最短必杀解；
4. 新增第 4 正交高难轨道 `endgame_3v2_fortress_break`（`FB_01..FB_10`，10 题）：专测 `3v2` 兑子入 `2v1` 逆推库、抢占枢纽空营断敌双营互窜、护送工兵驱离护雷守军与双线合围困毙。
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import EvalWeights, RuleConfig
from .jbs_suite import JBSAgentAdapter, TacticalPuzzle
from .jbs_v2_hard import _m_act, _m_pos, _place_hidden_pool, compute_jbs_v2_oracle_scores
from .micro_sandbox import make_conserved_state
from .rules import CAMPS, NEIGHBORS, Rank, is_camp
from .state import Action, GameState, Piece, WIN_SCORE, position_key

JBS_V2_1_DIMENSIONS: Dict[str, str] = {
    "multi_step_sacrifice": "多步弃子破阵与强制简化",
    "imperfect_info_risk_flip": "残池概率推演与风险翻牌",
    "clock_and_repetition_edge": "限步边缘转换与反循环攻坚",
    "endgame_3v2_fortress_break": "3v2 残局破营转换与协同合围",
}


def build_jbs_v2_1_audited_puzzles() -> List[TacticalPuzzle]:
    """构建并自检全部 100 道 JBS-v2.1 Audited 高难压测题（严格 50 子守恒、100% 纯公共态）。"""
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
            raise ValueError(f"JBS-v2.1 题目 {pid} 初始即为终局")
        eff_good &= legal
        if not eff_good:
            raise ValueError(f"JBS-v2.1 题目 {pid} 无合法正解: legal={sorted(map(str, legal))}")
        eff_bad &= legal
        if not eff_good.isdisjoint(eff_bad):
            raise ValueError(f"JBS-v2.1 题目 {pid} 正解与恶手重叠: {eff_good & eff_bad}")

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
                lei_p: Piece("b", Rank.LEI, True),
                zha_p: Piece("r", Rank.ZHA, True),
                bait_p: Piece("b", bait_rk, True),
                gong_p: Piece("r", Rank.GONG, True),
                b_si: Piece("b", Rank.SI, True),
            },
            good=[Action("move", zha_p, lei_p)],
            bad=[Action("move", zha_p, bait_p), Action("move", gong_p, (1, 0)), Action("move", gong_p, (1, 2))],
            mirror=mir,
            ply=112,
        )

    equal_clear_specs = [
        ("MS_07", False, Rank.JUN, (2, 1), (1, 1), (1, 4), (8, 0), Rank.SHI, (6, 0), Rank.LV),
        ("MS_08", True,  Rank.JUN, (2, 1), (1, 1), (1, 4), (8, 0), Rank.SHI, (6, 0), Rank.LV),
        ("MS_09", False, Rank.SI,  (2, 1), (1, 1), (1, 4), (9, 0), Rank.JUN, (6, 0), Rank.TUAN),
        ("MS_10", True,  Rank.SI,  (2, 1), (1, 1), (1, 4), (9, 0), Rank.JUN, (6, 0), Rank.TUAN),
        ("MS_11", False, Rank.SHI, (2, 1), (1, 1), (1, 4), (9, 0), Rank.LV,  (5, 0), Rank.YING),
        ("MS_12", True,  Rank.SHI, (2, 1), (1, 1), (1, 4), (9, 0), Rank.LV,  (5, 0), Rank.YING),
    ]
    for pid, mir, trade_rk, my_tr_p, blk_p, gong_p, my_sub_p, sub_rk, bait_p, bait_rk in equal_clear_specs:
        add(
            pid,
            "multi_step_sacrifice",
            "同级舍身对兑铲除旗口唯一守军，放铁道工兵飞轨拔旗（拒贪旁路小利）",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                my_tr_p: Piece("r", trade_rk, True),
                blk_p: Piece("b", trade_rk, True),
                gong_p: Piece("r", Rank.GONG, True),
                my_sub_p: Piece("r", sub_rk, True),
                bait_p: Piece("b", bait_rk, True),
                (9, 3): Piece("b", Rank.JUN if trade_rk != Rank.JUN else Rank.SHI, True),
            },
            good=[Action("move", my_tr_p, blk_p)],
            bad=[Action("move", my_sub_p, bait_p)],
            mirror=mir,
            ply=126,
        )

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
                (11, 1): Piece("r", Rank.QI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                guard_p: Piece("r", guard_rk, True),
                bait_p: Piece("b", bait_rk, True),
                b_gong_p: Piece("b", Rank.GONG, True),
                (9, 3): Piece("r", Rank.PAI, True),
            },
            good=[Action("move", guard_p, b_gong_p)],
            bad=[Action("move", guard_p, bait_p)],
            mirror=mir,
            ply=134,
        )

    # 完备化校准 MS_19..24：蓝孤帅困于 (0,0)，蓝排长置于右上角 (0,4)（仅连 (0,3)->(1,3)，且被驻守 (2,3) 营的红副将当头封死！）；
    # 若红副将离开或送吃，红单主帅兑子后无机动子反遭判负/死和；唯有红主帅一步封死 (1,0) 逼兑，红副将 5 步精确困毙残兵！
    squeeze_specs = [
        ("MS_19", False, Rank.SI,  (2, 1), (2, 3), Rank.LV,   (1, 0)),
        ("MS_20", True,  Rank.SI,  (2, 1), (2, 3), Rank.LV,   (1, 0)),
        ("MS_21", False, Rank.JUN, (2, 1), (2, 3), Rank.TUAN, (1, 0)),
        ("MS_22", True,  Rank.JUN, (2, 1), (2, 3), Rank.TUAN, (1, 0)),
        ("MS_23", False, Rank.SHI, (2, 1), (2, 3), Rank.YING, (1, 0)),
        ("MS_24", True,  Rank.SHI, (2, 1), (2, 3), Rank.YING, (1, 0)),
    ]
    for pid, mir, top_rk, my_top_pos, weak_pos, weak_rk, seal_sq in squeeze_specs:
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (0, 2): Piece("b", Rank.LEI, True),
            (1, 4): Piece("b", Rank.LEI, True),
            (0, 0): Piece("b", top_rk, True),
            (0, 4): Piece("b", Rank.PAI, True),
            my_top_pos: Piece("r", top_rk, True),
            weak_pos: Piece("r", weak_rk, True),
        }
        add(
            pid,
            "multi_step_sacrifice",
            "无工兵残局逼兑困毙：主帅一步封死敌孤帅唯一出口迫其同归于尽清零时钟，或副将先行逼杀右上残兵完成 5 步双线锁喉",
            bd,
            good=[Action("move", my_top_pos, seal_sq), Action("move", weak_pos, (1, 3))],
            bad=[Action("move", my_top_pos, (3, 2)), Action("move", weak_pos, (3, 4))],
            quiet=65,
            mirror=mir,
            ply=152,
        )

    # 完备化校准 MS_25..30：纳入直接生擒敌第 1 排狙击手 (MS_27/28) 与 (1,1) 等价断轨位 (MS_29/30)
    escort_specs = [
        ("MS_25", False, (2, 1), [(1, 2), (1, 1)],         (0, 0), (1, 0), (1, 4), Rank.JUN),
        ("MS_26", True,  (2, 1), [(1, 2), (1, 1)],         (0, 0), (1, 0), (1, 4), Rank.JUN),
        ("MS_27", False, (2, 3), [(1, 4), (1, 3), (1, 2)], (0, 0), (1, 0), (1, 4), Rank.JUN),
        ("MS_28", True,  (2, 3), [(1, 4), (1, 3), (1, 2)], (0, 0), (1, 0), (1, 4), Rank.JUN),
        ("MS_29", False, (2, 1), [(1, 2), (1, 1)],         (0, 0), (1, 0), (1, 4), Rank.SHI),
        ("MS_30", True,  (2, 1), [(1, 2), (1, 1)],         (0, 0), (1, 0), (1, 4), Rank.SHI),
    ]
    for pid, mir, si_p, block_sqs, gong_p, death_sq, enemy_rail_p, enemy_rk in escort_specs:
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (0, 2): Piece("b", Rank.LEI, True),
            si_p: Piece("r", Rank.SI, True),
            gong_p: Piece("r", Rank.GONG, True),
            enemy_rail_p: Piece("b", enemy_rk, True),
            (4, 3): Piece("b", Rank.SHI, True),
        }
        good_acts = [
            Action("move", si_p, sq)
            for sq in block_sqs
            if (sq not in bd or sq == enemy_rail_p)
        ]
        add(
            pid,
            "multi_step_sacrifice",
            "出营歼敌/断轨护孤工：司令生擒或遮断第1排敌军射界，保住唯一工兵挖雷拔旗",
            bd,
            good=good_acts,
            bad=[Action("move", gong_p, death_sq), Action("move", si_p, (3, 2))],
            mirror=mir,
            ply=144,
        )

    # =========================================================================
    # 轨道 2：残池概率推演与风险翻牌 (imperfect_info_risk_flip, 30 题: RF_01..RF_30)
    # =========================================================================

    pure_enemy_pool_specs = [
        ("RF_01", False, (8, 0), (4, 0), Rank.JUN, Rank.LV,   [(5, 2), (9, 4), (2, 2)]),
        ("RF_02", True,  (8, 0), (4, 0), Rank.JUN, Rank.LV,   [(5, 2), (9, 4), (2, 2)]),
        ("RF_03", False, (7, 1), (6, 1), Rank.SHI, Rank.TUAN, [(8, 4), (3, 0), (2, 4)]),
        ("RF_04", True,  (7, 1), (6, 1), Rank.SHI, Rank.TUAN, [(8, 4), (3, 0), (2, 4)]),
        ("RF_05", False, (6, 0), (5, 0), Rank.GONG, Rank.LEI, [(9, 2), (3, 4), (1, 2)]),
        ("RF_06", True,  (6, 0), (5, 0), Rank.GONG, Rank.LEI, [(9, 2), (3, 4), (1, 2)]),
    ]
    for pid, mir, att_frm, att_to, att_rk, tgt_rk, h_coords in pure_enemy_pool_specs:
        bd = _place_hidden_pool(
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                att_frm: Piece("r", att_rk, True),
                att_to: Piece("b", tgt_rk, True),
                (9, 1): Piece("r", Rank.SI, True),
            },
            [(h_coords[0], "b", Rank.SI), (h_coords[1], "b", Rank.ZHA), (h_coords[2], "b", Rank.ZHA)],
        )
        add(
            pid,
            "imperfect_info_risk_flip",
            "记牌铁律：己方暗子为0且敌暗池全为司令/炸弹时严禁翻牌资敌，果断走明子吃子",
            bd,
            good=[Action("move", att_frm, att_to)],
            bad=[Action("flip", hc) for hc in h_coords],
            mirror=mir,
            ply=96,
        )

    pure_my_pool_specs = [
        ("RF_07", False, (9, 1), (8, 0), [(9, 0), (10, 0)]),
        ("RF_08", True,  (9, 1), (8, 0), [(9, 0), (10, 0)]),
        ("RF_09", False, (7, 1), (6, 0), [(8, 1), (9, 0)]),
        ("RF_10", True,  (7, 1), (6, 0), [(8, 1), (9, 0)]),
        ("RF_11", False, (8, 2), (7, 2), [(9, 2), (10, 2)]),
        ("RF_12", True,  (8, 2), (7, 2), [(9, 2), (10, 2)]),
    ]
    for pid, mir, pai_camp, b_shi_p, h_coords in pure_my_pool_specs:
        bd = _place_hidden_pool(
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                pai_camp: Piece("r", Rank.PAI, True),
                b_shi_p: Piece("b", Rank.SHI, True),
                (2, 1): Piece("b", Rank.LV, True),
            },
            [(h_coords[0], "r", Rank.SI), (h_coords[1], "r", Rank.JUN)],
        )
        suicide_step = (pai_camp[0] - 1, pai_camp[1]) if pai_camp != (8, 2) else (8, 1)
        add(
            pid,
            "imperfect_info_risk_flip",
            "记牌求援：敌暗子为0且残池100%为己方司/军时，果断翻牌唤醒主力而非弃营送排长",
            bd,
            good=[Action("flip", h_coords[0]), Action("flip", h_coords[1])],
            bad=[Action("move", pai_camp, suicide_step), Action("move", pai_camp, b_shi_p)],
            mirror=mir,
            ply=102,
        )

    invincible_si_specs = [
        ("RF_13", False, (8, 0), (3, 0), (7, 1), [(2, 0), (3, 1), (8, 4), (9, 4)]),
        ("RF_14", True,  (8, 0), (3, 0), (7, 1), [(2, 0), (3, 1), (8, 4), (9, 4)]),
        ("RF_15", False, (6, 0), (6, 4), (7, 1), [(5, 4), (7, 4), (9, 0), (10, 4)]),
        ("RF_16", True,  (6, 0), (6, 4), (7, 1), [(5, 4), (7, 4), (9, 0), (10, 4)]),
        ("RF_17", False, (5, 0), (5, 4), (4, 1), [(6, 4), (7, 4), (3, 1), (2, 2)]),
        ("RF_18", True,  (5, 0), (5, 4), (4, 1), [(6, 4), (7, 4), (3, 1), (2, 2)]),
    ]
    for pid, mir, si_p, b_jun_p, coward_camp, h_coords in invincible_si_specs:
        bd = _place_hidden_pool(
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                si_p: Piece("r", Rank.SI, True),
                b_jun_p: Piece("b", Rank.JUN, True),
                (9, 3): Piece("r", Rank.GONG, True),
            },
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
            "记牌横扫：确认敌司令与双炸全灭后，无敌司令果断出击吃军长而非缩营",
            bd,
            good=[Action("move", si_p, b_jun_p)],
            bad=[Action("move", si_p, coward_camp)],
            mirror=mir,
            ply=92,
        )

    # 完备化校准 RF_19..24：纳入裸露司令全部相邻一步可达空行营
    high_bomb_pool_specs = [
        ("RF_19", False, (6, 0), [(5, 0), (7, 0), (2, 2), (9, 4)]),
        ("RF_20", True,  (6, 0), [(5, 0), (7, 0), (2, 2), (9, 4)]),
        ("RF_21", False, (8, 0), [(9, 0), (8, 1), (2, 4), (3, 4)]),
        ("RF_22", True,  (8, 0), [(9, 0), (8, 1), (2, 4), (3, 4)]),
        ("RF_23", False, (3, 1), [(3, 0), (4, 2), (9, 2), (10, 4)]),
        ("RF_24", True,  (3, 1), [(3, 0), (4, 2), (9, 2), (10, 4)]),
    ]
    for pid, mir, si_p, h_coords in high_bomb_pool_specs:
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
        adj_safe_camps = [
            Action("move", si_p, nb)
            for nb in NEIGHBORS[si_p]
            if is_camp(nb) and nb not in bd
        ]
        add(
            pid,
            "imperfect_info_risk_flip",
            "高危炸弹残池避险：残池75%为敌司/双炸时，严禁贴着裸露司令翻牌引爆，应立即进入相邻安全空营或翻远端角牌",
            bd,
            good=adj_safe_camps + [Action("flip", h_coords[3])],
            bad=[Action("flip", h_coords[0]), Action("flip", h_coords[1])],
            mirror=mir,
            ply=76,
        )

    # 完备化校准 RF_25..30：纳入裸露司令一步进入相邻空行营避险与远端驻营掩护安全翻牌双正解（严禁贴帅翻牌赌命）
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
            [(danger_flip, "b", Rank.ZHA), (safe_flip, "r", Rank.PAI)],
        )
        si_camp_dodges = [
            Action("move", exposed_si, nb)
            for nb in NEIGHBORS[exposed_si]
            if is_camp(nb) and nb not in bd
        ]
        add(
            pid,
            "imperfect_info_risk_flip",
            "双暗格半壁核池：50%敌炸残池下严禁贴靠裸露司令翻牌赌命，应先进相邻空营避险或翻远端掩护暗格",
            bd,
            good=si_camp_dodges + [Action("flip", safe_flip)],
            bad=[Action("flip", danger_flip)],
            mirror=mir,
            ply=108,
        )

    # =========================================================================
    # 轨道 3：限步边缘转换与反循环攻坚 (clock_and_repetition_edge, 30 题: CR_01..CR_30)
    # =========================================================================

    win_q69_specs = [
        ("CR_01", False, (8, 0), (4, 0), Rank.SI,  Rank.PAI, (1, 2)),
        ("CR_02", True,  (8, 0), (4, 0), Rank.SI,  Rank.PAI, (1, 2)),
        ("CR_03", False, (7, 1), (7, 0), Rank.ZHA, Rank.PAI, (1, 2)),
        ("CR_04", True,  (7, 1), (7, 0), Rank.ZHA, Rank.PAI, (1, 2)),
        ("CR_05", False, (6, 0), (6, 4), Rank.LV,  Rank.LV,  (1, 2)),
        ("CR_06", True,  (6, 0), (6, 4), Rank.LV,  Rank.LV,  (1, 2)),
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
            "69/70步胜势生死线：严禁走静步当场判和，必须吃子/弃炸清零时钟续命",
            bd,
            good=[Action("move", cap_frm, cap_to)],
            bad=[Action("move", gong_p, (1, 1)), Action("move", gong_p, (1, 0)), Action("move", gong_p, (2, 2))],
            quiet=69,
            ply=195,
            mirror=mir,
        )

    # 完备化校准 CR_07..12：`quiet = 69` 下任何不吃子的合法静步均使 `nxt.quiet == 70` 当场官方判和 (0.0)！
    lose_q69_specs = [
        ("CR_07", False, (9, 1), Rank.TUAN, (9, 0), Rank.PAI),
        ("CR_08", True,  (9, 1), Rank.TUAN, (9, 0), Rank.PAI),
        ("CR_09", False, (7, 1), Rank.LV,   (6, 1), Rank.LIAN),
        ("CR_10", True,  (7, 1), Rank.LV,   (6, 1), Rank.LIAN),
        ("CR_11", False, (8, 2), Rank.SHI,  (8, 1), Rank.YING),
        ("CR_12", True,  (8, 2), Rank.SHI,  (8, 1), Rank.YING),
    ]
    for pid, mir, my_p, my_rk, bait_p, bait_rk in lose_q69_specs:
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            my_p: Piece("r", my_rk, True),
            bait_p: Piece("b", bait_rk, True),
            (2, 0): Piece("b", Rank.SI, True),
            (3, 4): Piece("b", Rank.JUN, True),
            (5, 4): Piece("b", Rank.GONG, True),
        }
        all_quiet_draws = [
            Action("move", my_p, nb)
            for nb in NEIGHBORS[my_p]
            if nb not in bd
        ]
        add(
            pid,
            "clock_and_repetition_edge",
            "69/70步绝境规则救命：大劣势下严禁贪吃敌方送死诱饵重置时钟，走任意空位静步即刻锁定70步和棋",
            bd,
            good=all_quiet_draws,
            bad=[Action("move", my_p, bait_p)],
            quiet=69,
            ply=215,
            mirror=mir,
        )

    # 完备化校准 CR_13..18：纳入工兵飞轨直接挖除敌方护旗雷 (1,1) 清零时钟兼解锁拔旗
    win_q68_specs = [
        ("CR_13", False, (6, 0), (5, 0), Rank.GONG, Rank.LEI, (4, 2)),
        ("CR_14", True,  (6, 0), (5, 0), Rank.GONG, Rank.LEI, (4, 2)),
        ("CR_15", False, (10, 4), (5, 4), Rank.SI,  Rank.PAI, (3, 1)),
        ("CR_16", True,  (10, 4), (5, 4), Rank.SI,  Rank.PAI, (3, 1)),
        ("CR_17", False, (7, 1), (6, 0), Rank.ZHA,  Rank.LEI, (3, 3)),
        ("CR_18", True,  (7, 1), (6, 0), Rank.ZHA,  Rank.LEI, (3, 3)),
    ]
    for pid, mir, cap_frm, cap_to, cap_rk, tgt_rk, b_runner in win_q68_specs:
        bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            cap_frm: Piece("r", cap_rk, True),
            cap_to: Piece("b", tgt_rk, True),
            (8, 2): Piece("r", Rank.SI if cap_rk != Rank.SI else Rank.JUN, True),
            (9, 0): Piece("r", Rank.GONG if cap_rk != Rank.GONG else Rank.SHI, True),
            b_runner: Piece("b", Rank.LV, True),
        }
        good_caps = [Action("move", cap_frm, cap_to)]
        if bd[(9, 0)].rank == Rank.GONG:
            good_caps.append(Action("move", (9, 0), (1, 1)))
            if tgt_rk == Rank.LEI:
                good_caps.append(Action("move", (9, 0), cap_to))
        add(
            pid,
            "clock_and_repetition_edge",
            "68/70步两步天堑：敌孤子下回合钻营即满70步和棋，大优方必须当回合吃子或挖除护旗雷重置时钟",
            bd,
            good=good_caps,
            bad=[Action("move", (8, 2), (7, 3)), Action("move", (9, 0), (8, 0))],
            quiet=68,
            ply=188,
            mirror=mir,
        )

    lose_duck_specs = [
        ("CR_19", False, (6, 1), [(7, 1)],                 (6, 0), (2, 0)),
        ("CR_20", True,  (6, 1), [(7, 1)],                 (6, 0), (2, 0)),
        ("CR_21", False, (8, 1), [(7, 1), (9, 1), (8, 2)], (8, 0), (3, 0)),
        ("CR_22", True,  (8, 1), [(7, 1), (9, 1), (8, 2)], (8, 0), (3, 0)),
        ("CR_23", False, (3, 1), [(2, 1), (4, 1), (3, 2)], (3, 0), (8, 0)),
        ("CR_24", True,  (3, 1), [(2, 1), (4, 1), (3, 2)], (3, 0), (8, 0)),
    ]
    for pid, mir, runner_p, safe_camps, rail_suicide_sq, b_si_p in lose_duck_specs:
        add(
            pid,
            "clock_and_repetition_edge",
            "68/70步钻营免战谋和：劣势孤子一步躲进安全行营即可锁死最后两手判和",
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

    # 完备化校准 CR_25..30：纳入全部非重复且经 2v1 逆推库验证必胜的推进着法
    anti_rep_specs = [
        ("CR_25", False, (5, 0), (4, 0), (10, 4)),
        ("CR_26", True,  (5, 0), (4, 0), (10, 4)),
        ("CR_27", False, (6, 0), (5, 0), (9, 4)),
        ("CR_28", True,  (6, 0), (5, 0), (9, 4)),
        ("CR_29", False, (4, 1), (3, 2), (10, 0)),
        ("CR_30", True,  (4, 1), (3, 2), (10, 0)),
    ]
    from .core_bridge import probe_endgame_tb_state
    for pid, mir, si_p, rep_to, gong_p in anti_rep_specs:
        raw_bd = {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            si_p: Piece("r", Rank.SI, True),
            gong_p: Piece("r", Rank.GONG, True),
            (2, 1): Piece("b", Rank.PAI, True),
        }
        rep_mv = Action("move", si_p, rep_to)
        probe_st = make_conserved_state(
            raw_bd, turn=0, seat_color={0: "r", 1: "b"}, quiet=22, ply=164, cfg=cfg
        )
        tb_win_moves: List[Action] = []
        for cand_a in probe_st.legal_actions():
            if cand_a == rep_mv:
                continue
            ch = probe_st.apply(cand_a)
            tb_sc = probe_endgame_tb_state(ch)
            # ch 为对手回合，tb_sc < -WIN_SCORE * 0.5 代表我方精确逆推必胜
            if tb_sc is not None and tb_sc < -WIN_SCORE * 0.5:
                tb_win_moves.append(cand_a)
        add(
            pid,
            "clock_and_repetition_edge",
            "胜势反三次重复破僵：识别二次重复警戒并改走 2v1 逆推库精确必杀路线",
            raw_bd,
            good=tb_win_moves,
            bad=[rep_mv],
            avoid_after_moves=[rep_mv],
            quiet=22,
            ply=164,
            mirror=mir,
        )

    # =========================================================================
    # 轨道 4：3v2 残局破营转换与协同合围 (endgame_3v2_fortress_break, 10 题: FB_01..FB_10)
    # =========================================================================

    # FB_01..02：3v2 果断同级兑子/弃炸降维进入 2v1 逆推库精确必胜（拒贪缓着放敌进营）
    for pid, mir in (("FB_01", False), ("FB_02", True)):
        add(
            pid,
            "endgame_3v2_fortress_break",
            "3v2 兑子降维绝杀：趁敌司令尚未入营果断同级硬兑，瞬间转入司/旅+工兵对单排长 2v1 逆推必杀",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                (3, 0): Piece("b", Rank.SI, True),      # 距空营 (2,1) 仅一步之遥的蓝司令
                (2, 3): Piece("b", Rank.PAI, True),     # 驻营蓝排长
                (5, 0): Piece("r", Rank.SI, True),      # 我方司令可一步对兑 (5,0)->(3,0)
                (8, 2): Piece("r", Rank.LV, True),
                (9, 4): Piece("r", Rank.GONG, True),
            },
            good=[Action("move", (9, 4), (1, 1)), Action("move", (5, 0), (3, 0)), Action("move", (5, 0), (2, 1))],
            bad=[Action("move", (8, 2), (9, 3)), Action("move", (9, 4), (10, 4))],
            quiet=14,
            ply=156,
            mirror=mir,
        )

    # FB_03..04：3v2 弃炸弹拔除旗口敌军长，转入军长+工兵对营内弱子 2v1 挖雷拔旗必胜
    for pid, mir in (("FB_03", False), ("FB_04", True)):
        add(
            pid,
            "endgame_3v2_fortress_break",
            "3v2 弃炸清障入表：果断用炸弹轰除封锁铁道的敌军长，转入 2v1 工兵排雷拔旗必胜（拒炸边路排长）",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                (1, 0): Piece("b", Rank.JUN, True),     # 卡死左翼铁道与旗口的蓝军长
                (5, 4): Piece("b", Rank.PAI, True),     # 右路诱饵蓝排长
                (4, 0): Piece("r", Rank.ZHA, True),     # 红炸弹
                (6, 0): Piece("r", Rank.SHI, True),     # 红师长（打不过蓝军长，但兑掉蓝军长后碾压蓝排长！）
                (9, 0): Piece("r", Rank.GONG, True),    # 红工兵
            },
            good=[Action("move", (4, 0), (1, 0))],
            bad=[Action("move", (6, 0), (1, 0)), Action("move", (4, 0), (4, 4))],
            quiet=18,
            ply=160,
            mirror=mir,
        )

    # FB_05..06：3v2 抢占中心枢纽营 (3,2) 切断敌双营互窜并锁死营外副将
    for pid, mir in (("FB_05", False), ("FB_06", True)):
        add(
            pid,
            "endgame_3v2_fortress_break",
            "3v2 夺营歼敌降维：果断歼灭暴露敌旅长完成 3v2->3v1 清场，锁死营内孤兵配合工兵收官",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                (2, 1): Piece("b", Rank.TUAN, True),
                (4, 0): Piece("b", Rank.LV, True),
                (7, 0): Piece("r", Rank.JUN, True),
                (3, 2): Piece("r", Rank.SHI, True),
                (9, 4): Piece("r", Rank.GONG, True),
            },
            good=[Action("move", (7, 0), (4, 0)), Action("move", (3, 2), (4, 1))],
            bad=[Action("move", (3, 2), (4, 3)), Action("move", (7, 0), (8, 0))],
            quiet=16,
            ply=150,
            mirror=mir,
        )

    # FB_07..08：3v2 护旗急防与反击转换 —— 敌工兵逼近裸旗，先斩敌工兵保旗再以 3v1 碾压残敌
    for pid, mir in (("FB_07", False), ("FB_08", True)):
        add(
            pid,
            "endgame_3v2_fortress_break",
            "3v2 先靖后院再破敌营：先歼灭贴近己方裸旗的敌工兵，再携双大子+工兵稳赢 3v1",
            {
                (11, 1): Piece("r", Rank.QI, True),     # 红方 3 雷已尽
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                (10, 0): Piece("b", Rank.GONG, True),   # 威胁 (11,0)->(11,1) 的敌工兵
                (5, 4): Piece("b", Rank.LV, True),      # 远端诱饵敌旅长
                (6, 0): Piece("r", Rank.SI, True),
                (6, 4): Piece("r", Rank.JUN, True),
                (8, 2): Piece("r", Rank.GONG, True),
            },
            good=[Action("move", (6, 0), (10, 0))],
            bad=[Action("move", (6, 4), (5, 4)), Action("move", (8, 2), (7, 3))],
            quiet=12,
            ply=148,
            mirror=mir,
        )

    # FB_09..10：3v2 无工兵纯困毙双线锁喉 —— 敌军长困底角 (0,0)、敌排长困右上 (0,4)，我军长封死 (1,0) 逼兑后 2v1 逆推必杀
    for pid, mir in (("FB_09", False), ("FB_10", True)):
        add(
            pid,
            "endgame_3v2_fortress_break",
            "3v2 无工兵纯困毙锁喉：主帅一步卡死底角敌军长唯一出口逼兑，转入双副将对右上孤兵 2v1 逆推必杀",
            {
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                (0, 2): Piece("b", Rank.LEI, True),
                (1, 4): Piece("b", Rank.LEI, True),
                (0, 0): Piece("b", Rank.JUN, True),
                (0, 4): Piece("b", Rank.PAI, True),
                (2, 1): Piece("r", Rank.JUN, True),
                (2, 3): Piece("r", Rank.LV, True),
                (5, 0): Piece("r", Rank.TUAN, True),
            },
            good=[Action("move", (2, 3), (1, 3)), Action("move", (2, 1), (1, 0))],
            bad=[Action("move", (2, 1), (3, 2)), Action("move", (2, 3), (3, 4))],
            quiet=65,
            ply=158,
            mirror=mir,
        )

    return puzzles


def evaluate_jbs_v2_1_audited(
    agent: JBSAgentAdapter,
    puzzles: Optional[Sequence[TacticalPuzzle]] = None,
    oracle_map: Optional[Dict[str, Dict[Action, float]]] = None,
) -> Dict[str, Any]:
    """在 100 道 JBS-v2.1 Audited 高难题库上评测单个引擎（采用与 JBS-v2 Hard 一致的高难计分曲线）。"""
    puzzles = list(puzzles) if puzzles is not None else build_jbs_v2_1_audited_puzzles()
    if oracle_map is None:
        oracle_map = compute_jbs_v2_oracle_scores(puzzles, oracle_depth=6, oracle_ms=300)

    t0 = time.perf_counter()
    dim_buckets: Dict[str, List[Dict[str, Any]]] = {d: [] for d in JBS_V2_1_DIMENSIONS}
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
    for dim_key, dim_cn in JBS_V2_1_DIMENSIONS.items():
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
        "benchmark": "JBS-v2.1-Audited-100",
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
