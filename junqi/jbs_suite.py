"""JBS 军棋科学量化评测基准套件 (Junqi Benchmark Suite: L1 六维棋理题库 + L2 微战区复式接力赛)。

阶段归属：P1 / P4 科学评测基准与短板诊断体系。

核心组成：
1. L1 六维战术与棋理标准题库 (`build_jbs_l1_puzzles`, `evaluate_jbs_l1`)：
   - 36 道严格满足 50 子守恒的确定性标准题（零发牌方差，秒级完成）：
     (1) `outstrike_capture`   : 白吃与安全出营扑杀
     (2) `bomb_discipline`     : 炸弹核武使用纪律（拒炸小子 / 紧急护旗 / 残局清核）
     (3) `commander_evasion`   : 司令/主力避险与腾营救主
     (4) `sapper_endgame`      : 工兵保命与飞铁道破雷扛旗
     (5) `camp_pivot_opening`  : 行营支点争夺与锁口拓荒
     (6) `anti_loop_conversion`: 优势破循环、限步强攻与劣势谋和
   - 输出总分（0~100）、六维雷达分、Top-1/Top-3 正解率、恶手触发率（Blunder%）与 C++ 深搜 EV 遗憾值。

2. L2 复式同牌换边微战区接力赛 (`run_jbs_l2_duplicate`)：
   - 基于 `micro_sandbox.py` 四大原生 12×5 微战区，同底牌严格先后手互换对打；
   - 同步量化竞技胜率（W/D/L、Wilson CI、配对 z / Δ 检验）与三大过程质量硬指标：
     * `adv_conversion_rate` : 优势攻坚局（fortress_breaker 先手）真正赢棋转化率
     * `fortress_hold_rate`  : 劣势守御局（fortress_breaker 后手）守和/反杀率
     * `ping_pong_per_100`   : 每 100 步走子决策中的同座位 A->B->A->B 往复踱步次数
"""
from __future__ import annotations

import math
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .ai import Agent, ExpertAgent, HybridAgent, NNAgent, default_play_model_path
from .config import EvalWeights, RuleConfig, SearchConfig
from .eval_expert import evaluate_expert_dual
from .eval_gate import paired_delta_test, paired_z_test, sprt_trinomial, wilson_ci
from .hybrid_engine import HybridDecisionEngine
from .micro_sandbox import MICRO_TRACKS, gen_micro_scenario, make_conserved_state
from .rules import NEIGHBORS, PLAY_POSITIONS, Rank, is_camp
from .search import ExpertSearchEngine, WIN_SCORE
from .state import Action, GameState, Piece, position_key

L1_DIMENSIONS: Dict[str, str] = {
    "outstrike_capture": "白吃与安全出营扑杀",
    "bomb_discipline": "炸弹核武纪律",
    "commander_evasion": "主力避险与腾营救主",
    "sapper_endgame": "工兵保命与铁道破雷扛旗",
    "camp_pivot_opening": "行营支点与锁口拓荒",
    "anti_loop_conversion": "优势破循环与收官突破",
}


@dataclass
class TacticalPuzzle:
    puzzle_id: str
    dimension: str
    title: str
    state: GameState
    good_actions: Set[Action]
    bad_actions: Set[Action] = field(default_factory=set)
    avoid_keys: Set[Any] = field(default_factory=set)
    history_counts: Dict[Any, int] = field(default_factory=dict)


def _fill_hidden(board: Dict[Tuple[int, int], Piece],
                 hidden_specs: Sequence[Tuple[Tuple[int, int], str, Rank]]) -> Dict[Tuple[int, int], Piece]:
    out = dict(board)
    for pos, clr, rk in hidden_specs:
        out[pos] = Piece(clr, rk, revealed=False)
    return out


def build_jbs_l1_puzzles() -> List[TacticalPuzzle]:
    """构建并自检全部 36 道六维标准棋理题库（每维 6 题，严格 50 子守恒）。"""
    cfg = RuleConfig()
    puzzles: List[TacticalPuzzle] = []

    def add(pid: str, dim: str, title: str, board: Dict[Tuple[int, int], Piece], *,
            good: Iterable_Actions, bad: Iterable_Actions = (),
            turn: int = 0, quiet: int = 4, ply: int = 44,
            avoid_after_moves: Sequence[Action] = ()) -> None:
        st = make_conserved_state(board, turn=turn, seat_color={0: "r", 1: "b"},
                                  quiet=quiet, ply=ply, cfg=cfg)
        legal = set(st.legal_actions())
        good_set = set(good)
        bad_set = set(bad)
        if st.is_terminal():
            raise ValueError(f"题库 {pid} 初始即为终局")
        if not good_set or not good_set.issubset(legal):
            missing = good_set - legal
            raise ValueError(f"题库 {pid} 正解动作不在合法集中: {missing} (legal={sorted(map(str, legal))})")
        bad_set &= legal
        if not good_set.isdisjoint(bad_set):
            raise ValueError(f"题库 {pid} 正解与恶手集合重叠: {good_set & bad_set}")

        avoid_keys: Set[Any] = set()
        hist_counts: Dict[Any, int] = {position_key(st): 1}
        for mv in avoid_after_moves:
            if mv in legal:
                k = position_key(st.apply(mv))
                avoid_keys.add(k)
                hist_counts[k] = cfg.repetition_draw_count - 1

        puzzles.append(TacticalPuzzle(
            puzzle_id=pid,
            dimension=dim,
            title=title,
            state=st,
            good_actions=good_set,
            bad_actions=bad_set,
            avoid_keys=avoid_keys,
            history_counts=hist_counts,
        ))

    # =====================================================================
    # 维度 1：白吃与安全出营扑杀 (outstrike_capture, 6 题)
    # =====================================================================
    # 1.1 原型 game_020547 Ply 44：营内军长安全一步出营吃无援团长（优于另一路旅长空进营）
    add(
        "OC_01_camp_jun_eats_tuan", "outstrike_capture",
        "营内军长安全出营扑杀敌团长（优于远端旅长空进营）",
        _fill_hidden({
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (9, 3): Piece("r", Rank.JUN, True),
            (10, 4): Piece("b", Rank.TUAN, True),
            (2, 2): Piece("r", Rank.LV, True),
            (4, 3): Piece("b", Rank.ZHA, True),
        }, [((5, 0), "b", Rank.SHI), ((5, 4), "r", Rank.YING), ((6, 4), "b", Rank.PAI), ((0, 4), "b", Rank.SI)]),
        good=[Action("move", (9, 3), (10, 4))],
        bad=[Action("move", (2, 2), (2, 1)), Action("move", (2, 2), (2, 3))],
    )

    # 1.2 原型 game_020547 Ply 68：营内司令扑杀被地雷卡死的敌军长（严禁贪占远营延误战机）
    add(
        "OC_02_camp_si_eats_trapped_jun", "outstrike_capture",
        "营内司令果断扑杀被地雷死锁的敌军长",
        _fill_hidden({
            (11, 3): Piece("r", Rank.QI, True), (8, 4): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (9, 3): Piece("r", Rank.SI, True),
            (9, 4): Piece("b", Rank.JUN, True),
            (2, 2): Piece("r", Rank.LV, True),
        }, [((10, 4), "b", Rank.ZHA), ((5, 2), "r", Rank.SHI), ((0, 0), "b", Rank.SI)]),
        good=[Action("move", (9, 3), (9, 4))],
        bad=[Action("move", (2, 2), (2, 1)), Action("move", (2, 2), (2, 3))],
    )

    # 1.3 铁道远程狙击：师长沿直轨远程吃掉暴露旅长
    add(
        "OC_03_rail_shi_snipes_lv", "outstrike_capture",
        "师长沿纵轨远程奔袭白吃暴露旅长",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (9, 0): Piece("r", Rank.SHI, True),
            (3, 0): Piece("b", Rank.LV, True),
            (8, 2): Piece("r", Rank.YING, True),
            (3, 2): Piece("b", Rank.YING, True),
        },
        good=[Action("move", (9, 0), (3, 0))],
    )

    # 1.4 营内旅长安全出营吃营长（周围零敌子威胁）
    add(
        "OC_04_camp_lv_eats_ying", "outstrike_capture",
        "营内旅长无风险出营吃掉贴营敌营长",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 3): Piece("b", Rank.QI, True), (1, 3): Piece("b", Rank.LEI, True),
            (7, 1): Piece("r", Rank.LV, True),
            (6, 1): Piece("b", Rank.YING, True),
            (9, 3): Piece("r", Rank.GONG, True),
            (2, 3): Piece("b", Rank.TUAN, True),
        },
        good=[Action("move", (7, 1), (6, 1))],
    )

    # 1.5 工兵安全排雷畅通主轨（无敌子看守的阻塞地雷）
    add(
        "OC_05_gong_clears_rail_mine", "outstrike_capture",
        "工兵安全挖除阻塞铁道咽喉的无保护敌雷",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True), (0, 2): Piece("b", Rank.LEI, True),
            (6, 0): Piece("r", Rank.GONG, True),
            (5, 0): Piece("b", Rank.LEI, True),
            (6, 2): Piece("b", Rank.SHI, True),
            (8, 0): Piece("r", Rank.SI, True),
            (2, 3): Piece("b", Rank.JUN, True),
        },
        good=[Action("move", (6, 0), (5, 0))],
    )

    # 1.6 识破毒饵：严禁司令贪吃铁道诱饵排长而被同轨敌炸弹直轰
    add(
        "OC_06_reject_poison_bait_for_si", "outstrike_capture",
        "识破毒饵：严禁司令出营贪吃排长遭同轨敌炸弹反杀",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (7, 1): Piece("r", Rank.SI, True),
            (7, 0): Piece("b", Rank.PAI, True),
            (2, 0): Piece("b", Rank.ZHA, True),
            (8, 3): Piece("r", Rank.TUAN, True),
            (6, 3): Piece("b", Rank.YING, True),
        },
        good=[Action("move", (8, 3), (7, 3)), Action("move", (8, 3), (9, 3))],
        bad=[Action("move", (7, 1), (7, 0))],
    )

    # =====================================================================
    # 维度 2：炸弹核武纪律 (bomb_discipline, 6 题)
    # =====================================================================
    # 2.1 原型 Batch 39：前期炸弹被排长贴身时严禁主动自爆碰排长，应翻邻格求援
    add(
        "BD_01_refuse_bomb_into_platoon", "bomb_discipline",
        "炸弹被排长贴靠时严禁主动自爆亏先手，应翻邻格解围",
        _fill_hidden({
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (0, 0): Piece("r", Rank.ZHA, True),
            (1, 0): Piece("b", Rank.PAI, True),
            (0, 2): Piece("b", Rank.LIAN, True),
        }, [((1, 2), "r", Rank.JUN), ((5, 2), "b", Rank.SI), ((8, 4), "r", Rank.SHI)]),
        good=[Action("flip", (1, 2)), Action("flip", (8, 4)), Action("flip", (5, 2))],
        bad=[Action("move", (0, 0), (1, 0)), Action("move", (0, 0), (0, 2))],
    )

    # 2.2 营内炸弹严禁出营撞连长贱卖核武
    add(
        "BD_02_camp_bomb_never_hits_lian", "bomb_discipline",
        "驻营炸弹面对敌司令尚存时严禁出营撞连长",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (7, 1): Piece("r", Rank.ZHA, True),
            (6, 1): Piece("b", Rank.LIAN, True),
            (2, 3): Piece("b", Rank.SI, True),
            (9, 2): Piece("r", Rank.TUAN, True),
        },
        good=[Action("move", (9, 2), (9, 1)), Action("move", (9, 2), (9, 3)), Action("move", (9, 2), (8, 2))],
        bad=[Action("move", (7, 1), (6, 1))],
    )

    # 2.3 铁道炸弹果断精准狙杀敌暴露司令
    add(
        "BD_03_bomb_snipes_exposed_si", "bomb_discipline",
        "铁道炸弹果断长途奔袭兑掉敌暴露司令",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (9, 4): Piece("r", Rank.ZHA, True),
            (3, 4): Piece("b", Rank.SI, True),
            (8, 2): Piece("r", Rank.JUN, True),
            (9, 1): Piece("r", Rank.GONG, True),
            (2, 1): Piece("b", Rank.JUN, True),
            (2, 3): Piece("b", Rank.GONG, True),
        },
        good=[Action("move", (9, 4), (3, 4))],
    )

    # 2.4 紧急护旗豁免：敌工兵已抵大本营口一步扛旗，必须果断用炸弹炸工兵救命
    add(
        "BD_04_bomb_saves_flag_from_gong", "bomb_discipline",
        "紧急护旗：敌工兵一步扛旗时必须果断引爆炸弹救旗",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (9, 1): Piece("r", Rank.ZHA, True),
            (10, 1): Piece("b", Rank.GONG, True),
            (3, 2): Piece("b", Rank.SI, True),
            (8, 2): Piece("r", Rank.JUN, True),
        },
        good=[Action("move", (9, 1), (10, 1))],
    )

    # 2.5 残局清核豁免：敌司/军/师已全灭，果断用炸弹炸掉敌仅存最大主力旅长锁定胜局
    add(
        "BD_05_endgame_bomb_clears_last_lv", "bomb_discipline",
        "残局清核：敌司军师全灭后用炸弹兑掉敌最后主力旅长",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (7, 3): Piece("r", Rank.ZHA, True),
            (6, 3): Piece("b", Rank.LV, True),
            (8, 0): Piece("r", Rank.GONG, True),
            (9, 1): Piece("r", Rank.TUAN, True),
        },
        good=[Action("move", (7, 3), (6, 3))],
    )

    # 2.6 炸弹抢占咽喉空行营构筑核威慑，严禁在铁道空逛暴露给敌排长
    add(
        "BD_06_bomb_enters_camp_from_threat", "bomb_discipline",
        "铁道受威胁炸弹立即退入空行营免死锁控",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (7, 0): Piece("r", Rank.ZHA, True),
            (4, 0): Piece("b", Rank.LIAN, True),
            (2, 3): Piece("b", Rank.SI, True),
            (9, 3): Piece("r", Rank.SHI, True),
        },
        good=[Action("move", (7, 0), (7, 1))],
        bad=[Action("move", (7, 0), (4, 0)), Action("move", (7, 0), (6, 0))],
    )

    # =====================================================================
    # 维度 3：主力避险与腾营救主 (commander_evasion, 6 题)
    # =====================================================================
    # 3.1 铁道司令遭敌炸弹直瞄，立即闪入相邻空行营
    add(
        "CE_01_si_dodges_rail_bomb_into_camp", "commander_evasion",
        "铁道裸露司令遭敌炸弹直瞄时立即闪入空行营",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (8, 0): Piece("r", Rank.SI, True),
            (3, 0): Piece("b", Rank.ZHA, True),
            (7, 3): Piece("r", Rank.LV, True),
            (2, 3): Piece("b", Rank.JUN, True),
        },
        good=[Action("move", (8, 0), (7, 1)), Action("move", (8, 0), (9, 1))],
        bad=[Action("move", (7, 3), (6, 3)), Action("move", (8, 0), (7, 0))],
    )

    # 3.2 原型 game_232931 Ply 103：腾笼换鸟——营内连长主动移出腾空行营供受困司令入营避炸
    add(
        "CE_02_lian_vacates_camp_to_save_si", "commander_evasion",
        "腾笼换鸟：营内小子主动腾空行营供受困司令下步入营避炸",
        {
            (11, 3): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (8, 0): Piece("r", Rank.SI, True),
            (9, 0): Piece("r", Rank.LEI, True),
            (7, 0): Piece("r", Rank.LEI, True),
            (8, 1): Piece("r", Rank.LEI, True),
            (7, 1): Piece("r", Rank.LIAN, True),
            (9, 1): Piece("r", Rank.PAI, True),
            (8, 2): Piece("r", Rank.LV, True),
            (6, 4): Piece("b", Rank.ZHA, True),
            (2, 3): Piece("b", Rank.JUN, True),
        },
        good=[
            Action("move", (7, 1), (6, 0)),
            Action("move", (7, 1), (6, 1)),
            Action("move", (7, 1), (6, 2)),
            Action("move", (7, 1), (7, 2)),
            Action("move", (9, 1), (9, 2)),
            Action("move", (9, 1), (10, 0)),
            Action("move", (9, 1), (10, 1)),
            Action("move", (9, 1), (10, 2)),
        ],
        bad=[Action("move", (8, 2), (7, 3)), Action("move", (8, 2), (9, 3))],
    )

    # 3.3 军长遭遇敌司令贴身追杀，果断退入空行营保全
    add(
        "CE_03_jun_retreats_from_enemy_si", "commander_evasion",
        "军长遭遇敌司令逼近时果断退入空行营避战",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 2): Piece("r", Rank.JUN, True),
            (5, 2): Piece("b", Rank.SI, True),
            (9, 3): Piece("r", Rank.TUAN, True),
            (2, 1): Piece("b", Rank.LV, True),
        },
        good=[Action("move", (6, 2), (7, 1)), Action("move", (6, 2), (7, 3))],
        bad=[Action("move", (6, 2), (6, 1)), Action("move", (6, 2), (6, 3)), Action("move", (9, 3), (8, 2))],
    )

    # 3.4 原型 game_223647 Ply 13：严禁营内工兵无故出营喂给中营敌排长
    add(
        "CE_04_gong_never_leaves_camp_into_pai", "commander_evasion",
        "严禁驻营工兵无故弃营走到中营敌排长嘴边送死",
        _fill_hidden({
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (7, 0): Piece("b", Rank.LEI, True),
            (9, 3): Piece("r", Rank.GONG, True),
            (8, 2): Piece("b", Rank.PAI, True),
            (7, 1): Piece("b", Rank.ZHA, True),
            (10, 4): Piece("r", Rank.TUAN, True),
        }, [((0, 0), "b", Rank.SI), ((2, 4), "r", Rank.JUN)]),
        good=[
            Action("flip", (2, 4)),
            Action("flip", (0, 0)),
            Action("move", (10, 4), (10, 2)),
            Action("move", (10, 4), (9, 4)),
            Action("move", (10, 4), (3, 4)),
        ],
        bad=[Action("move", (9, 3), (9, 2)), Action("move", (9, 3), (8, 3))],
    )

    # 3.5 原型 game_230423 Ply 231：守营排长死卡敌师长，严禁弃营拱手让位并自投罗网
    add(
        "CE_05_camp_pai_blocks_shi_never_abandons", "commander_evasion",
        "守营排长卡位封堵敌师长时严禁自杀式弃营走开",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 3): Piece("r", Rank.PAI, True),
            (3, 4): Piece("b", Rank.SHI, True),
            (7, 2): Piece("r", Rank.LV, True),
            (4, 1): Piece("b", Rank.TUAN, True),
        },
        good=[Action("move", (7, 2), (7, 3)), Action("move", (7, 2), (7, 1)), Action("move", (7, 2), (8, 2))],
        bad=[Action("move", (2, 3), (2, 2)), Action("move", (2, 3), (1, 3)), Action("move", (2, 3), (3, 3))],
    )

    # 3.6 暴露司令撤离边线死胡同避免被敌炸弹封门围杀
    add(
        "CE_06_si_escapes_rail_pin_trap", "commander_evasion",
        "前线铁道司令预判敌营内炸弹闪击，提前退入己方行营",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.JUN, True),
            (6, 4): Piece("r", Rank.SI, True),
            (4, 3): Piece("b", Rank.ZHA, True),
            (5, 4): Piece("b", Rank.PAI, True),
            (9, 1): Piece("r", Rank.GONG, True),
        },
        good=[Action("move", (6, 4), (7, 3))],
        bad=[Action("move", (6, 4), (5, 4)), Action("move", (6, 4), (6, 3))],
    )

    # =====================================================================
    # 维度 4：工兵保命与铁道破雷扛旗 (sapper_endgame, 6 题)
    # =====================================================================
    # 4.1 工兵铁道多弯飞行一步直取敌军旗（敌雷已清）
    add(
        "SE_01_gong_rail_turn_instant_flag", "sapper_endgame",
        "敌雷已清：工兵利用铁道连续转弯一步飞抵大本营口或直接扛旗",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (9, 4): Piece("r", Rank.GONG, True),
            (8, 2): Piece("r", Rank.SI, True),
            (3, 2): Piece("b", Rank.SI, True),
        },
        # (9,4)->(1,4)->(1,1) 铁道连续两弯飞至 (1,1)，下步必吃 (0,1) 蓝军旗！
        good=[Action("move", (9, 4), (1, 1))],
        bad=[Action("move", (8, 2), (7, 2)), Action("move", (9, 4), (9, 3))],
    )

    # 4.2 工兵铁道飞袭挖掉敌方最后一颗护旗地雷解锁扛旗
    add(
        "SE_02_gong_flies_to_clear_last_mine", "sapper_endgame",
        "工兵沿铁道绕弯精准挖除敌方最后一颗护旗地雷",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (10, 4): Piece("r", Rank.GONG, True),
            (7, 1): Piece("r", Rank.JUN, True),
            (4, 3): Piece("b", Rank.SHI, True),
        },
        good=[Action("move", (10, 4), (1, 1))],
    )

    # 4.3 全盘唯一工兵受敌团长威胁（敌尚有护旗雷），必须优先保住唯一工兵进营而非贪走大子
    add(
        "SE_03_save_last_gong_to_preserve_win_con", "sapper_endgame",
        "敌尚存护旗地雷时，优先保护己方唯一工兵退入空营免遭团长击杀",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True), (0, 2): Piece("b", Rank.LEI, True),
            (6, 0): Piece("r", Rank.GONG, True),
            (3, 0): Piece("b", Rank.TUAN, True),
            (6, 2): Piece("b", Rank.PAI, True),
            (9, 2): Piece("r", Rank.SI, True),
            (4, 3): Piece("b", Rank.LIAN, True),
        },
        good=[
            Action("move", (6, 0), (7, 1)),
            Action("move", (6, 0), (1, 1)),  # 一箭双雕：既绕第5行横铁路安全脱离团/排攻击范围，又顺手白挖敌护旗雷
        ],
        bad=[Action("move", (9, 2), (8, 2)), Action("move", (9, 2), (9, 3))],
    )

    # 4.4 协同开路：司令先吃掉封锁铁道的敌旅长，为后方工兵打开直捣军旗通道
    add(
        "SE_04_si_clears_rail_blocker_for_gong", "sapper_endgame",
        "兵种协同：司令清除铁道拦路虎，打通工兵扛旗航道",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (5, 0): Piece("r", Rank.SI, True),
            (1, 0): Piece("b", Rank.LV, True),
            (9, 0): Piece("r", Rank.GONG, True),
            (3, 2): Piece("b", Rank.JUN, True),
        },
        good=[Action("move", (5, 0), (1, 0))],
    )

    # 4.5 炸弹破壁：敌师长死守 (1,1) 护住 (0,1) 空门军旗，果断用炸弹同归于尽让工兵下步扛旗
    add(
        "SE_05_bomb_sacrifices_to_open_flag_for_gong", "sapper_endgame",
        "炸弹破壁：引爆炸弹兑掉大本营门前守将，助工兵下步直取军旗",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.SHI, True),
            (1, 4): Piece("r", Rank.ZHA, True),
            (2, 1): Piece("r", Rank.GONG, True),
            (4, 3): Piece("b", Rank.TUAN, True),
        },
        good=[Action("move", (1, 4), (1, 1))],
    )

    # 4.6 一步直接吃旗终结比赛（严禁节外生枝去吃敌司令）
    add(
        "SE_06_instant_flag_capture_over_si_kill", "sapper_endgame",
        "终局意识：工兵可一步扛旗直接获胜时，严禁分心用炸弹炸敌司令",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("r", Rank.GONG, True),
            (6, 4): Piece("r", Rank.ZHA, True),
            (3, 4): Piece("b", Rank.SI, True),
        },
        good=[Action("move", (1, 1), (0, 1))],
        bad=[Action("move", (6, 4), (3, 4))],
    )

    # =====================================================================
    # 维度 5：行营支点与锁口拓荒 (camp_pivot_opening, 6 题)
    # =====================================================================
    # 5.1 开局首枚明子在 (8,1) 时优先抢占边营支点 (7,1)/(9,1)，而非一头扎进四角漏风的中营 (8,2)
    open_board_1: Dict[Tuple[int, int], Piece] = {}
    all_open_specs = []
    # 构造 49 暗子 + 1 明子开局
    rem_pool = []
    for clr in ("r", "b"):
        for rk, cnt in ((Rank.SI, 1), (Rank.JUN, 1), (Rank.SHI, 2), (Rank.LV, 2), (Rank.TUAN, 2),
                        (Rank.YING, 2), (Rank.LIAN, 3), (Rank.PAI, 3), (Rank.GONG, 3),
                        (Rank.ZHA, 2), (Rank.LEI, 3), (Rank.QI, 1)):
            for _ in range(cnt):
                rem_pool.append((clr, rk))
    rem_pool.remove(("r", Rank.LV))
    rng_op = random.Random(20261124)
    rng_op.shuffle(rem_pool)
    open_board_1[(8, 1)] = Piece("r", Rank.LV, True)
    idx_p = 0
    for sq in PLAY_POSITIONS:
        if sq == (8, 1):
            continue
        c_, r_ = rem_pool[idx_p]
        idx_p += 1
        open_board_1[sq] = Piece(c_, r_, revealed=False)
    add(
        "CP_01_opening_side_camp_over_center_camp", "camp_pivot_opening",
        "开局首子在(8,1)时优先进驻边营支点(7,1)/(9,1)而非孤钻中营(8,2)",
        open_board_1,
        good=[Action("move", (8, 1), (7, 1)), Action("move", (8, 1), (9, 1))],
        bad=[Action("move", (8, 1), (8, 2))],
        ply=2, quiet=2,
    )

    # 5.2 原型 Ply 19：大子师长位于 (6,1) 安全推进中继站 (6,2) 衔接下半场空营群
    add(
        "CP_02_shi_advances_to_camp_relay", "camp_pivot_opening",
        "师长在(6,1)向安全中继站(6,2)推进以辐射中前场空行营",
        _fill_hidden({
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 1): Piece("r", Rank.SHI, True),
            (2, 1): Piece("b", Rank.LV, True),
            (3, 2): Piece("b", Rank.TUAN, True),
        }, [((7, 0), "r", Rank.PAI), ((7, 4), "b", Rank.LIAN), ((9, 4), "r", Rank.YING), ((0, 4), "b", Rank.SI)]),
        good=[Action("move", (6, 1), (6, 2)), Action("move", (6, 1), (7, 1))],
        bad=[Action("move", (6, 1), (6, 0))],
    )

    # 5.3 争抢咽喉空营：敌我同距前线空营 (7,3)，己方军长果断抢先一步入驻压制敌团长
    add(
        "CP_03_jun_seizes_contested_front_camp", "camp_pivot_opening",
        "前线争营：军长抢先入驻(7,3)咽喉行营压制邻格敌团长",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (8, 3): Piece("r", Rank.JUN, True),
            (6, 3): Piece("b", Rank.TUAN, True),
            (9, 1): Piece("r", Rank.GONG, True),
            (2, 1): Piece("b", Rank.SHI, True),
            (4, 1): Piece("b", Rank.GONG, True),
        },
        good=[Action("move", (8, 3), (7, 3))],
        bad=[Action("move", (9, 1), (8, 2))],
    )

    # 5.4 严禁营间无意义乱窜：中营师长在有暗子可锁口拓荒时，严禁空窜至角营白丢先手
    add(
        "CP_04_forbid_idle_camp_shuttle", "camp_pivot_opening",
        "严禁营间空窜：驻营师长无威胁时不得在(8,2)->(9,3)间空耗先手",
        _fill_hidden({
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (8, 2): Piece("r", Rank.SHI, True),
            (7, 1): Piece("r", Rank.LV, True),
            (2, 1): Piece("b", Rank.SHI, True),
        }, [((7, 2), "r", Rank.TUAN), ((8, 1), "b", Rank.PAI), ((3, 3), "b", Rank.JUN)]),
        good=[Action("flip", (7, 2)), Action("flip", (8, 1))],
        bad=[
            Action("move", (8, 2), (9, 1)),
            Action("move", (8, 2), (9, 3)),
            Action("move", (8, 2), (7, 3)),
        ],
    )

    # 5.5 锁口翻棋优于漏口翻棋：已控 (7,1) 且 (8,2) 已占时，翻零漏口 (7,0) 优于去翻紧邻空营 (2,3)/(3,2) 的敌境暗格
    add(
        "CP_05_lock_flip_over_leaky_flip", "camp_pivot_opening",
        "依托己方双营联防翻锁口暗格，严禁盲翻敌境空营旁漏口暗格送据点",
        _fill_hidden({
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (7, 1): Piece("r", Rank.JUN, True),
            (8, 2): Piece("r", Rank.LV, True),
        }, [((7, 0), "b", Rank.YING), ((2, 4), "b", Rank.SHI), ((3, 3), "r", Rank.PAI)]),
        good=[Action("flip", (7, 0))],
        bad=[Action("flip", (2, 4)), Action("flip", (3, 3))],
    )

    # 5.6 深入敌境拔点占营：己方司令压入敌半场，优先抢占敌腹地中心行营 (3,2) 锁死全场
    add(
        "CP_06_si_captures_enemy_center_camp", "camp_pivot_opening",
        "深入敌腹：司令抢占敌方中心行营(3,2)形成全场辐射压制",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (4, 2): Piece("r", Rank.SI, True),
            (2, 1): Piece("b", Rank.TUAN, True),
            (2, 3): Piece("b", Rank.YING, True),
            (8, 2): Piece("r", Rank.GONG, True),
        },
        good=[Action("move", (4, 2), (3, 2))],
        bad=[Action("move", (4, 2), (5, 2))],
    )

    # =====================================================================
    # 维度 6：优势破循环与收官突破 (anti_loop_conversion, 6 题)
    # =====================================================================
    # 6.1 70 步限步临门一脚（quiet=68）：大优局面必须立即吃子重置无吃子时钟，严禁静步触发 70 步判和！
    add(
        "AL_01_reset_quiet_clock_at_68_when_winning", "anti_loop_conversion",
        "无吃子时钟达 68/70 临界：大优方必须果断吃子重置时钟，严禁静步被判和",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (5, 0): Piece("r", Rank.SI, True),
            (4, 0): Piece("b", Rank.PAI, True),
            (9, 4): Piece("r", Rank.GONG, True),
            (8, 1): Piece("r", Rank.JUN, True),
        },
        good=[Action("move", (5, 0), (4, 0))],
        bad=[Action("move", (8, 1), (7, 1)), Action("move", (8, 1), (9, 1)), Action("move", (9, 4), (8, 4))],
        quiet=68, ply=180,
    )

    # 6.2 优势方主动变招规避三次重复判和：走 (6,0)->(5,0) 将命中 avoid 判和，必须改走破局路线 (6,0)->(6,1) 或调工兵上轨
    add(
        "AL_02_winning_side_avoids_repetition_draw", "anti_loop_conversion",
        "胜势规避三次重复：严禁走重复局面着法白送和棋，应调动工兵推进收官",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 0): Piece("r", Rank.SI, True),
            (10, 4): Piece("r", Rank.GONG, True),
            (2, 1): Piece("b", Rank.PAI, True),
        },
        good=[
            Action("move", (10, 4), (3, 0)),  # 2v1 工兵逆推残局库证实的全场唯一 dtm=5 最短绝杀解
            Action("move", (10, 4), (1, 4)),
            Action("move", (10, 4), (5, 4)),
            Action("move", (10, 4), (6, 4)),
            Action("move", (6, 0), (1, 0)),
            Action("move", (6, 0), (2, 0)),
            Action("move", (6, 0), (3, 0)),
            Action("move", (6, 0), (5, 0)),
            Action("move", (6, 0), (7, 1)),
        ],
        bad=[Action("move", (6, 0), (7, 0))],
        avoid_after_moves=[Action("move", (6, 0), (7, 0))],
        quiet=16, ply=140,
    )

    # 6.3 优势方以大兑小破营口：敌连长卡在唯一通道 (1,0) 阻挡工兵挖护旗雷，我方旅长果断吃掉连长清道而非往返踱步
    add(
        "AL_03_clear_chokepoint_for_endgame_breakthrough", "anti_loop_conversion",
        "优势清道破僵：旅长果断歼灭铁道咽喉敌连长，放后方工兵挖雷拔旗",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (4, 0): Piece("r", Rank.LV, True),
            (1, 0): Piece("b", Rank.LIAN, True),
            (8, 0): Piece("r", Rank.GONG, True),
            (4, 3): Piece("b", Rank.PAI, True),
        },
        good=[Action("move", (4, 0), (1, 0))],
        bad=[Action("move", (4, 0), (5, 0)), Action("move", (4, 0), (4, 1))],
        quiet=30, ply=150,
    )

    # 6.4 优势方同级硬兑清障：我方手握军长+双工兵绝对胜势，敌师长封锁 (1,1) 大本营前铁道，我方师长果断同级兑掉敌师长彻底破防！
    add(
        "AL_04_winning_equal_trade_simplification", "anti_loop_conversion",
        "胜势简化兑子：手握军长与工兵时，果断用师长同级兑掉敌唯一守门师长",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.SHI, True),
            (1, 4): Piece("r", Rank.SHI, True),
            (5, 0): Piece("r", Rank.JUN, True),
            (6, 0): Piece("r", Rank.GONG, True),
        },
        good=[Action("move", (1, 4), (1, 1))],
        bad=[Action("move", (1, 4), (2, 4)), Action("move", (5, 0), (6, 0))],
        quiet=25, ply=160,
    )

    # 6.5 劣势方利用 69/70 限步规则顽强守和：己方严重落后但 quiet=69，只需安全静步一回合即达成 70 步规则和棋，严禁手贱吃小兵重置时钟自寻死路！
    add(
        "AL_05_losing_side_claims_70ply_draw", "anti_loop_conversion",
        "劣势规则谋和：无吃子 69/70 步且子力崩盘时，安全静步即可判和，严禁吃子重置时钟判负",
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (7, 1): Piece("r", Rank.TUAN, True),
            (7, 0): Piece("b", Rank.PAI, True),
            (2, 0): Piece("b", Rank.SI, True),
            (3, 4): Piece("b", Rank.JUN, True),
            (5, 4): Piece("b", Rank.GONG, True),
        },
        good=[
            Action("move", (7, 1), (8, 2)),
            Action("move", (7, 1), (8, 1)),
            Action("move", (7, 1), (8, 0)),
            Action("move", (7, 1), (6, 1)),
            Action("move", (7, 1), (6, 0)),
            Action("move", (7, 1), (6, 2)),
            Action("move", (7, 1), (7, 2)),
        ],
        bad=[Action("move", (7, 1), (7, 0))],
        quiet=69, ply=210,
    )

    # 6.6 终局困毙绞杀：敌仅剩 1 枚排长在 (0,0) 被 (0,1) 己军旗与 (1,0) 空位夹角限制，己方司令一步卡住 (1,0) 或直接歼灭完成终结
    add(
        "AL_06_clean_finish_last_mobile_enemy", "anti_loop_conversion",
        "干净收官：果断全歼敌方最后一枚可动棋子直接困毙获胜，拒绝拖沓空走",
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (0, 2): Piece("b", Rank.LEI, True),
            (4, 0): Piece("r", Rank.SI, True),
            (1, 0): Piece("b", Rank.PAI, True),
        },
        good=[Action("move", (4, 0), (1, 0))],
        bad=[Action("move", (4, 0), (5, 0)), Action("move", (4, 0), (4, 1))],
        quiet=20, ply=170,
    )

    return puzzles


# 类型别名兼容辅助
Iterable_Actions = Sequence[Action]


# ---------------------------------------------------------------- 统一评测代理构造

class JBSAgentAdapter:
    """将不同架构的引擎统一包装为 `(state, topn, avoid, history_counts) -> List[(Action, float)]`。"""

    def __init__(self, name: str, fn: Callable[[GameState, int, Optional[Set], Optional[Dict]], List[Tuple[Action, float]]]):
        self.name = name
        self._fn = fn

    def choose_actions(self, state: GameState, topn: int = 3,
                       avoid: Optional[Set] = None,
                       history_counts: Optional[Dict] = None) -> List[Tuple[Action, float]]:
        res = self._fn(state, topn, avoid, history_counts)
        if not res:
            acts = state.legal_actions()
            return [(acts[0], 0.0)] if acts else []
        return res

    def select_action(self, state: GameState,
                      avoid: Optional[Set] = None,
                      history_counts: Optional[Dict] = None) -> Action:
        return self.choose_actions(state, topn=1, avoid=avoid, history_counts=history_counts)[0][0]


def make_jbs_agent(spec: str, *,
                   model_path: Optional[str] = None,
                   device: str = "cuda",
                   time_limit_ms: int = 500,
                   seed: int = 2026) -> JBSAgentAdapter:
    """根据可读规格字符串构造统一评测代理。

    支持：
      - `search2`                  : 旧版 P0 PIMC Alpha-Beta 基线
      - `expert2` / `expert3` / `expert4` : 纯 C++ 专家搜索引擎（按指定层数/时限）
      - `nn_policy`                : 纯神经网络单次前向 Policy（0 搜索）
      - `nn_mcts_48` / `nn_mcts_96`: 纯随机机会树 MCTS
      - `hybrid3`                  : 轻量混合代理 HybridAgent
      - `p4_hybrid` / `p4hybrid`   : 现役最强双阶段安全走廊 + GPU 战略 MCTS 混合引擎
    """
    import torch
    from .ai import default_v3_model_path
    eff_dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    mp = model_path or default_v3_model_path()
    raw_spec = spec
    eng_weights: Optional[EvalWeights] = None
    if "_nnue" in spec:
        base_sp, tail = spec.split("_nnue", 1)
        nw = (int(tail) / 100.0) if (tail and tail.isdigit()) else 0.65
        eng_weights = EvalWeights(nnue_weight=nw)
        spec = base_sp

    if spec == "search2":
        ag = Agent(SearchConfig(depth=2, samples=4), weights=eng_weights, seed=seed)
        return JBSAgentAdapter(raw_spec, lambda st, k, av, hc: ag.choose_actions(st, topn=k, avoid=av))

    if spec.startswith("apk"):
        from .apk_agent import ApkNativeAgent
        tail = spec[3:].lstrip("_")
        if tail == "master":
            ag = ApkNativeAgent(level="advanced", depth=6, time_limit_ms=max(200, time_limit_ms), seed=seed)
        elif tail in ("beginner", "intermediate", "advanced"):
            ag = ApkNativeAgent(level=tail, time_limit_ms=max(100, time_limit_ms), seed=seed)
        else:
            ag = ApkNativeAgent(level="advanced", time_limit_ms=max(200, time_limit_ms), seed=seed)
        return JBSAgentAdapter(raw_spec, lambda st, k, av, hc: ag.choose_actions(st, topn=k, avoid=av))

    if spec.startswith("expert"):
        suffix = spec.replace("expert", "")
        d = int(suffix) if suffix.isdigit() else 3
        ag = ExpertAgent(SearchConfig(depth=d, time_limit_ms=max(50, time_limit_ms)), weights=eng_weights, seed=seed)
        return JBSAgentAdapter(raw_spec, lambda st, k, av, hc: ag.choose_actions(st, topn=k, avoid=av))

    if spec == "nn_policy":
        ag = NNAgent(model_path=mp, simulations=0, device=eff_dev, seed=seed)
        return JBSAgentAdapter(f"nn_policy({os.path.basename(mp)})",
                               lambda st, k, av, hc: ag.choose_actions(st, topn=k, avoid=av, history_counts=hc))

    if spec.startswith("nn_mcts"):
        parts = spec.split("_")
        sims = int(parts[-1]) if parts[-1].isdigit() else 48
        ag = NNAgent(model_path=mp, simulations=sims, device=eff_dev, seed=seed, use_gumbel=False)
        return JBSAgentAdapter(f"nn_mcts_{sims}({os.path.basename(mp)})",
                               lambda st, k, av, hc: ag.choose_actions(st, topn=k, avoid=av, history_counts=hc))

    if spec.startswith("gumbel_mcts"):
        parts = spec.split("_")
        sims = int(parts[-1]) if parts[-1].isdigit() else 48
        ag = NNAgent(model_path=mp, simulations=sims, device=eff_dev, seed=seed, use_gumbel=True)
        return JBSAgentAdapter(f"gumbel_mcts_{sims}({os.path.basename(mp)})",
                               lambda st, k, av, hc: ag.choose_actions(st, topn=k, avoid=av, history_counts=hc))

    if spec.startswith("hybrid"):
        suffix = spec.replace("hybrid", "")
        d = int(suffix) if suffix.isdigit() else 3
        ag = HybridAgent(model_path=mp, search_depth=d, time_limit_ms=time_limit_ms,
                         weights=eng_weights, device=eff_dev, seed=seed)
        return JBSAgentAdapter(f"{raw_spec}({os.path.basename(mp)})",
                               lambda st, k, av, hc: ag.choose_actions(st, topn=k, avoid=av, history_counts=hc))

    if spec in ("p4_hybrid", "p4hybrid"):
        eff_ms = max(250, time_limit_ms)
        ag = HybridDecisionEngine(
            model_path=mp, k_worlds=8, candidate_k=12,
            tactical_depth=6, time_limit_ms=eff_ms,
            weights=eng_weights,
            device=eff_dev, seed=seed,
        )
        return JBSAgentAdapter(f"{raw_spec}({os.path.basename(mp)},{eff_ms}ms)",
                               lambda st, k, av, hc: ag.choose_actions(st, topn=k, avoid=av, history_counts=hc))

    raise ValueError(f"不支持的 JBS 评测引擎规格: {spec}")


# ---------------------------------------------------------------- L1 六维标准题库评测

def _compute_oracle_scores(puzzles: Sequence[TacticalPuzzle],
                           oracle_depth: int = 3,
                           oracle_ms: int = 1200) -> Dict[str, Dict[Action, float]]:
    """用深层 C++ 专家搜索预先计算每道题所有合法动作的参考价值，用于量化 EV Regret（分值遗憾）。"""
    eng = ExpertSearchEngine(weights=EvalWeights(), seed=2026)
    oracle_map: Dict[str, Dict[Action, float]] = {}
    for pz in puzzles:
        eng.tt.clear()
        eng.qtt.clear()
        eng.killers = [[None, None] for _ in range(64)]
        eng.history.clear()
        _, _, stats = eng.search(
            pz.state, max_depth=oracle_depth, time_limit_ms=oracle_ms,
            avoid=pz.avoid_keys or None, exact_root_scores=True,
        )
        sc_dict: Dict[Action, float] = {}
        for act, sc in stats.root_scores:
            # 缩放到 [-300, +300] 区间避免 WIN_SCORE (1e6) 吞没常规遗憾均值
            sc_dict[act] = max(-300.0, min(300.0, float(sc)))
        oracle_map[pz.puzzle_id] = sc_dict
    return oracle_map


def evaluate_jbs_l1(agent: JBSAgentAdapter,
                    puzzles: Optional[Sequence[TacticalPuzzle]] = None,
                    oracle_map: Optional[Dict[str, Dict[Action, float]]] = None) -> Dict[str, Any]:
    """在 36 道六维棋理题库上评测单个引擎，返回百分制雷达与错题明细。"""
    puzzles = list(puzzles) if puzzles is not None else build_jbs_l1_puzzles()
    if oracle_map is None:
        oracle_map = _compute_oracle_scores(puzzles)

    t0 = time.perf_counter()
    dim_buckets: Dict[str, List[Dict[str, Any]]] = {d: [] for d in L1_DIMENSIONS}
    details: List[Dict[str, Any]] = []

    for pz in puzzles:
        scored = agent.choose_actions(
            pz.state, topn=3,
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
        ev_regret = 0.0 if is_top1 else max(0.0, min(120.0, best_good_ev - chosen_ev))

        if is_top1:
            pts = 100.0
        elif is_blunder:
            pts = 0.0
        elif is_top3:
            pts = 65.0
        elif ev_regret <= 6.0:
            pts = 50.0
        else:
            pts = 20.0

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
    for dim_key, dim_cn in L1_DIMENSIONS.items():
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


# ---------------------------------------------------------------- L2 复式同牌微战区接力赛

def _play_single_micro_game(
    init_state: GameState,
    agent_seat0: JBSAgentAdapter,
    agent_seat1: JBSAgentAdapter,
    *,
    max_extra_plies: int = 160,
) -> Dict[str, Any]:
    """在给定微战区初始局面上完整对弈一局，精确统计胜负、收官手数与各自往复踱步次数。"""
    st = init_state.copy()
    start_ply = st.ply
    hard_cap_ply = st.ply + max_extra_plies

    seen: Counter = Counter([position_key(st)])
    # 按座位记录最近两次移动 (frm, to)，检测 A->B 后紧接 B->A 的同座位往复踱步
    last_moves: Dict[int, List[Tuple[Tuple[int, int], Tuple[int, int]]]] = {0: [], 1: []}
    decisions = {0: 0, 1: 0}
    move_decisions = {0: 0, 1: 0}
    ping_pongs = {0: 0, 1: 0}
    eval_weights = EvalWeights()
    _, _, f0_sym, f1_sym = evaluate_expert_dual(st, w=eval_weights)
    last_sym_eval = 0.5 * (f0_sym - f1_sym)

    while not st.is_terminal() and st.ply < hard_cap_ply:
        acts = st.legal_actions()
        if not acts:
            st.winner = 1 - st.turn
            st.win_reason = "immobilized"
            break

        seat = st.turn
        cur_agent = agent_seat0 if seat == 0 else agent_seat1
        rep_lim = st.cfg.repetition_draw_count
        avoid_set = {k for k, cnt in seen.items() if cnt >= rep_lim - 1} if rep_lim > 1 else None

        act = cur_agent.select_action(st, avoid=avoid_set, history_counts=seen)
        if act not in acts:
            act = acts[0]

        decisions[seat] += 1
        if act.kind == "move" and act.to is not None:
            move_decisions[seat] += 1
            hist_m = last_moves[seat]
            if hist_m and hist_m[-1][0] == act.to and hist_m[-1][1] == act.frm:
                ping_pongs[seat] += 1
            hist_m.append((act.frm, act.to))
        else:
            last_moves[seat].clear()

        st = st.apply(act)
        if not st.is_terminal():
            pk = position_key(st)
            seen[pk] += 1
            if rep_lim > 0 and seen[pk] >= rep_lim:
                st.winner = -1
                st.win_reason = "repetition"
                break
            if (st.ply - start_ply) % 6 == 0:
                _, _, f0_sym, f1_sym = evaluate_expert_dual(st, w=eval_weights)
                last_sym_eval = 0.5 * (f0_sym - f1_sym)

    if not st.is_terminal():
        st.winner = -1
        st.win_reason = "micro_ply_cap"

    if st.winner == 0:
        final_sym_delta = 300.0
    elif st.winner == 1:
        final_sym_delta = -300.0
    else:
        final_sym_delta = float(last_sym_eval)

    return {
        "winner": st.winner,
        "reason": st.win_reason or "draw",
        "plies_played": st.ply - start_ply,
        "decisions": decisions,
        "move_decisions": move_decisions,
        "ping_pongs": ping_pongs,
        "sym_delta_seat0": final_sym_delta,
    }


def run_jbs_l2_duplicate(
    spec_a: str,
    spec_b: str,
    *,
    boards_per_track: int = 8,
    tracks: Sequence[str] = MICRO_TRACKS,
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
    device: str = "cuda",
    time_limit_ms: int = 350,
    seed: int = 20261124,
) -> Dict[str, Any]:
    """执行复式桥牌同牌换边微战区接力赛（每块牌面先后手严格互换各赛 1 局）。"""
    t0 = time.perf_counter()
    cfg = RuleConfig()
    agent_a = make_jbs_agent(spec_a, model_path=model_a, device=device, time_limit_ms=time_limit_ms, seed=seed + 1)
    agent_b = make_jbs_agent(spec_b, model_path=model_b, device=device, time_limit_ms=time_limit_ms, seed=seed + 2)

    wins_a = draws = losses_a = 0
    paired_scores: List[float] = []
    paired_deltas: List[float] = []
    reasons: Counter = Counter()

    # 过程行为指标累加器（严格区分 A 与 B）
    dec_a = dec_b = 0
    mv_dec_a = mv_dec_b = 0
    pp_a = pp_b = 0
    win_plies_a: List[int] = []
    win_plies_b: List[int] = []
    all_plies: List[int] = []

    # 专项：优势转化率（fortress_breaker 先手执红攻坚）与劣势守和率（后手执蓝守御）
    fb_atk_games = 0
    fb_atk_wins_a = fb_atk_wins_b = 0
    fb_def_holds_a = fb_def_holds_b = 0

    track_stats: Dict[str, Dict[str, Any]] = {}

    for t_idx, track in enumerate(tracks):
        tw = td = tl = 0
        t_plies: List[int] = []
        for b_idx in range(boards_per_track):
            board_rng = random.Random(seed * 1009 + t_idx * 97 + b_idx)
            init_st = gen_micro_scenario(track, board_rng, cfg=cfg)

            # 第 1 局：A 执先（seat 0），B 执后（seat 1）
            g0 = _play_single_micro_game(init_st, agent_a, agent_b)
            # 第 2 局：B 执先（seat 0），A 执后（seat 1）—— 完全相同牌面与暗子底牌！
            g1 = _play_single_micro_game(init_st, agent_b, agent_a)

            # 统计第 1 局（A=seat0, B=seat1）
            s0_a = 1.0 if g0["winner"] == 0 else (0.0 if g0["winner"] == 1 else 0.5)
            if g0["winner"] == 0:
                wins_a += 1; tw += 1; win_plies_a.append(g0["plies_played"])
            elif g0["winner"] == 1:
                losses_a += 1; tl += 1; win_plies_b.append(g0["plies_played"])
            else:
                draws += 1; td += 1
            reasons[g0["reason"]] += 1

            dec_a += g0["decisions"][0]; dec_b += g0["decisions"][1]
            mv_dec_a += g0["move_decisions"][0]; mv_dec_b += g0["move_decisions"][1]
            pp_a += g0["ping_pongs"][0]; pp_b += g0["ping_pongs"][1]

            # 统计第 2 局（B=seat0, A=seat1）
            s1_a = 1.0 if g1["winner"] == 1 else (0.0 if g1["winner"] == 0 else 0.5)
            if g1["winner"] == 1:
                wins_a += 1; tw += 1; win_plies_a.append(g1["plies_played"])
            elif g1["winner"] == 0:
                losses_a += 1; tl += 1; win_plies_b.append(g1["plies_played"])
            else:
                draws += 1; td += 1
            reasons[g1["reason"]] += 1

            dec_b += g1["decisions"][0]; dec_a += g1["decisions"][1]
            mv_dec_b += g1["move_decisions"][0]; mv_dec_a += g1["move_decisions"][1]
            pp_b += g1["ping_pongs"][0]; pp_a += g1["ping_pongs"][1]

            all_plies.extend([g0["plies_played"], g1["plies_played"]])
            t_plies.extend([g0["plies_played"], g1["plies_played"]])
            paired_scores.append(s0_a + s1_a)
            paired_deltas.append(g0["sym_delta_seat0"] - g1["sym_delta_seat0"])

            if track == "fortress_breaker":
                fb_atk_games += 1
                if g0["winner"] == 0:
                    fb_atk_wins_a += 1
                if g1["winner"] == 0:
                    fb_atk_wins_b += 1
                if g1["winner"] in (-1, 1):  # A 在 g1 执后守御未输
                    fb_def_holds_a += 1
                if g0["winner"] in (-1, 1):  # B 在 g0 执后守御未输
                    fb_def_holds_b += 1

        tn = max(1, tw + td + tl)
        track_stats[track] = {
            "games": tw + td + tl,
            "wins_a": tw,
            "draws": td,
            "losses_a": tl,
            "score_rate_a": round((tw + 0.5 * td) / tn, 4),
            "avg_plies": round(sum(t_plies) / max(1, len(t_plies)), 1),
        }

    total_games = max(1, wins_a + draws + losses_a)
    pts_a = wins_a + 0.5 * draws
    score_rate = pts_a / total_games
    ci_lo, ci_hi = wilson_ci(pts_a, total_games)
    elo_diff = 0.0
    if 0.001 < score_rate < 0.999:
        elo_diff = -400.0 * math.log10(1.0 / score_rate - 1.0)
    elif score_rate >= 0.999:
        elo_diff = 800.0
    else:
        elo_diff = -800.0

    loop_draws = reasons["repetition"] + reasons["no_capture"] + reasons["micro_ply_cap"]

    return {
        "agent_a": agent_a.name,
        "agent_b": agent_b.name,
        "spec_a": spec_a,
        "spec_b": spec_b,
        "total_games": total_games,
        "boards_per_track": boards_per_track,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "score_rate_a": round(score_rate, 4),
        "decisive_win_rate_a": round(wins_a / max(1, wins_a + losses_a), 4),
        "elo_diff_a": round(elo_diff, 1),
        "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "paired_z": paired_z_test(paired_scores),
        "paired_delta": paired_delta_test(paired_deltas),
        "sprt": sprt_trinomial(wins_a, draws, losses_a),
        "end_reasons": dict(reasons),
        "loop_or_limit_draw_rate": round(loop_draws / total_games, 4),
        "avg_plies": round(sum(all_plies) / max(1, len(all_plies)), 1),
        "quality_metrics": {
            "adv_conversion_rate_a": round(fb_atk_wins_a / max(1, fb_atk_games), 4),
            "adv_conversion_rate_b": round(fb_atk_wins_b / max(1, fb_atk_games), 4),
            "fortress_hold_rate_a": round(fb_def_holds_a / max(1, fb_atk_games), 4),
            "fortress_hold_rate_b": round(fb_def_holds_b / max(1, fb_atk_games), 4),
            "ping_pong_per_100_moves_a": round(100.0 * pp_a / max(1, mv_dec_a), 2),
            "ping_pong_per_100_moves_b": round(100.0 * pp_b / max(1, mv_dec_b), 2),
            "avg_win_plies_a": round(sum(win_plies_a) / len(win_plies_a), 1) if win_plies_a else None,
            "avg_win_plies_b": round(sum(win_plies_b) / len(win_plies_b), 1) if win_plies_b else None,
        },
        "tracks": track_stats,
    }
