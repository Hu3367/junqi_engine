"""P0 / P1 官方 APK 长捉判负规则（code 22 '%s长捉判负'）与驻营炸弹双捉威胁测试：
1. P0 裁判层：单方大子连续长捉营外小子达 repetition_draw_count 次判长捉方负；
   双方互捉、炸弹/同级循环或营间互倒仍判对称循环和棋；
2. P1 子树双端逐位等价：C++ 与 Python ExpertSearchEngine 在长捉循环局面下 d=4/5 分值误差 < 1e-11；
3. P1 根节点非对称规避：长捉方临近第 3 次重复时视作判负禁手严禁落子，被捉逃跑方免除重复罚分；
4. P1 驻营炸弹迈出营外双捉敌军长/师长（BOTH_DIE）不再被误扣 -18.5 守营罚分。
"""
from __future__ import annotations

from collections import Counter

from junqi.config import EvalWeights, RuleConfig
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.micro_sandbox import make_conserved_state
from junqi.nnue import ensure_default_nnue_loaded
from junqi.rules import Rank
from junqi.search import ExpertSearchEngine, compute_root_urgency_adjustment
from junqi.state import (Action, Piece, adjudicate_repetition,
                         classify_root_repetition_move, position_key)


def _make_si_chases_jun_rect_state() -> object:
    """构造第一局第 59 手移开 (10,2) 排长后的经典 2x3 底线铁道矩形：
    红司令在 (11,3)，蓝军长在 (11,1)，(10,1)-(10,2)-(10,3) 铁道畅通。
    """
    return make_conserved_state(
        {
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (11, 4): Piece("r", Rank.QI, True),
            (9, 4): Piece("r", Rank.LEI, True),
            (11, 3): Piece("r", Rank.SI, True),
            (11, 1): Piece("b", Rank.JUN, True),
            (2, 1): Piece("r", Rank.PAI, True),
            (7, 1): Piece("b", Rank.PAI, True),
        },
        turn=0,
        seat_color={0: "r", 1: "b"},
        quiet=4,
        ply=60,
        cfg=RuleConfig(repetition_draw_count=3, perpetual_chase_loss=True),
    )


def test_p0_perpetual_chase_adjudicates_chaser_loss():
    st = _make_si_chases_jun_rect_state()
    # 先由红司令走 (11,3)->(11,2) 开启第 1 次捉军长 (11,1)
    a0 = Action("move", (11, 3), (11, 2))
    nxt = st.apply(a0)
    steps = [(st, a0, nxt)]
    st = nxt
    seen = Counter([position_key(st)])

    # 循环两个完整回合（共再出现 2 次相同局面 -> seen == 3，红司令共 5 次捉蓝军长）
    loop_acts = [
        Action("move", (11, 1), (10, 1)),  # 蓝军逃上铁道
        Action("move", (11, 2), (10, 2)),  # 红司追上铁道捉 (10,1)
        Action("move", (10, 1), (11, 1)),  # 蓝军逃回底线
        Action("move", (10, 2), (11, 2)),  # 红司追回底线捉 (11,1)
    ] * 2
    for ac in loop_acts:
        nxt = st.apply(ac)
        steps.append((st, ac, nxt))
        st = nxt
        seen[position_key(st)] += 1
        if seen[position_key(st)] >= st.cfg.repetition_draw_count:
            w, reason = adjudicate_repetition(steps, st)
            assert w == 1 and reason == "perpetual_chase"
            break
    else:
        raise AssertionError("Expected 3-fold repetition to trigger")


def test_p0_non_chase_and_mutual_chase_remain_draw():
    # 1. 行营互倒属普通重复和棋
    st_idle = make_conserved_state(
        {
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (2, 1): Piece("r", Rank.SI, True),
            (7, 1): Piece("b", Rank.JUN, True),
        },
        turn=0,
        seat_color={0: "r", 1: "b"},
        quiet=10,
        ply=80,
        cfg=RuleConfig(repetition_draw_count=3, perpetual_chase_loss=True),
    )
    seen = Counter([position_key(st_idle)])
    steps = []
    idle_loop = [
        Action("move", (2, 1), (3, 2)),
        Action("move", (7, 1), (8, 2)),
        Action("move", (3, 2), (2, 1)),
        Action("move", (8, 2), (7, 1)),
    ] * 2
    cur = st_idle
    for ac in idle_loop:
        nx = cur.apply(ac)
        steps.append((cur, ac, nx))
        cur = nx
        seen[position_key(cur)] += 1
    assert seen[position_key(cur)] == 3
    w, reason = adjudicate_repetition(steps, cur)
    assert w == -1 and reason == "repetition"

    # 2. 双方互捉（红司捉蓝排、蓝军捉红工）判对称循环和棋
    st_mut = make_conserved_state(
        {
            (0, 1): Piece("b", Rank.QI, True),
            (11, 1): Piece("r", Rank.QI, True),
            (2, 0): Piece("r", Rank.SI, True),
            (3, 1): Piece("b", Rank.PAI, True),
            (8, 4): Piece("b", Rank.JUN, True),
            (6, 3): Piece("r", Rank.GONG, True),
        },
        turn=0,
        seat_color={0: "r", 1: "b"},
        quiet=4,
        ply=70,
        cfg=RuleConfig(repetition_draw_count=3, perpetual_chase_loss=True),
    )
    # 红司 (2,0)->(3,0) 捉蓝排(3,1)，蓝军 (8,4)->(6,4) 捉红工(6,3)
    mut_steps = []
    cur = st_mut
    for ac in [
        Action("move", (2, 0), (3, 0)),
        Action("move", (8, 4), (6, 4)),
        Action("move", (3, 0), (2, 0)),
        Action("move", (6, 4), (8, 4)),
    ] * 2:
        nx = cur.apply(ac)
        mut_steps.append((cur, ac, nx))
        cur = nx
    w_m, r_m = adjudicate_repetition(mut_steps, cur)
    assert w_m == -1 and r_m == "repetition"


def test_p1_cpp_python_bit_exact_and_root_chase_forfeit():
    ensure_default_nnue_loaded()
    st = _make_si_chases_jun_rect_state()
    # 先推进到红司已在 (10,2)、蓝军在 (10,1) 的追逐中段
    st1 = st.apply(Action("move", (11, 3), (11, 2)))
    st2 = st1.apply(Action("move", (11, 1), (10, 1)))
    st3 = st2.apply(Action("move", (11, 2), (10, 2)))

    eng_cpp = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.25), use_cpp_search=True, use_lmr=False)
    eng_py = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.25), use_cpp_search=False, use_lmr=False)
    _, sc_cpp, st_cpp = eng_cpp.search(st3, max_depth=5, time_limit_ms=0, exact_root_scores=True)
    _, sc_py, st_py = eng_py.search(st3, max_depth=5, time_limit_ms=0, exact_root_scores=True)
    assert abs(sc_cpp - sc_py) < 1e-11
    d_cpp = dict(st_cpp.root_scores)
    d_py = dict(st_py.root_scores)
    for k in d_cpp:
        assert abs(d_cpp[k] - d_py[k]) < 1e-11, f"{k}: {d_cpp[k]} vs {d_py[k]}"

    # 根节点分类：红司若在 avoid 边缘继续走 (10,2)->(11,2) 捉 (11,1) 属判负禁手，而蓝军 (10,1)->(11,1) 属合法逃跑豁免
    assert classify_root_repetition_move(st3, Action("move", (10, 1), (11, 1))) == "flee_chase_exempt"
    st4 = st3.apply(Action("move", (10, 1), (11, 1)))
    chase_act = Action("move", (10, 2), (11, 2))
    assert classify_root_repetition_move(st4, chase_act) == "loss_by_my_chase"

    hyb = HybridDecisionEngine(tactical_depth=4, time_limit_ms=400, seed=2026)
    avoid_set = {position_key(st4.apply(chase_act))}
    picked = hyb.choose_actions(st4, topn=1, avoid=avoid_set)[0][0]
    assert picked != chase_act, "Chaser must never choose perpetual-chase forfeit move!"


def test_p1_camp_bomb_stepping_out_to_fork_brass_not_penalized():
    """复刻第三局：驻营蓝炸弹 (4,1)* 踏上 (4,0) 纵铁双捉红军长 (1,0) 与红师长 (1,4)，不应被扣 -18.5 守营罚分。"""
    st = make_conserved_state(
        {
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (4, 1): Piece("b", Rank.ZHA, True),
            (7, 1): Piece("b", Rank.SHI, True),
            (8, 2): Piece("b", Rank.SHI, True),
            (1, 0): Piece("r", Rank.JUN, True),
            (1, 4): Piece("r", Rank.SHI, True),
            (1, 2): Piece("r", Rank.LEI, False),  # 保留 1 颗暗子触发 hid_now > 0
        },
        turn=1,
        seat_color={0: "r", 1: "b"},
        quiet=6,
        ply=176,
        cfg=RuleConfig(),
    )
    urg = compute_root_urgency_adjustment(st, Action("move", (4, 1), (4, 0)))
    assert urg >= -1.0, f"Expected camp bomb rail fork to not suffer -18.5 camp-hold penalty, got {urg}"
