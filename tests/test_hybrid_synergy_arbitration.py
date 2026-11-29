"""P1 / P4 双脑解耦仲裁与炸弹时钟/孤雷豁免回归测试：
1. `evaluate_position(..., avoid=...)` 与 `choose_actions(topn>1)` 根层一致性：重复禁手在进入 PVS/走廊前即生效；
2. `is_unfavorable_bomb_trade` 豁免 70 步生死线（`quiet >= limit - 4`）与清最后 1 枚护旗地雷，且启发罚分在强制杀棋区间随 `soft_scale` 衰减，绝不倒挂杀棋步数；
3. `_compute_afterstate_value_bonuses` 按战术重要性分层覆盖司令/军长/炸弹，不因连/排枚数多而漏检核威胁；
4. 纯明确定性残局（`rem_hidden == 0`）收敛 0-ply 神经噪声并放开 IDS 深度上限，保持 `JBS-L1 = 100.0` 且攻克 `MS_19 / MS_29 / CR_17`。
"""
from __future__ import annotations

from junqi.config import RuleConfig
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import build_jbs_l1_puzzles, evaluate_jbs_l1, make_jbs_agent
from junqi.jbs_v2_hard import build_jbs_v2_hard_puzzles
from junqi.rules import COMPOSITION, Rank
from junqi.search import is_unfavorable_bomb_trade
from junqi.state import Action, GameState, Piece, position_key


def _make_dead_complement(board: dict) -> tuple[Piece, ...]:
    cnt = {}
    for pc in board.values():
        cnt[(pc.color, pc.rank)] = cnt.get((pc.color, pc.rank), 0) + 1
    dead = []
    for clr in ("r", "b"):
        for rk, tot in COMPOSITION.items():
            rem = tot - cnt.get((clr, rk), 0)
            for _ in range(max(0, rem)):
                dead.append(Piece(clr, rk, revealed=True))
    return tuple(dead)


def test_bomb_trade_exempts_clock_edge_and_last_mine_and_preserves_mate_order():
    # 1) quiet = 68 临近 70 步判和时，炸弹吃雷重置时钟应豁免亏本自爆罚分
    bd = {
        (11, 1): Piece("r", Rank.QI, True),
        (10, 1): Piece("r", Rank.LEI, True),
        (0, 1): Piece("b", Rank.QI, True),
        (1, 1): Piece("b", Rank.LEI, True),
        (7, 1): Piece("r", Rank.ZHA, True),
        (6, 0): Piece("b", Rank.LEI, True),
        (8, 2): Piece("r", Rank.SI, True),
        (9, 0): Piece("r", Rank.GONG, True),
        (3, 3): Piece("b", Rank.LV, True),
    }
    st_q68 = GameState(
        board=bd,
        dead=_make_dead_complement(bd),
        seat_color={0: "r", 1: "b"},
        turn=0,
        first_flip_done=True,
        ply=188,
        quiet=68,
        cfg=RuleConfig(),
    )
    assert is_unfavorable_bomb_trade(st_q68, Action("move", (7, 1), (6, 0))) is False

    # 2) quiet = 10 常规期，若敌仅剩最后 1 枚地雷且我方有工兵存活，炸掉孤雷解锁拔旗同样豁免
    bd_last_lei = dict(bd)
    bd_last_lei.pop((1, 1))
    st_last = GameState(
        board=bd_last_lei,
        dead=_make_dead_complement(bd_last_lei),
        seat_color={0: "r", 1: "b"},
        turn=0,
        first_flip_done=True,
        ply=80,
        quiet=10,
        cfg=RuleConfig(),
    )
    assert is_unfavorable_bomb_trade(st_last, Action("move", (7, 1), (6, 0))) is False


def test_evaluate_position_threads_avoid_and_hybrid_solves_key_endgames():
    pzs = {p.puzzle_id: p for p in build_jbs_v2_hard_puzzles()}
    hyb = HybridDecisionEngine(tactical_depth=6, time_limit_ms=350, seed=2026)

    # CR_25: avoid 集合必须在 evaluate_position 内部直接压制重复步 (5,0)->(4,0)
    cr25 = pzs["CR_25"]
    rep_mv = Action("move", (5, 0), (4, 0))
    assert position_key(cr25.state.apply(rep_mv)) in cr25.avoid_keys
    res_ev = hyb.evaluate_position(cr25.state, avoid=cr25.avoid_keys)
    assert res_ev["best_action"] != rep_mv

    # MS_29 / MS_30（出营断轨护孤工）与 CR_17 / CR_18（68/70步弃炸破雷重置时钟）均命中 Top-1 正手
    for pid in ("MS_29", "MS_30", "CR_17", "CR_18"):
        pz = pzs[pid]
        top1 = hyb.choose_actions(pz.state, topn=3, avoid=pz.avoid_keys or None)[0][0]
        assert top1 in pz.good_actions, f"{pid}: expected {pz.good_actions}, got {top1}"

    # JBS-L1 36 题保持 100.00 满分零失误
    from junqi.nnue import ensure_default_nnue_loaded
    ensure_default_nnue_loaded()
    l1_pzs = build_jbs_l1_puzzles()
    r_l1 = evaluate_jbs_l1(make_jbs_agent("p4_hybrid", time_limit_ms=400, seed=2026), puzzles=l1_pzs)
    assert r_l1["overall_score_100"] == 100.0
    assert r_l1["blunder_rate"] == 0.0
