"""2026-11-29 三局真人实战复盘（game_145415 / 150905 / 152235）临床根因回归单测（阶段：P1 / P4）：
1. Python 与 C++ 在双格死棺口袋、尾盘少暗子重兵护航前压及死和判据收敛上的 <1e-11 逐位一致性；
2. 第一局（145415）：Ply 55 驻营营长主动腾笼救下军长、Ply 59 军长拒入底角死棺、Ply 163 拒走铁道一步白送营长；
3. 第二局（150905）：少暗子尾盘（hidden<8）主力（司/军/师）解禁出营前压护航，杜绝后场行营焊死僵化；
4. 第三局（152235）：Ply 140 营长拒滑入司令枪口、Ply 180 旅长拒入军长虎口且守营连长不乱跑、
   Ply 204 交火期（quiet<12）严禁按 ply>=140 误判死和，且真死和堡垒下绝不盲返 acts[0] 出营自杀。
"""
from __future__ import annotations

import json
import random
from collections import Counter

from junqi.analysis import is_dead_draw
from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import eval_expert_auto
from junqi.eval_expert import evaluate_expert
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.micro_sandbox import make_conserved_state
from junqi.nnue import ensure_default_nnue_loaded
from junqi.p2_dual_distill import scrub_public_state
from junqi.rules import Rank
from junqi.search import compute_root_urgency_adjustment
from junqi.state import Action, Piece, deal, position_key


def _replay_to_ply(gpath: str, target_ply: int):
    cfg = RuleConfig()
    with open(gpath, encoding="utf-8") as f:
        rec = json.load(f)
    st = deal(random.Random(int(rec["seed"])), cfg)
    seen = Counter([position_key(st)])
    for i, mv in enumerate(rec["moves"]):
        if i == target_ply:
            av = {k for k, v in seen.items() if v >= cfg.repetition_draw_count - 1}
            return mv, scrub_public_state(st), dict(seen), av
        act = Action(mv["kind"], tuple(mv["frm"]), tuple(mv["to"]) if mv.get("to") else None)
        st = st.apply(act)
        seen[position_key(st)] += 1
    raise AssertionError(f"ply {target_ply} out of range for {gpath}")


def test_cpp_python_bit_exact_on_3_human_games():
    ensure_default_nnue_loaded()
    cfg = RuleConfig()
    for gpath in (
        "games/game_20261129_145415.json",
        "games/game_20261129_150905.json",
        "games/game_20261129_152235.json",
    ):
        with open(gpath, encoding="utf-8") as f:
            rec = json.load(f)
        st = deal(random.Random(int(rec["seed"])), cfg)
        for i, mv in enumerate(rec["moves"]):
            if i % 5 == 0 or i >= len(rec["moves"]) - 20:
                pub = scrub_public_state(st)
                if pub.seat_color.get(0) is not None:
                    for seat in (0, 1):
                        w = EvalWeights(nnue_weight=0.25)
                        v_py = evaluate_expert(pub, seat, w)
                        v_cpp = eval_expert_auto(pub, seat, w)
                        assert abs(v_py - v_cpp) < 1e-11, f"{gpath} ply={i} seat={seat}: {v_py} vs {v_cpp}"
            act = Action(mv["kind"], tuple(mv["frm"]), tuple(mv["to"]) if mv.get("to") else None)
            st = st.apply(act)


def test_game1_jun_saved_and_rail_hang_avoided():
    ensure_default_nnue_loaded()
    hyb = HybridDecisionEngine(tactical_depth=6, time_limit_ms=1200, seed=2026)

    # Ply 55：中营 (8,2) 已有红连长盯防 (9,1) 行营，蓝营长 (9,1) 让营会被红连长直接抢占，故不应白给 +18 让营分
    _, pub55, _, _ = _replay_to_ply("games/game_20261129_145415.json", 55)
    assert compute_root_urgency_adjustment(pub55, Action("move", (9, 1), (9, 2))) <= 0.0

    # Ply 59：蓝军长在 (11,1) 绝不贪吃 (11,0) 工兵自锁死角，而是移开 (10,2) 排长打通 2x3 矩形并借长捉禁手保住军长（含 5000ms 深算档）
    _, pub59, hist59, av59 = _replay_to_ply("games/game_20261129_145415.json", 59)
    top59 = hyb.choose_actions(pub59, topn=2, avoid=av59 or None, history_counts=hist59)[0][0]
    assert top59 != Action("move", (11, 1), (11, 0))
    hyb_deep = HybridDecisionEngine(tactical_depth=9, time_limit_ms=5000, seed=2026)
    top59_deep = hyb_deep.choose_actions(pub59, topn=2, avoid=av59 or None, history_counts=hist59)[0][0]
    assert top59_deep != Action("move", (11, 1), (11, 0))

    # Ply 163：绝不走 营(9,2)->(10,2) 一步滑入红军长 (10,4) 铁道枪口白送
    _, pub163, hist163, av163 = _replay_to_ply("games/game_20261129_145415.json", 163)
    top163 = hyb.choose_actions(pub163, topn=2, avoid=av163 or None, history_counts=hist163)[0][0]
    assert top163 != Action("move", (9, 2), (10, 2))


def test_game2_late_endgame_heavy_pieces_unlocked_to_advance():
    ensure_default_nnue_loaded()
    _, pub180, _, _ = _replay_to_ply("games/game_20261129_150905.json", 180)
    assert pub180.remaining_hidden_count() == 1
    # hidden == 1 时，高阶主力军长/司令出营前压不再被旧版 -18.5 焊死，而守营弱子连长无威胁乱出营仍受约束
    urg_jun = compute_root_urgency_adjustment(pub180, Action("move", (7, 1), (7, 2)))
    urg_si = compute_root_urgency_adjustment(pub180, Action("move", (9, 3), (8, 3)))
    urg_lian = compute_root_urgency_adjustment(pub180, Action("move", (7, 3), (8, 4)))
    assert urg_jun >= -1.0 and urg_si >= -1.0
    assert urg_lian <= -15.0


def test_game3_hangs_eliminated_and_dead_draw_holds_fortress():
    ensure_default_nnue_loaded()
    hyb = HybridDecisionEngine(tactical_depth=6, time_limit_ms=1200, seed=2026)

    # Ply 140：蓝营长 (10,4) 绝不滑到 (10,0) 给 (8,0) 红司令一步白吃
    _, pub140, hist140, av140 = _replay_to_ply("games/game_20261129_152235.json", 140)
    top140 = hyb.choose_actions(pub140, topn=2, avoid=av140 or None, history_counts=hist140)[0][0]
    assert top140 != Action("move", (10, 4), (10, 0))

    # Ply 180：蓝旅长 (0,1) 绝不走到 (1,1) 给 (1,0) 红军长一步白吃，且守营连长 (9,3) 不乱弃营
    _, pub180, hist180, av180 = _replay_to_ply("games/game_20261129_152235.json", 180)
    top180 = hyb.choose_actions(pub180, topn=2, avoid=av180 or None, history_counts=hist180)[0][0]
    assert top180 not in {
        Action("move", (0, 1), (1, 1)),
        Action("move", (0, 1), (0, 0)),
        Action("move", (9, 3), (10, 3)),
    }

    # Ply 204：刚吃子交火（quiet==1）且敌 8 子围攻 3 子时，绝不可误判为 is_dead_draw，更不可走 连(9,3)->(10,3) 送给红师长
    _, pub204, hist204, av204 = _replay_to_ply("games/game_20261129_152235.json", 204)
    dd204, _ = is_dead_draw(pub204)
    assert dd204 is False
    top204 = hyb.choose_actions(pub204, topn=2, avoid=av204 or None, history_counts=hist204)[0][0]
    assert top204 == Action("move", (9, 2), (9, 1))

    # 即便在真实结构死和（1v1 无工兵 quiet>=16，弱子稳居行营）下，choose_actions 亦必须选安全互倒而非出营送死
    st_draw = make_conserved_state(
        {
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (7, 1): Piece("b", Rank.PAI, True),   # 蓝排长在 (7,1) 行营，可安全互倒至 (8,2) 行营
            (6, 0): Piece("r", Rank.SI, True),    # 红司令在 (6,0) 封锁营外 (6,0)/(7,0)/(6,1)
        },
        turn=1,
        seat_color={0: "r", 1: "b"},
        quiet=18,
        ply=150,
        cfg=RuleConfig(),
    )
    assert is_dead_draw(st_draw)[0] is True
    safe_choice = hyb.choose_actions(st_draw, topn=1)[0][0]
    assert safe_choice == Action("move", (7, 1), (8, 2)), f"Expected camp-to-camp hold (7,1)->(8,2), got {safe_choice}"
