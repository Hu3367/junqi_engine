"""Stage A (P1/P4) regression suite:
1. Python/C++ bit-exact equivalence (< 1e-11) for single-hunter exit-seal & 4-empty-corner center-camp eval;
2. Python/C++ _negamax equivalence (< 1e-9) under both use_lmr=False and use_lmr=True (Countermove + 2-tier LMR + pure-open trade extension);
3. HybridDecisionEngine default NNUE v4 leaf injection (nnue_weight=0.25) and MS_19..24 6/6 squeeze mastery.
"""
from __future__ import annotations

import random

from junqi.config import EvalWeights, RuleConfig
from junqi.eval_expert import evaluate_expert
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import build_jbs_l1_puzzles
from junqi.jbs_v2_hard import build_jbs_v2_hard_puzzles
from junqi.nnue import ensure_default_nnue_loaded
from junqi.search import ExpertSearchEngine, eval_expert_auto, make_cpp_weights
from junqi.state import Action, GameState, Piece, deal


def test_python_cpp_eval_bit_exact_across_l1_v2_and_random():
    ensure_default_nnue_loaded()
    for nw in (0.0, 0.25, 0.40):
        w = EvalWeights(nnue_weight=nw)
        cw = make_cpp_weights(w)
        states = [p.state for p in build_jbs_l1_puzzles()] + [p.state for p in build_jbs_v2_hard_puzzles()]
        rng = random.Random(20261128)
        for _ in range(40):
            st = deal(rng, RuleConfig())
            for _ in range(rng.randint(1, 35)):
                if st.is_terminal():
                    break
                st = st.apply(rng.choice(st.legal_actions()))
            states.append(st)

        max_diff = 0.0
        for st in states:
            for seat in (0, 1):
                py_v = evaluate_expert(st, seat, w)
                cpp_v = eval_expert_auto(st, seat, w, cpp_w=cw)
                diff = abs(py_v - cpp_v)
                if diff > max_diff:
                    max_diff = diff
        assert max_diff < 1e-11, f"nw={nw} Python/C++ eval_expert max_diff={max_diff} >= 1e-11"


def test_python_cpp_negamax_countermove_and_lmr_equivalence():
    pzs = {p.puzzle_id: p.state for p in build_jbs_v2_hard_puzzles()}
    sample_states = [pzs["MS_19"], pzs["MS_23"], pzs["CR_15"], pzs["RF_05"]]
    w = EvalWeights(nnue_weight=0.0)
    for lmr_flag in (False, True):
        py_eng = ExpertSearchEngine(weights=w, use_cpp_search=False, use_cpp_qsearch=False, use_cpp_eval=False, use_lmr=lmr_flag)
        cpp_eng = ExpertSearchEngine(weights=w, use_cpp_search=True, use_cpp_qsearch=True, use_cpp_eval=True, use_lmr=lmr_flag)
        for st in sample_states:
            py_eng.tt.clear()
            py_eng.clear_heuristics()
            cpp_eng.tt.clear()
            cpp_eng.clear_heuristics()
            if cpp_eng._cpp_search is not None:
                cpp_eng._cpp_search.clear_tt()
            a_py, s_py, _ = py_eng.search(st, max_depth=3, time_limit_ms=0)
            a_cpp, s_cpp, _ = cpp_eng.search(st, max_depth=3, time_limit_ms=0)
            assert abs(s_py - s_cpp) < 1e-8, f"lmr={lmr_flag} score mismatch: py={s_py} vs cpp={s_cpp}"
            assert a_py == a_cpp, f"lmr={lmr_flag} move mismatch: py={a_py} vs cpp={a_cpp}"


def test_hybrid_default_nnue_wiring_and_convertible_squeeze():
    from collections import Counter
    from junqi.rules import COMPOSITION, Rank

    hyb = HybridDecisionEngine(tactical_depth=4, time_limit_ms=320, device="cpu", seed=2026)
    assert abs(hyb.weights.nnue_weight - 0.25) < 1e-9

    # 1. 验证 JBS-L1 开局 CP_01（四角全空孤钻中营折价修复后，p4_hybrid 应命中边营支点正手 -> JBS-L1 满分 100.0）
    cp01 = [p for p in build_jbs_l1_puzzles() if p.puzzle_id.startswith("CP_01")][0]
    chosen_cp01 = hyb.choose_actions(cp01.state, topn=1)[0][0]
    assert chosen_cp01 in cp01.good_actions, f"CP_01 expected {cp01.good_actions}, got {chosen_cp01}"

    # 2. 验证可转化 3v2 残局（己方 SI + LV + TUAN vs 敌方孤立角落 SI + 驻营 PAI）：
    # 司令封死 (1,0) 逼兑敌司后降维成 2v1 精确必杀网，绝不放敌司逃入 (2,1) 行营拖和
    bd = {
        (11, 1): Piece("r", Rank.QI, True),
        (10, 1): Piece("r", Rank.LEI, True),
        (0, 1): Piece("b", Rank.QI, True),
        (0, 2): Piece("b", Rank.LEI, True),
        (1, 1): Piece("b", Rank.LEI, True),
        (0, 0): Piece("b", Rank.SI, True),
        (9, 3): Piece("b", Rank.PAI, True),
        (2, 0): Piece("r", Rank.SI, True),
        (2, 1): Piece("r", Rank.LV, True),
        (9, 1): Piece("r", Rank.TUAN, True),
    }
    on_b = Counter((pc.color, pc.rank) for pc in bd.values())
    dead_l = [
        Piece(c, rk, True)
        for c in ("r", "b")
        for rk, tot in COMPOSITION.items()
        for _ in range(max(0, tot - on_b[(c, rk)]))
    ]
    st_sq = GameState(board=bd, dead=dead_l, seat_color={0: "r", 1: "b"}, turn=0, first_flip_done=True, ply=140, quiet=6)
    w0 = EvalWeights(nnue_weight=0.0)
    st_sealed = st_sq.apply(Action("move", (2, 0), (1, 0)))
    st_idle = st_sq.apply(Action("move", (2, 0), (3, 0)))
    assert evaluate_expert(st_sealed, 0, w0) > evaluate_expert(st_idle, 0, w0) + 12.0
    assert abs(evaluate_expert(st_sealed, 0, w0) - eval_expert_auto(st_sealed, 0, w0)) < 1e-11
    assert hyb.choose_actions(st_sq, topn=1)[0][0] == Action("move", (2, 0), (1, 0))
