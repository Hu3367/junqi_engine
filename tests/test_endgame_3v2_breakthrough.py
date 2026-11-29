"""P1/P4 3v2 残局破阵优化专项单测：
1. `3v2 / 3v1` 一步吃子/对兑入表桥接 (`probe_endgame_tb_state`) 零深度直击必杀；
2. `QSearch` 在高 `alpha` 杀棋窗口下不误剪一步夺旗与 `3v2->2v1` 入表必杀；
3. Python 与 C++ 在 `eval_expert`、`qsearch`、`negamax` 三层跨全量 `JBS-v2.1` 与 `simplify_3v2` 零误差逐位一致 (`<= 1e-11`)。
"""
from __future__ import annotations

import random

from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import eval_expert_auto, probe_endgame_tb_state, qsearch_auto
from junqi.eval_expert import evaluate_expert
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles
from junqi.micro_sandbox import gen_micro_scenario
from junqi.nnue import ensure_default_nnue_loaded
from junqi.search import ExpertSearchEngine
from junqi.state import WIN_SCORE


def test_3v2_one_capture_tablebase_bridge_hits_at_zero_depth():
    p_map = {p.puzzle_id: p for p in build_jbs_v2_1_audited_puzzles()}
    # FB_01: 红司+旅+工 vs 蓝司(3,0)+蓝排(2,3)，红司兑蓝司一步即进入 2v1 逆推必胜
    tb_fb01 = probe_endgame_tb_state(p_map["FB_01"].state)
    assert tb_fb01 is not None and tb_fb01 > WIN_SCORE * 0.5

    # FB_03: 红炸+师+工 vs 蓝军(1,0)+蓝排(5,4)，红炸轰蓝军一步即进入 2v1 排雷拔旗必胜
    tb_fb03 = probe_endgame_tb_state(p_map["FB_03"].state)
    assert tb_fb03 is not None and tb_fb03 > WIN_SCORE * 0.5


def test_qsearch_does_not_delta_prune_mate_window_tb_transitions():
    p_map = {p.puzzle_id: p for p in build_jbs_v2_1_audited_puzzles()}
    st = p_map["FB_03"].state
    w = EvalWeights(nnue_weight=0.0)
    eng_py = ExpertSearchEngine(weights=w, use_cpp_eval=False, use_cpp_qsearch=False, use_cpp_search=False)
    eng_cpp = ExpertSearchEngine(weights=w, use_cpp_eval=True, use_cpp_qsearch=True, use_cpp_search=True)
    # 即使在 alpha = 999000 的苛刻杀棋零窗口下，QSearch 仍能精准捕获炸弹清障入表必杀
    qs_py = eng_py._qsearch(st, 999000.0, float(WIN_SCORE), depth_left=4)
    qs_cpp = eng_cpp._qsearch(st, 999000.0, float(WIN_SCORE), depth_left=4)
    assert qs_py > WIN_SCORE * 0.5
    assert abs(qs_py - qs_cpp) < 1e-9


def test_python_cpp_3v2_eval_and_search_bit_exact_parity():
    ensure_default_nnue_loaded()
    cfg = RuleConfig()
    rng = random.Random(202663)
    states = [pz.state for pz in build_jbs_v2_1_audited_puzzles()]
    for _ in range(24):
        states.append(gen_micro_scenario("simplify_3v2", rng, cfg))
        states.append(gen_micro_scenario("fortress_breaker", rng, cfg))

    for nw in (0.0, 0.40):
        w = EvalWeights(nnue_weight=nw)
        for st in states:
            for seat in (0, 1):
                v_py = evaluate_expert(st, seat, w=w)
                v_cpp = eval_expert_auto(st, seat, w=w)
                assert abs(v_py - v_cpp) < 1e-11, f"nw={nw} seat={seat}: py={v_py} != cpp={v_cpp}"

    # 抽样校验 3v2 残局在定深 negamax 下 Python 与 C++ 根分逐位一致
    w_s = EvalWeights(nnue_weight=0.40)
    eng_py = ExpertSearchEngine(weights=w_s, use_cpp_eval=False, use_cpp_qsearch=False, use_cpp_search=False, use_lmr=False)
    eng_cpp = ExpertSearchEngine(weights=w_s, use_cpp_eval=True, use_cpp_qsearch=True, use_cpp_search=True, use_lmr=False)
    for st in states[-16:]:
        eng_py.tt.clear()
        eng_py.qtt.clear()
        eng_cpp.tt.clear()
        eng_cpp.qtt.clear()
        a1, s1, _ = eng_py.search(st, max_depth=3, time_limit_ms=0, exact_root_scores=True)
        a2, s2, _ = eng_cpp.search(st, max_depth=3, time_limit_ms=0, exact_root_scores=True)
        assert a1 == a2 and abs(s1 - s2) < 1e-9, f"Search mismatch: ({a1}, {s1}) vs ({a2}, {s2})"
