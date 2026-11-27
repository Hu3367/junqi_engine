"""阶段一（P1 / P4）专项验收单测：
1. 战术盲区修补（驻营炸弹/司令两步闪击威胁 + 营内绝对免死围杀排除）Python/C++ 逐位一致 (< 1e-11) 且 JBS-L1 >= 96.0；
2. 线程局部多槽 Finny Table 增量 NNUE 累加器与全量重算 100% 逐位 0.0 误差等价、零暗子泄漏、真实走子轮转单次耗时 < 200 ns；
3. 稳健晚序静步延迟缩减（LMR）Python/C++ 双端逐位等价、定深默认关闭保持历史兼容、限时模式自动启用并提升节点剪枝效率。
"""
from __future__ import annotations

import os
import random

import junqi_core
from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, encode_state_blob, eval_expert_auto
from junqi.eval_expert import evaluate_expert
from junqi.jbs_suite import _compute_oracle_scores, build_jbs_l1_puzzles, evaluate_jbs_l1, make_jbs_agent
from junqi.micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario, make_conserved_state
from junqi.nnue import DEFAULT_NNUE_PATH, ensure_default_nnue_loaded
from junqi.rules import Rank
from junqi.search import ExpertSearchEngine
from junqi.state import GameState, Piece, deal


def test_camp_ambush_and_camp_siege_cpp_python_parity() -> None:
    """驻营炸弹两步铁路闪击与营内免死修复后，Python 与 C++ eval_expert 逐位误差 < 1e-11。"""
    assert HAS_CPP_CORE
    w = EvalWeights()
    st_ambush = make_conserved_state(
        {
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.JUN, True),
            (6, 4): Piece("r", Rank.SI, True),
            (4, 3): Piece("b", Rank.ZHA, True),
            (5, 4): Piece("b", Rank.PAI, True),
            (9, 1): Piece("r", Rank.GONG, True),
        },
        turn=0,
    )
    for seat in (0, 1):
        py_v = evaluate_expert(st_ambush, seat, w)
        cpp_v = eval_expert_auto(st_ambush, seat, w)
        assert abs(py_v - cpp_v) < 1e-11, f"ambush parity mismatch seat={seat}: py={py_v} cpp={cpp_v}"

    # 验证全 7 轨多随机局面双端逐位一致
    rng = random.Random(20261127)
    cfg = RuleConfig()
    for idx in range(42):
        kind = ALL_MICRO_TRACKS[idx % len(ALL_MICRO_TRACKS)]
        st = gen_micro_scenario(kind, rng, cfg)
        for seat in (0, 1):
            py_v = evaluate_expert(st, seat, w)
            cpp_v = eval_expert_auto(st, seat, w)
            assert abs(py_v - cpp_v) < 1e-11, f"idx={idx} kind={kind} seat={seat}: py={py_v} cpp={cpp_v}"


def test_incremental_nnue_bit_exact_and_sub_200ns() -> None:
    """Finny Table 增量 NNUE 必须与全量重算 0.0 逐位恒等、严禁暗子泄漏，且真实走子轮转耗时 < 200 ns。"""
    assert os.path.exists(DEFAULT_NNUE_PATH)
    assert ensure_default_nnue_loaded()

    rng = random.Random(20261127)
    cfg = RuleConfig()
    checked = 0
    for game_idx in range(15):
        st = deal(random.Random(9000 + game_idx), cfg)
        for _step in range(45):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            st = st.apply(rng.choice(acts))
            blob = encode_state_blob(st)
            for seat in (0, 1):
                v_inc = junqi_core.eval_nnue_blob(blob, seat)
                v_ref = junqi_core.eval_nnue_blob_full_refresh(blob, seat)
                assert v_inc == v_ref, f"Finny diff mismatch at g={game_idx} step={_step}: inc={v_inc} != ref={v_ref}"
                checked += 1
    assert checked >= 600

    # 验证打乱未翻暗子真实底牌后增量 NNUE 输出完全不变（100% 纯公共态零泄漏）
    st_mid = deal(random.Random(7777), cfg)
    for _ in range(14):
        st_mid = st_mid.apply(st_mid.legal_actions()[0])
    v_orig = junqi_core.eval_nnue_blob(encode_state_blob(st_mid), 0)

    hid_sq = [p for p, pc in st_mid.board.items() if not pc.revealed]
    hid_pcs = [st_mid.board[p] for p in hid_sq]
    random.Random(42).shuffle(hid_pcs)
    b_shuf = dict(st_mid.board)
    for p, pc in zip(hid_sq, hid_pcs):
        b_shuf[p] = pc
    st_shuf = GameState(
        board=b_shuf,
        dead=list(st_mid.dead),
        seat_color=dict(st_mid.seat_color),
        turn=st_mid.turn,
        first_flip_done=st_mid.first_flip_done,
        ply=st_mid.ply,
        quiet=st_mid.quiet,
        cfg=st_mid.cfg,
    )
    v_shuf = junqi_core.eval_nnue_blob(encode_state_blob(st_shuf), 0)
    assert v_orig == v_shuf

    # 真实互异子局面环（m > FINNY_SLOTS=8）压测单次增量 NNUE 延迟 < 200 ns
    st_bench = gen_micro_scenario("bomb_commander_duel", random.Random(2026), cfg)
    blob_bench = encode_state_blob(st_bench)
    junqi_core.bench_nnue_incremental_ns(blob_bench, 5000)  # 预热指令与数据缓存
    ns_per_eval = junqi_core.bench_nnue_incremental_ns(blob_bench, 250_000)
    assert 0.0 < ns_per_eval < 200.0, f"Expected incremental NNUE < 200ns, got {ns_per_eval:.1f}ns"


def test_lmr_cpp_python_parity_and_node_savings() -> None:
    """稳健静步 LMR：定深默认关闭保持兼容；显式开启时 Python 与 C++ 子树结果一致且显著节省节点。"""
    st = gen_micro_scenario("fortress_breaker", random.Random(518), RuleConfig())
    w = EvalWeights()

    # 1. 默认定深 time_limit_ms=0 时 LMR 自动关闭
    eng_def = ExpertSearchEngine(weights=w, seed=1)
    _, _, st_def = eng_def.search(st, max_depth=4, time_limit_ms=0)
    assert st_def.lmr_reductions == 0

    # 2. 显式开启 LMR：Python 纯实现与 C++ 子树在相同初始条件下决策与分数一致且显著剪枝
    eng_py = ExpertSearchEngine(weights=w, seed=1, use_cpp_search=False, use_lmr=True)
    eng_cpp = ExpertSearchEngine(weights=w, seed=1, use_cpp_search=True, use_lmr=True)
    act_py, sc_py, stats_py = eng_py.search(st, max_depth=3, time_limit_ms=0)
    act_cpp, sc_cpp, stats_cpp = eng_cpp.search(st, max_depth=3, time_limit_ms=0)
    assert act_py == act_cpp
    assert abs(sc_py - sc_cpp) < 1e-9
    assert stats_cpp.lmr_reductions > 0

    eng_cpp_d4 = ExpertSearchEngine(weights=w, seed=1, use_cpp_search=True, use_lmr=True)
    _, _, stats_d4 = eng_cpp_d4.search(st, max_depth=4, time_limit_ms=0)
    assert stats_d4.lmr_reductions > 0
    assert stats_d4.nodes < st_def.nodes


def test_jbs_l1_expert3_nnue40_reaches_96_plus() -> None:
    """修补战术盲区后 expert3_nnue40 在 JBS-L1 标准 36 题总分达到 >= 96.0 且零恶手。"""
    pzs = build_jbs_l1_puzzles()
    omap = _compute_oracle_scores(pzs)
    ag = make_jbs_agent("expert3_nnue40", time_limit_ms=500, seed=2026)
    res = evaluate_jbs_l1(ag, pzs, omap)
    assert res["overall_score_100"] >= 96.0, f"JBS-L1 score {res['overall_score_100']} < 96.0: {res['missed_puzzles']}"
    assert res["blunder_rate"] == 0.0, f"Expected 0% blunder rate, got {res['blunder_rate']}: {res['missed_puzzles']}"
