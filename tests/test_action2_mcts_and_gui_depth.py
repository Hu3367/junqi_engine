"""动作 2（第六十四批，P1/P3/P4）专项单测：
1. MCTS 少暗子确定性分层轮询（ZHA/SI/JUN 优先）与未访问残池质量收缩，严格保持 0.0 暗子置换不变性；
2. MCTS 叶子精确残局库查表（修复旧 `50-len(dead)<=5` 漏检 2v1/3v2 缺陷）与 DTM 步距斜率；
3. `P4混合` 与 GUI 深算/大师档动态 `d>=8` 深度解锁及精确必杀解秒回。
"""
from __future__ import annotations

import random
import time

from junqi.ai import NNAgent
from junqi.config import RuleConfig
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles
from junqi.mcts import MCTSNode, _probe_exact_public_endgame_value, _step_stochastic
from junqi.nnue import ensure_default_nnue_loaded
from junqi.rules import Rank
from junqi.state import Action, Piece


def test_low_hidden_stratified_flip_orders_bomb_first_and_shrinks_unvisited():
    p_map = {p.puzzle_id: p for p in build_jbs_v2_1_audited_puzzles()}
    st = p_map["RF_25"].state  # 残池恰好 1 蓝炸弹 + 1 红排长
    rem = st.remaining_types()
    assert rem == {("b", Rank.ZHA): 1, ("r", Rank.PAI): 1}

    edge = MCTSNode(prior=0.5)
    act = Action("flip", (9, 0))
    rng = random.Random(12345)

    # 第 1 次访问：确定性优先抽取高危核弹 ("b", Rank.ZHA)
    s1, out1, _ = _step_stochastic(st, edge, act, rng, stratified=True)
    assert s1.board[(9, 0)].color == "b" and s1.board[(9, 0)].rank == Rank.ZHA
    out1.outcome_visits = 1
    out1.outcome_value_sum = -0.90

    # 仅覆盖 50% 残池质量时，exact_flip_q 将未覆盖 50% 平滑收缩至 fallback_q=0.20，绝不把单次抽样外推成 100%
    q_partial = edge.exact_flip_q(rem, fallback_q=0.20)
    assert abs(q_partial - (0.5 * (-0.90) + 0.5 * 0.20)) < 1e-6

    # 第 2 次访问：确定性补齐 ("r", Rank.PAI)，2 次访问即 100% 精确覆盖全残池
    s2, out2, _ = _step_stochastic(st, edge, act, rng, stratified=True)
    assert s2.board[(9, 0)].color == "r" and s2.board[(9, 0)].rank == Rank.PAI
    out2.outcome_visits = 1
    out2.outcome_value_sum = 0.50
    q_full = edge.exact_flip_q(rem, fallback_q=0.20)
    assert abs(q_full - (-0.20)) < 1e-6


def test_mcts_exact_tablebase_leaf_probe_and_dark_card_invariance():
    p_map = {p.puzzle_id: p for p in build_jbs_v2_1_audited_puzzles()}
    # FB_01 总在盘子力为 9 枚（3v2 + 双旗 + 双雷 > 旧版 <=5 阈值），现应直接命中 3v2->2v1 逆推库捷径
    st_fb01 = p_map["FB_01"].state
    assert len(st_fb01.board) == 9
    ev, exact_a, imm_flag = _probe_exact_public_endgame_value(st_fb01, st_fb01.legal_actions())
    assert imm_flag is False and exact_a is None and ev is not None and ev > 0.70

    # 严格验证 Gumbel MCTS 在开启精确终局/强制杀棋捷径与少暗子分层轮询后，对隐藏格置换 100% 零泄漏
    st_rf = p_map["RF_25"].state
    h_pos = sorted(st_rf.hidden_positions())
    st_perm = st_rf.copy()
    st_perm.board[h_pos[0]], st_perm.board[h_pos[1]] = st_rf.board[h_pos[1]], st_rf.board[h_pos[0]]
    st_perm._rem_cache = None

    ag1 = NNAgent(model_path="models/v6_1_74ch_rl.pt", simulations=32, device="cpu", seed=99, use_gumbel=True)
    ag2 = NNAgent(model_path="models/v6_1_74ch_rl.pt", simulations=32, device="cpu", seed=99, use_gumbel=True)
    r1 = ag1.choose_actions(st_rf, topn=3)
    r2 = ag2.choose_actions(st_perm, topn=3)
    assert [a for a, _ in r1] == [a for a, _ in r2]
    for (_, s_a), (_, s_b) in zip(r1, r2):
        assert abs(s_a - s_b) < 1e-6
    assert r1[0][0] not in p_map["RF_25"].bad_actions
    assert Action("flip", (9, 0)) not in [a for a, _ in r1[:2]]


def test_hybrid_deep_preset_reaches_d8_plus_and_early_exits_on_mate():
    ensure_default_nnue_loaded()
    p_map = {p.puzzle_id: p for p in build_jbs_v2_1_audited_puzzles()}

    # 1) 必杀局面在深算 5000ms 下应在锁定必杀后立即早停返回 (< 0.8s)，绝不空耗 5 秒
    hyb_deep = HybridDecisionEngine(
        model_path="models/v6_1_74ch_rl.pt",
        tactical_depth=6,
        time_limit_ms=5000,
        device="cpu",
        seed=2026,
    )
    t0 = time.perf_counter()
    chosen_mate = hyb_deep.choose_actions(p_map["MS_01"].state, topn=1)[0][0]
    dt_mate = time.perf_counter() - t0
    assert chosen_mate in p_map["MS_01"].good_actions
    assert dt_mate < 1.2, f"Mate early-exit failed, took {dt_mate:.2f}s"

    # 2) 非立即必杀少子残局在 1800ms 标准/深算预算下能够突破旧版 d=7 封顶达到 d>=8
    bd_open = {
        (11, 1): Piece("r", Rank.QI, True),
        (10, 1): Piece("r", Rank.LEI, True),
        (0, 1): Piece("b", Rank.QI, True),
        (1, 1): Piece("b", Rank.LEI, True),
        (7, 1): Piece("r", Rank.SI, True),
        (9, 3): Piece("r", Rank.LV, True),
        (2, 1): Piece("b", Rank.SI, True),
        (4, 3): Piece("b", Rank.LV, True),
    }
    from junqi.micro_sandbox import make_conserved_state
    st_open = make_conserved_state(bd_open, turn=0, seat_color={0: "r", 1: "b"}, quiet=4, ply=120, cfg=RuleConfig())
    hyb_std = HybridDecisionEngine(
        model_path="models/v6_1_74ch_rl.pt",
        tactical_depth=6,
        time_limit_ms=1600,
        device="cpu",
        seed=2026,
    )
    hyb_std.choose_actions(st_open, topn=1)
    assert hyb_std.last_completed_depth >= 8, f"Expected depth >= 8, got {hyb_std.last_completed_depth}"
