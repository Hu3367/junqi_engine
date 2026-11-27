"""Tests for Corridor Gumbel MCTS, ApkStrategy wiring, C++ endgame threat extensions, and RL Policy blunder re-anchoring."""
from __future__ import annotations

import os
import random
import tempfile

import numpy as np
import torch

from junqi.config import EvalWeights, RuleConfig
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import build_jbs_l1_puzzles, evaluate_jbs_l1, make_jbs_agent
from junqi.net import JunqiNet
from junqi.rules import Rank
from junqi.search import ExpertSearchEngine
from junqi.selfplay import make_strategy
from junqi.state import Action, GameState, Piece, deal
from junqi.train_rl import StratifiedReplayBuffer, load_blunder_policy_anchors, train_epoch


def test_corridor_gumbel_and_al05_jbs_l1_perfect():
    pzs = [p for p in build_jbs_l1_puzzles() if p.puzzle_id in ("AL_05_losing_side_claims_70ply_draw", "CP_05_lock_flip_over_leaky_flip")]
    ag = make_jbs_agent("p4_hybrid", time_limit_ms=350, seed=2026)
    res = evaluate_jbs_l1(ag, pzs)
    assert res["overall_score_100"] == 100.0
    assert res["blunder_rate"] == 0.0

    # Verify Corridor Gumbel executes cleanly when strategic_sims > 0
    st = deal(random.Random(99), RuleConfig())
    for _ in range(12):
        st = st.apply(st.legal_actions()[0])
    hyb = HybridDecisionEngine(
        model_path="models/v4_2_62ch_rail_attn.pt",
        tactical_depth=2,
        strategic_sims=24,
        use_corridor_gumbel=True,
        device="cpu",
        seed=99,
    )
    acts = hyb.choose_actions(st, topn=2)
    assert len(acts) >= 1


def test_apk_strategy_and_jbs_adapter():
    st = deal(random.Random(123), RuleConfig())
    strat = make_strategy("apk_master_ms80", seed=123)
    act = strat.choose(st, random.Random(123))
    assert act in st.legal_actions()

    jbs_apk = make_jbs_agent("apk_advanced", time_limit_ms=80, seed=123)
    act2 = jbs_apk.select_action(st)
    assert act2 in st.legal_actions()


def test_endgame_threat_extension_dual_end_parity():
    cfg = RuleConfig()
    board = {
        (11, 1): Piece("r", Rank.QI, True),
        (10, 1): Piece("r", Rank.LEI, True),
        (0, 1): Piece("b", Rank.QI, True),
        (1, 1): Piece("b", Rank.LEI, True),
        (2, 1): Piece("r", Rank.GONG, True),
        (3, 2): Piece("r", Rank.SI, True),
        (4, 2): Piece("b", Rank.SHI, True),
    }
    # Conserve 50-piece dead pool
    from junqi.rules import COMPOSITION
    dead = []
    used = {}
    for pc in board.values():
        used[(pc.color, pc.rank)] = used.get((pc.color, pc.rank), 0) + 1
    for clr in ("r", "b"):
        for rk, tot in COMPOSITION.items():
            rem = tot - used.get((clr, rk), 0)
            for _ in range(rem):
                dead.append(Piece(clr, rk, True))
    st = GameState(board=board, dead=dead, seat_color={0: "r", 1: "b"}, turn=0, first_flip_done=True, ply=120, quiet=10, cfg=cfg)

    eng_cpp = ExpertSearchEngine(weights=EvalWeights(), use_cpp_search=True, use_lmr=True, seed=7)
    eng_py = ExpertSearchEngine(weights=EvalWeights(), use_cpp_search=False, use_lmr=True, seed=7)
    a_cpp, s_cpp, _ = eng_cpp.search(st, max_depth=2, time_limit_ms=0, exact_root_scores=True)
    a_py, s_py, _ = eng_py.search(st, max_depth=2, time_limit_ms=0, exact_root_scores=True)
    assert a_cpp == a_py
    assert abs(s_cpp - s_py) < 1e-8


def test_load_blunder_policy_anchors_and_train_epoch():
    with tempfile.TemporaryDirectory() as td:
        npz_p = os.path.join(td, "mini_blunder.npz")
        states = np.zeros((6, 62, 12, 5), dtype=np.float32)
        masks = np.zeros((6, 3650), dtype=bool)
        masks[:, :5] = True
        t_idx = np.full((6, 8), -1, dtype=np.int32)
        t_sc = np.zeros((6, 8), dtype=np.float32)
        for i in range(6):
            t_idx[i, :3] = [0, 1, 2]
            t_sc[i, :3] = [30.0, 5.0, -10.0]
        np.savez(npz_p, states=states, masks=masks, teacher_act_indices=t_idx, teacher_act_scores=t_sc)

        loaded = load_blunder_policy_anchors(npz_p, in_channels=62)
        assert loaded["x"].shape == (6, 62, 12, 5)
        assert np.allclose(loaded["pi"].sum(axis=1), 1.0, atol=1e-5)
        assert float(loaded["pi"][0, 0]) > 0.90

        net = JunqiNet(in_channels=62, num_blocks=2, channels=32, attn_blocks=1)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        buf = StratifiedReplayBuffer(capacity=100)
        pi_sp = np.zeros(3650, dtype=np.float32)
        pi_sp[1] = 1.0
        for _ in range(12):
            buf.add_policy((states[0], masks[0], pi_sp, 1))
            buf.add_value((states[0], 1, 1, 0))

        loss, p_loss, v_loss, _ = train_epoch(
            net, buf, opt, batch_size=8, steps_per_epoch=2, device="cpu",
            blunder_policy_data=loaded, blunder_policy_mix=0.25,
        )
        assert np.isfinite(loss) and p_loss > 0.0 and v_loss > 0.0
