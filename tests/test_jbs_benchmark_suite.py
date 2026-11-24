"""JBS 科学量化评测套件与原生 12×5 微缩战区沙盒单元测试。"""
from __future__ import annotations

import random
import numpy as np
import pytest

from junqi.encoder import encode_state_np
from junqi.jbs_suite import (
    L1_DIMENSIONS,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)
from junqi.micro_sandbox import MICRO_TRACKS, gen_micro_scenario, make_conserved_state
from junqi.rules import COMPOSITION, Rank
from junqi.state import Piece


def _assert_50_piece_conserved(st) -> None:
    all_pieces = list(st.board.values()) + list(st.dead)
    assert len(all_pieces) == 50, f"总棋子数不守恒: {len(all_pieces)} != 50"
    for clr in ("r", "b"):
        for rk, expected_n in COMPOSITION.items():
            actual_n = sum(1 for p in all_pieces if p.color == clr and p.rank == rk)
            assert actual_n == expected_n, f"{clr}-{rk.name} 编制失衡: {actual_n} != {expected_n}"
        flags_on_board = sum(1 for p in st.board.values() if p.color == clr and p.rank == Rank.QI)
        assert flags_on_board == 1, f"{clr} 方在盘军旗数应为 1，实为 {flags_on_board}"

    # 验证 38ch 与 62ch 纯公共态编码器均无越界或 NaN
    t38 = encode_state_np(st, st.turn, world=None, in_channels=38)
    t62 = encode_state_np(st, st.turn, world=None, in_channels=62)
    assert t38.shape == (38, 12, 5) and not np.isnan(t38).any()
    assert t62.shape == (62, 12, 5) and not np.isnan(t62).any()


def test_conserved_state_guards_invalid_inputs():
    # 缺失蓝方军旗应拒绝
    with pytest.raises(ValueError):
        make_conserved_state({(11, 1): Piece("r", Rank.QI, True)})

    # 行营放置暗子应拒绝
    with pytest.raises(ValueError):
        make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (7, 1): Piece("r", Rank.SHI, False),
        })

    # 超编（2 个红司令）应拒绝
    with pytest.raises(ValueError):
        make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (5, 0): Piece("r", Rank.SI, True),
            (6, 0): Piece("r", Rank.SI, True),
        })


def test_all_micro_sandbox_tracks_conserved_and_playable():
    rng = random.Random(20261124)
    for track in MICRO_TRACKS:
        for _ in range(5):
            st = gen_micro_scenario(track, rng)
            assert not st.is_terminal()
            assert len(st.legal_actions()) >= 2
            _assert_50_piece_conserved(st)
            if track == "open_endgame_sprint":
                assert len(st.hidden_positions()) == 0


def test_jbs_l1_puzzles_well_formed_and_hybrid_dominates_raw_nn():
    puzzles = build_jbs_l1_puzzles()
    assert len(puzzles) == 36
    assert set(p.dimension for p in puzzles) == set(L1_DIMENSIONS.keys())
    for pz in puzzles:
        _assert_50_piece_conserved(pz.state)

    ag_nn = make_jbs_agent("nn_policy", device="cpu", time_limit_ms=100, seed=7)
    ag_expert = make_jbs_agent("expert3", time_limit_ms=350, seed=7)
    ag_hyb = make_jbs_agent("p4_hybrid", device="cpu", time_limit_ms=350, seed=7)
    r_nn = evaluate_jbs_l1(ag_nn, puzzles=puzzles)
    r_expert = evaluate_jbs_l1(ag_expert, puzzles=puzzles)
    r_hyb = evaluate_jbs_l1(ag_hyb, puzzles=puzzles)

    assert r_expert["overall_score_100"] >= 82.0, f"expert3 L1 得分过低: {r_expert}"
    assert r_hyb["overall_score_100"] >= 82.0, f"p4_hybrid L1 得分过低: {r_hyb}"
    assert r_hyb["overall_score_100"] > r_nn["overall_score_100"] + 25.0
    assert r_hyb["blunder_rate"] < r_nn["blunder_rate"]

    # L2 快速配对验证（纯 C++ 引擎秒级回归）
    res_l2 = run_jbs_l2_duplicate(
        "expert3", "expert2",
        boards_per_track=1,
        device="cpu",
        time_limit_ms=80,
        seed=2026,
    )
    assert res_l2["total_games"] == 2 * len(MICRO_TRACKS)
    qm = res_l2["quality_metrics"]
    assert 0.0 <= qm["adv_conversion_rate_a"] <= 1.0
    assert 0.0 <= qm["fortress_hold_rate_a"] <= 1.0
    assert qm["ping_pong_per_100_moves_a"] >= 0.0


def test_endgame_gen_and_micro_training_pipelines(tmp_path):
    from junqi.endgame_gen import gen_endgame
    from junqi.net import JunqiNet
    from junqi.p2_dual_distill import (
        build_soft_policy_targets,
        generate_micro_teacher_positions,
        label_and_save_split,
    )
    from junqi.train_rl import play_selfplay_game

    # 1. 验证修复后的 gen_endgame 严格保证红蓝双方军旗均在盘且 50 子守恒
    rng = random.Random(20261125)
    for fort in (False, True):
        eg = gen_endgame(rng, material_balance=0.4, hidden_k=3, fortress=fort)
        _assert_50_piece_conserved(eg)

    # 2. 验证微战区教师采样 + 自适应深搜打标（脱敏公共态下 remaining_types 与暗格数严格守恒 + 62ch 零泄漏）
    recs = generate_micro_teacher_positions(6, seed=101, rollout_max_plies=3)
    assert len(recs) == 6
    for r in recs:
        pub = r["state"]
        assert len(pub.board) + len(pub.dead) == 50
        assert sum(pub.remaining_types().values()) == len(pub.hidden_positions())
        t62 = encode_state_np(pub, pub.turn, world=None, in_channels=62)
        assert t62.shape == (62, 12, 5) and not np.isnan(t62).any()

    out_npz = str(tmp_path / "micro_teacher_smoke.npz")
    info = label_and_save_split(
        recs, out_npz,
        depth=2, endgame_max_depth=5, time_limit_ms=150,
        workers=0, seed=101, in_channels=62,
    )
    assert info["samples"] == 6
    data = np.load(out_npz)
    assert data["states"].shape == (6, 62, 12, 5)
    assert float(np.abs(data["states"][:, 35]).max()) == 0.0

    # 验证强制杀棋下 build_soft_policy_targets 优先赋予最短杀棋高概率而非平摊
    from junqi.encoder import ACTION_SPACE_SIZE
    fake_idx = np.full((1, 96), -1, dtype=np.int16)
    fake_sc = np.zeros((1, 96), dtype=np.float32)
    fake_mask = np.zeros((1, ACTION_SPACE_SIZE), dtype=bool)
    fake_idx[0, :3] = [10, 20, 30]
    fake_sc[0, :3] = [999953.0, 999950.0, 120.0]  # 3步杀 vs 6步杀 vs 普通着
    fake_mask[0, [10, 20, 30]] = True
    pi_t, sw, top1 = build_soft_policy_targets(
        fake_idx, fake_sc, fake_mask,
        human_actions=np.array([-1], dtype=np.int16),
        degraded=np.array([False]),
    )
    assert top1[0] == 10 and sw[0] == 1.0
    assert pi_t[0, 10] > 0.95 and pi_t[0, 30] < 1e-6

    # 3. 验证 train_rl 的 --micro-prob 自博弈采样闭环
    tiny_net = JunqiNet(in_channels=62, num_blocks=2, channels=32, scalar_skip=True)
    tiny_net.eval()
    p_s, v_s, pub_v_s, grec = play_selfplay_game(
        tiny_net, sims=4, device="cpu", seed=99,
        micro_prob=1.0, curriculum_prob=0.0, midgame_prob=0.0,
        resign_enabled=False, contempt=0.12,
    )
    assert grec["plies"] > 0
    assert len(p_s) > 0

