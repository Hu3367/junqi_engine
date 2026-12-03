"""阶段 P3 专项单测：真对称 Playout Cap Randomization、同初始暗阵镜像双局、
受控开中局主动分叉探索、多档 Contempt 对手池与 MCTS 零和步距速胜打破平局微调。
"""
from __future__ import annotations

import random
import unittest

import numpy as np

from junqi.config import RuleConfig
from junqi.mcts import (
    MCTSNode,
    _backpropagate,
    apply_speed_tiebreak,
    select_branching_exploration_action,
)
from junqi.net import JunqiNet
from junqi.rules import Rank
from junqi.state import Action, GameState, Piece
from junqi.train_rl import (
    OPP_MIX_PRESETS,
    _selfplay_worker_chunk,
    play_selfplay_game,
    sample_multi_contempt_pair,
)


class TestSpeedTiebreakAndBranching(unittest.TestCase):
    def test_speed_tiebreak_zero_sum_and_strict_ordering(self):
        eps = 0.005
        # 1. 严格零和对称与和棋零漂移
        for v in (-1.0, -0.7, -0.2, 0.0, 0.2, 0.7, 1.0):
            for d in (0, 1, 3, 8, 12, 20):
                pos_v = apply_speed_tiebreak(v, d, eps)
                neg_v = apply_speed_tiebreak(-v, d, eps)
                self.assertAlmostEqual(pos_v, -neg_v, places=12)
        self.assertEqual(apply_speed_tiebreak(0.0, 5, eps), 0.0)
        self.assertEqual(apply_speed_tiebreak(0.8, 5, 0.0), 0.8)

        # 2. 优势快胜 > 优势慢胜 >> 和棋 >> 劣势慢负 > 劣势速负
        fast_win = apply_speed_tiebreak(1.0, 1, eps)
        slow_win = apply_speed_tiebreak(1.0, 10, eps)
        draw_v = apply_speed_tiebreak(0.0, 5, eps)
        slow_loss = apply_speed_tiebreak(-1.0, 10, eps)
        fast_loss = apply_speed_tiebreak(-1.0, 1, eps)
        self.assertGreater(fast_win, slow_win)
        self.assertGreater(slow_win, 0.90)
        self.assertGreater(slow_win, draw_v)
        self.assertGreater(draw_v, slow_loss)
        self.assertLess(slow_loss, -0.90)
        self.assertGreater(slow_loss, fast_loss)

        # 3. 反向传播验证：1 步必胜 Q 值严格高于 3 步必胜；3 步必败 Q 值严格高于 1 步必败
        leaf_win = GameState(board={}, turn=1, winner=0, seat_color={0: "r", 1: "b"})
        a_fast = Action("move", (0, 0), (0, 1))
        a_slow = Action("move", (1, 0), (1, 1))
        root = MCTSNode()
        root.children[a_fast] = MCTSNode(prior=0.5)
        root.children[a_slow] = MCTSNode(prior=0.5)
        n1 = MCTSNode()
        n1.children[a_slow] = MCTSNode(prior=1.0)
        n2 = MCTSNode()
        n2.children[a_slow] = MCTSNode(prior=1.0)

        _backpropagate([(root, a_fast, 0, None)], 1.0, leaf_win, speed_tiebreak=0.005)
        _backpropagate(
            [(root, a_slow, 0, None), (n1, a_slow, 1, None), (n2, a_slow, 0, None)],
            1.0, leaf_win, speed_tiebreak=0.005,
        )
        self.assertGreater(root.children[a_fast].q_value, root.children[a_slow].q_value)
        self.assertGreater(root.children[a_slow].q_value, 0.95)

    def test_controlled_branching_protects_forced_moves_and_explores_viable_alts(self):
        rng = random.Random(2026)
        a1 = Action("flip", (2, 1))
        a2 = Action("flip", (2, 2))
        a3 = Action("flip", (2, 3))
        a4 = Action("flip", (2, 4))

        # 唯一强手（其余概率 < 0.08 * p_max）：绝不强行送子偏离
        pi_forced = {a1: 0.96, a2: 0.02, a3: 0.01, a4: 0.01}
        act_f, branched_f = select_branching_exploration_action(a1, pi_forced, rng, min_rel_prob=0.08)
        self.assertFalse(branched_f)
        self.assertEqual(act_f, a1)

        # 多合理候选：能安全偏离至 Top-2..Top-4 中的合法替代招，绝不返回原招或极低概率垃圾招
        pi_open = {a1: 0.45, a2: 0.30, a3: 0.24, a4: 0.01}
        picked_set = set()
        for _ in range(30):
            act_b, branched_b = select_branching_exploration_action(a1, pi_open, rng, min_rel_prob=0.08)
            self.assertTrue(branched_b)
            self.assertNotEqual(act_b, a1)
            self.assertNotEqual(act_b, a4)
            picked_set.add(act_b)
        self.assertEqual(picked_set, {a2, a3})

    def test_sample_multi_contempt_pair(self):
        rng = random.Random(123)
        self.assertEqual(sample_multi_contempt_pair(0.25, (), rng), (0.25, 0.25))
        seen = set()
        for _ in range(80):
            c_a, c_b = sample_multi_contempt_pair(0.20, (0.0, 0.18, 0.36), rng)
            self.assertGreaterEqual(c_a, 0.0)
            self.assertLessEqual(c_a, 0.45)
            self.assertGreaterEqual(c_b, 0.0)
            self.assertLessEqual(c_b, 0.45)
            seen.add((round(c_a, 2), round(c_b, 2)))
        # 必须覆盖对称档位与锐利-稳健对抗档位
        self.assertIn((0.0, 0.0), seen)
        self.assertIn((0.36, 0.36), seen)
        self.assertIn((0.36, 0.0), seen)


class TestP3SelfPlayPCRAndAntithetic(unittest.TestCase):
    def setUp(self):
        # 轻量 74ch 网络用于快速确定性集成测试（纯 CPU 数秒内跑完）
        self.net = JunqiNet(in_channels=74, num_blocks=1, channels=16, use_macro_wdl=True)
        self.net.eval()

    def test_true_pcr_and_branching_preserve_objective_wdl_and_zero_leak(self):
        cfg = RuleConfig(max_plies=36, no_capture_draw_plies=20, repetition_draw_count=3)
        p_s, v_s, pub_v_s, rec = play_selfplay_game(
            self.net,
            sims=16,
            fast_sims=4,
            focal_sims=12,
            focal_prob=0.30,
            device="cpu",
            cfg=cfg,
            seed=202601,
            resign_enabled=False,
            use_gumbel=True,
            explore_branch_prob=0.35,
            explore_branch_max_ply=24,
            speed_tiebreak=0.004,
            contempt=0.20,
        )
        # PCR 快步与全步均真实执行，且仅全步写入 Policy 样本
        self.assertGreater(rec["pcr_fast_steps"], 0)
        self.assertGreater(rec["pcr_full_steps"], 0)
        self.assertLessEqual(len(p_s), rec["pcr_full_steps"])
        self.assertGreater(rec["branch_explores"], 0)

        # 全链路 ch35 == 0.0 零暗子泄漏；Policy 分布归一化；Value 严格为离散客观终局 {0, 1, 2}
        for st_arr, mk_arr, pi_vec, _ph in p_s:
            self.assertEqual(float(np.abs(st_arr[35]).max()), 0.0)
            self.assertAlmostEqual(float(pi_vec.sum()), 1.0, places=4)
            self.assertTrue(bool(mk_arr.any()))
        self.assertGreater(len(pub_v_s), 0)
        for st_arr, z_cls, _ph, is_w in pub_v_s:
            self.assertEqual(float(np.abs(st_arr[35]).max()), 0.0)
            self.assertIn(z_cls, (0, 1, 2))
            self.assertEqual(is_w, 0)

    def test_branching_never_skips_immediate_flag_capture(self):
        # 构造一步即可用工兵扛敌军旗的局面（敌雷已清零）
        st = GameState(
            board={
                (11, 1): Piece("r", Rank.QI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (10, 1): Piece("b", Rank.GONG, True),
                (5, 2): Piece("b", Rank.SHI, True),
                (5, 3): Piece("r", Rank.PAI, True),
            },
            dead=[Piece("r", Rank.LEI, True)] * 3,
            seat_color={0: "b", 1: "r"},
            turn=0,
            first_flip_done=True,
            ply=10,
            cfg=RuleConfig(max_plies=30),
        )
        _p, _v, _pv, rec = play_selfplay_game(
            self.net,
            sims=8,
            fast_sims=4,
            focal_sims=8,
            focal_prob=0.5,
            device="cpu",
            cfg=st.cfg,
            seed=7,
            resign_enabled=False,
            use_gumbel=True,
            explore_branch_prob=1.0,
            explore_branch_max_ply=28,
            init_state=st,
            init_cfg=st.cfg,
        )
        self.assertEqual(rec["winner"], 0)
        self.assertEqual(rec["reason"], "flag")
        self.assertEqual(rec["plies"], 11)
        self.assertEqual(rec["branch_explores"], 0)

    def test_branching_disabled_in_low_hidden_endgame_even_at_ply_zero(self):
        # 微战区/残局虽从 ply=0 起局，但 remaining_hidden_count < 14，严禁触发主动分叉送掉必胜残局
        st = GameState(
            board={
                (11, 1): Piece("r", Rank.QI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (5, 1): Piece("b", Rank.SI, True),
                (6, 2): Piece("r", Rank.JUN, True),
                (4, 2): Piece("b", Rank.LV, True),
                (7, 3): Piece("r", Rank.PAI, True),
            },
            dead=[],
            seat_color={0: "b", 1: "r"},
            turn=0,
            first_flip_done=True,
            ply=0,
            cfg=RuleConfig(max_plies=16, no_capture_draw_plies=12),
        )
        _p, _v, _pv, rec = play_selfplay_game(
            self.net,
            sims=8,
            fast_sims=4,
            focal_sims=8,
            focal_prob=0.5,
            device="cpu",
            cfg=st.cfg,
            seed=19,
            resign_enabled=False,
            use_gumbel=True,
            explore_branch_prob=1.0,
            explore_branch_max_ply=28,
            init_state=st,
            init_cfg=st.cfg,
        )
        self.assertEqual(rec["branch_explores"], 0)

    def test_worker_chunk_antithetic_paired_selfplay_symmetry(self):
        payload = {
            "model_state": self.net.state_dict(),
            "in_channels": 74,
            "num_blocks": 1,
            "channels": 16,
            "use_macro_wdl": True,
        }
        job = (
            payload, payload, 4, 12, 0.6, "cpu", 9001,
            0.0, 0.0, False, OPP_MIX_PRESETS["elite_league"],
            1, "best_snapshot",
            0.20, 12, 0.25, 0.50, 20, 0.0, True, True, False, 0.0, True, False,
            4, True, 0.15, 24, (0.0, 0.18, 0.36), 0.004,
        )
        p_s, v_s, opp_c, recs = _selfplay_worker_chunk(job)
        self.assertEqual(len(recs), 4)
        # 精确形成 2 副镜像双局，每副双局先后手严格互换、对手类型一致、激进度精确互换
        by_pair = {}
        for r in recs:
            self.assertIn("pair_id", r)
            by_pair.setdefault(r["pair_id"], []).append(r)
        self.assertEqual(len(by_pair), 2)
        for pid, pair_recs in by_pair.items():
            self.assertEqual(len(pair_recs), 2, f"pair {pid} 应恰含 2 局")
            self.assertEqual({pair_recs[0]["cand_seat"], pair_recs[1]["cand_seat"]}, {0, 1})
            self.assertEqual(pair_recs[0]["opp_type"], pair_recs[1]["opp_type"])
            self.assertAlmostEqual(pair_recs[0]["contempt_cand"], pair_recs[1]["contempt_opp"], places=6)
            self.assertAlmostEqual(pair_recs[0]["contempt_opp"], pair_recs[1]["contempt_cand"], places=6)
        self.assertGreater(len(p_s), 0)
        self.assertGreater(len(v_s), 0)
        self.assertEqual(sum(opp_c[k] for k in ("mirror", "best", "expert", "greedy", "random")), 4)


if __name__ == "__main__":
    unittest.main()
