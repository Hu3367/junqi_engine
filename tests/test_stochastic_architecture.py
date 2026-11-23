"""对称公共信息随机博弈（Symmetric-Information Stochastic Game）基础架构验收测试。

阶段标注（遵守 AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §9）：
- P0/P3: Stochastic MCTS 显式翻棋机会节点（Chance Nodes），根除跨翻牌结果策略混淆（Strategy Fusion），
         全树与自博弈样本统一采用纯公共态（world=None，通道 35 恒 0）
- P2/P4: BeliefTracker 消除 cnt^2 抽样平方畸变；HybridDecisionEngine 单次公共态推理消除 OOD 符号反转
- P1/P4: Python 与 C++ 64 位 Zobrist 哈希（含公开剩余暗子池指纹）逐位一致，根除异池同盘面 TT 碰撞
"""
from __future__ import annotations

import os
import random
import unittest

import numpy as np

from junqi.ai import load_net_cached
from junqi.belief import BeliefTracker
from junqi.config import RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, encode_state_blob
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.mcts import MCTS
from junqi.net import JunqiNet
from junqi.rules import COMPOSITION, Rank
from junqi.search import ExpertSearchEngine
from junqi.state import Action, GameState, Piece, deal
from junqi.zobrist import compute_zobrist


class TestStochasticMctsAndPublicStateUnification(unittest.TestCase):
    """P0/P3：Stochastic MCTS 机会节点分叉与全链路 world=None 零 OOD 验收。"""

    def test_mcts_explicit_chance_nodes_eliminate_strategy_fusion(self):
        """翻棋动作必须按实际翻出牌面 (color, rank) 分叉至独立的后继决策节点，严禁混用同一子节点！"""
        # 构造只剩 2 个未翻暗子 ((5,3) 与 (0,4))，剩余池恰好为 {红司令×1, 红排长×1}
        board = {
            (5, 2): Piece("b", Rank.JUN, revealed=True),
            (5, 3): Piece("r", Rank.SI, revealed=False),
            (0, 4): Piece("r", Rank.PAI, revealed=False),
            (0, 1): Piece("b", Rank.QI, revealed=True),
            (11, 1): Piece("r", Rank.QI, revealed=True),
        }
        alive = {(p.color, p.rank): 0 for p in board.values()}
        for p in board.values():
            alive[(p.color, p.rank)] += 1
        dead = []
        for clr in ("r", "b"):
            for rk, cnt in COMPOSITION.items():
                dead.extend([Piece(clr, rk, True)] * (cnt - alive.get((clr, rk), 0)))

        st = GameState(board=board, dead=dead, seat_color={0: "r", 1: "b"},
                       turn=0, first_flip_done=True, ply=60, quiet=0)

        worlds_seen = []

        class _SpyNet:
            def predict_state(self, state, seat=None, world=None, history_counts=None,
                              device="cpu", acts=None):
                worlds_seen.append(world)
                acts = acts if acts is not None else state.legal_actions()
                if not acts:
                    return {}, 0.0
                # 若蓝军长能直接吃掉刚翻出的红排长 (5,2)->(5,3)，赋予极高先验与高价值
                eat = Action("move", (5, 2), (5, 3))
                if eat in acts:
                    pol = {a: (0.90 if a == eat else 0.10 / max(1, len(acts) - 1)) for a in acts}
                    return pol, 0.85
                pol = {a: 1.0 / len(acts) for a in acts}
                return pol, -0.40

            def predict_batch(self, items, device="cpu"):
                return [
                    self.predict_state(it[0], seat=it[1], world=it[2],
                                       history_counts=it[3] if len(it) > 3 else None,
                                       device=device)
                    for it in items
                ]

        net = _SpyNet()
        mcts = MCTS(net, simulations=80, device="cpu", batch_size=1)
        root_node_holder = []
        act, pi_vec, pi_dict, leaf_samples, rv = mcts.search(
            st, temperature=1.0, rng=random.Random(42), _debug_out_root=root_node_holder
        )
        self.assertEqual(leaf_samples, [], "不得再返回离策略假想世界叶子样本污染 Value 池")
        self.assertTrue(all(w is None for w in worlds_seen),
                        f"MCTS 串行路径严禁传入 world!=None: {worlds_seen[:5]}")

        self.assertEqual(len(root_node_holder), 1)
        root = root_node_holder[0]
        flip_edge = root.children[Action("flip", (5, 3))]
        self.assertIn(("r", Rank.SI), flip_edge.outcomes)
        self.assertIn(("r", Rank.PAI), flip_edge.outcomes)

        node_if_si = flip_edge.outcomes[("r", Rank.SI)]
        node_if_pai = flip_edge.outcomes[("r", Rank.PAI)]
        self.assertIsNot(node_if_si, node_if_pai)
        eat = Action("move", (5, 2), (5, 3))
        self.assertNotIn(eat, node_if_si.children, "翻出红司令时，蓝军长吃 (5,3) 非法，绝不可出现在该分支！")
        self.assertIn(eat, node_if_pai.children, "翻出红排长时，蓝军长吃 (5,3) 必须在独立分支中被展开！")

        # 同样验证波式 batch_size=4 下全程 world=None
        worlds_seen.clear()
        mcts_wave = MCTS(net, simulations=32, device="cpu", batch_size=4)
        mcts_wave.search(st, temperature=1.0, rng=random.Random(42))
        self.assertTrue(all(w is None for w in worlds_seen),
                        "MCTS 波式路径同样严禁传入 world!=None！")

    def test_hybrid_engine_and_selfplay_strictly_public_state_zero_ood(self):
        """HybridDecisionEngine 必须使用单次 world=None 公共态推理，消除 value_v5_scalar OOD 反号！"""
        if os.path.exists("models/value_v5_scalar.pt"):
            st = deal(random.Random(42), RuleConfig()).apply(Action("flip", (3, 1)))
            net = load_net_cached("models/value_v5_scalar.pt", "cpu")
            _, expected_pub_v = net.predict_state(st, seat=st.turn, world=None, device="cpu")

            eng = HybridDecisionEngine(model_path="models/value_v5_scalar.pt",
                                       device="cpu", seed=42, candidate_k=4, tactical_depth=1)
            info = eng.evaluate_position(st)
            self.assertAlmostEqual(
                info["value"], expected_pub_v, places=5,
                msg=f"HybridDecisionEngine Value ({info['value']}) 必须等于公共态真值 ({expected_pub_v})，严禁 OOD 反号！"
            )

        # 验证自对弈产出的全部 Value 样本第 35 通道（world 标志）严格为 0.0
        from junqi.train_rl import play_selfplay_game
        small_net = JunqiNet(num_blocks=1, channels=16)
        small_net.eval()
        _p, v_samples, pub_v_samples, _rec = play_selfplay_game(
            small_net, sims=6, device="cpu", seed=2026,
            cfg=RuleConfig(max_plies=30, no_capture_draw_plies=20),
            resign_enabled=False,
        )
        all_v = list(v_samples) + list(pub_v_samples)
        self.assertGreater(len(all_v), 0)
        for sample in all_v:
            arr = sample[0]
            self.assertEqual(float(arr[35, 0, 0]), 0.0,
                             "自对弈 Value 样本必须 100% 为纯公共态（channel 35 == 0.0）！")


class TestUnbiasedPoolSamplingAndCppZobristAlignment(unittest.TestCase):
    """P1/P2/P4：无偏超几何暗子抽样与双端 64 位 Zobrist 逐位对齐。"""

    def test_belief_tracker_unbiased_uniform_permutation(self):
        """修复 BeliefTracker.sample_world 的 cnt^2 平方偏置：排长(3枚)与司令(1枚)抽中比必须约为 3:1 而非 9:1。"""
        # 1. 全盘 50 暗子洗牌无偏检验
        st = deal(random.Random(2026), RuleConfig())
        tracker = BeliefTracker(st, seed=12345)
        pai_hits = 0
        si_hits = 0
        trials = 4000
        probe_pos = (5, 2)
        for _ in range(trials):
            w = tracker.sample_world(st)
            pc = w[probe_pos]
            if pc.color == "r" and pc.rank == Rank.PAI:
                pai_hits += 1
            elif pc.color == "r" and pc.rank == Rank.SI:
                si_hits += 1

        self.assertGreater(si_hits, 40, f"红司令抽中次数异常偏低 ({si_hits}/4000)")
        ratio = pai_hits / max(1, si_hits)
        self.assertTrue(2.1 <= ratio <= 4.1,
                        f"全盘红排长/红司令比值应接近 3.0，实测 {pai_hits}/{si_hits} = {ratio:.2f}")

        # 2. 单暗格 vs 多副本池直接检验（旧实现在此场景下畸变为 9:1 = 90%:10%！）
        partial_board = {
            (5, 2): Piece("r", Rank.SI, revealed=False),
            (0, 1): Piece("b", Rank.QI, revealed=True),
            (11, 1): Piece("r", Rank.QI, revealed=True),
        }
        dead_sub = []
        for clr in ("r", "b"):
            for rk, cnt in COMPOSITION.items():
                keep = 0
                if (clr, rk) in (("b", Rank.QI), ("r", Rank.QI), ("r", Rank.SI)):
                    keep = 1
                elif (clr, rk) == ("r", Rank.PAI):
                    keep = 3
                dead_sub.extend([Piece(clr, rk, True)] * (cnt - keep))
        st_sub = GameState(board=partial_board, dead=dead_sub,
                           seat_color={0: "r", 1: "b"}, turn=0, first_flip_done=True)
        sub_tracker = BeliefTracker(st_sub, seed=67890)
        # 注入微扰以同时覆盖非均匀回退分支的除副本数校正
        sub_tracker.beliefs[(5, 2)][("r", Rank.PAI)] = 0.7501
        sub_tracker.beliefs[(5, 2)][("r", Rank.SI)] = 0.2499
        sub_pai = 0
        sub_si = 0
        for _ in range(4000):
            w = sub_tracker.sample_world(st_sub)
            if w[(5, 2)].rank == Rank.PAI:
                sub_pai += 1
            else:
                sub_si += 1
        sub_ratio = sub_pai / max(1, sub_si)
        self.assertTrue(2.5 <= sub_ratio <= 3.6,
                        f"单格 {3}排:{1}司 抽中比必须接近 3.0（旧 bug 为 9.0），实测 {sub_pai}/{sub_si} = {sub_ratio:.2f}")

    @unittest.skipUnless(HAS_CPP_CORE, "需要编译 junqi_core")
    def test_cpp_zobrist_64bit_exact_match_and_no_pool_collision(self):
        """Python compute_zobrist 与 C++ expert_zobrist 必须 64 位逐位相等，且暗子池不同时绝不碰撞！"""
        import junqi_core

        rng = random.Random(20261122)
        for i in range(15):
            st = deal(rng, RuleConfig())
            steps = i * 4
            for _ in range(steps):
                acts = st.legal_actions()
                if not acts or st.is_terminal():
                    break
                st = st.apply(rng.choice(acts))
            py_z = compute_zobrist(st)
            cpp_z = junqi_core.expert_zobrist(encode_state_blob(st))
            self.assertEqual(py_z, cpp_z, f"第 {i} 个状态 Zobrist 不一致: py={py_z:#x} vs cpp={cpp_z:#x}")

        # 构造棋盘明暗格 100% 相同、仅阵亡子（即剩余暗子池）不同的两个状态：绝不可发生哈希碰撞！
        board = {
            (5, 2): Piece("r", Rank.JUN, True),
            (0, 0): Piece("b", Rank.PAI, False),
            (0, 4): Piece("b", Rank.LIAN, False),
            (0, 1): Piece("b", Rank.QI, True),
            (11, 1): Piece("r", Rank.QI, True),
        }
        st_si_dead = GameState(
            board=board, dead=[Piece("b", Rank.SI, True), Piece("r", Rank.ZHA, True)],
            seat_color={0: "r", 1: "b"}, turn=0, first_flip_done=True
        )
        st_pai_dead = GameState(
            board=board, dead=[Piece("b", Rank.PAI, True), Piece("r", Rank.ZHA, True)],
            seat_color={0: "r", 1: "b"}, turn=0, first_flip_done=True
        )
        z1 = junqi_core.expert_zobrist(encode_state_blob(st_si_dead))
        z2 = junqi_core.expert_zobrist(encode_state_blob(st_pai_dead))
        self.assertNotEqual(z1, z2, "敌司令阵亡 vs 敌排长阵亡的剩余暗子池不同，C++ Zobrist 绝不可碰撞！")
        self.assertEqual(z1, compute_zobrist(st_si_dead))
        self.assertEqual(z2, compute_zobrist(st_pai_dead))


if __name__ == "__main__":
    unittest.main()
