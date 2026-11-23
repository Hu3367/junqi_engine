"""P2 方案 B 校准版离线教师打标与双头协同蒸馏单元测试。

阶段归属：P2（行为克隆与搜索/价值双头蒸馏）
验证项：
1. 物理级暗子身份脱敏（scrub_public_state）与双端教师输出恒等性；
2. 严禁触碰冻结测试集（split="test" 硬拒绝）与公开 Zobrist 去重；
3. 方案 B 温度校准（T=20）与人类实战败着自动屏蔽（blunder_margin）；
4. Python + C++ 双端冷 TT 复位保证打标结果与顺序/进程切分完全无关；
5. 多进程离线打标落盘 -> 双头蒸馏端到端闭环及严禁覆盖 best.pt 守卫。
"""
from __future__ import annotations

import os
import random
import tempfile
import unittest

import numpy as np
import torch

from junqi.ai import ExpertAgent
from junqi.config import RuleConfig, SearchConfig
from junqi.encoder import ACTION_SPACE_SIZE, action_to_index
from junqi.net import JunqiNet
from junqi.p2_dual_distill import (build_soft_policy_targets,
                                   build_teacher_dataset,
                                   extract_split_positions, reset_cold_teacher,
                                   scrub_public_state, train_dual_distill)
from junqi.rules import COMPOSITION, Rank
from junqi.state import Action, GameState, Piece, deal
from junqi.zobrist import compute_zobrist


class TestP2DualDistillInvariants(unittest.TestCase):

    def test_scrub_public_state_erases_hidden_identities_and_preserves_search(self):
        """相同公开盘面但暗子底牌互换的两个状态，脱敏后必须逐格相等且教师打标逐位一致。"""
        base = deal(random.Random(2026), RuleConfig())
        s1 = base.apply(Action("flip", (3, 1))).apply(Action("flip", (8, 1)))
        s2 = s1.copy()
        hidden = s2.hidden_positions()
        self.assertGreaterEqual(len(hidden), 4)
        # 互换两枚不同身份暗子的底牌
        p0, p1 = hidden[0], hidden[-1]
        for q in hidden[1:]:
            if (s2.board[q].color, s2.board[q].rank) != (s2.board[p0].color, s2.board[p0].rank):
                p1 = q
                break
        s2.board[p0], s2.board[p1] = s2.board[p1], s2.board[p0]
        self.assertNotEqual(
            (s1.board[p0].color, s1.board[p0].rank),
            (s2.board[p0].color, s2.board[p0].rank),
        )

        pub1 = scrub_public_state(s1)
        pub2 = scrub_public_state(s2)
        for pos in hidden:
            self.assertEqual(pub1.board[pos], Piece("r", Rank.GONG, False))
            self.assertEqual(pub2.board[pos], Piece("r", Rank.GONG, False))

        self.assertEqual(pub1.remaining_types(), s1.remaining_types())
        self.assertEqual(compute_zobrist(pub1), compute_zobrist(pub2))

        ag1 = ExpertAgent(SearchConfig(depth=2, time_limit_ms=300), seed=7)
        ag2 = ExpertAgent(SearchConfig(depth=2, time_limit_ms=300), seed=7)
        sc1, _ = ag1.choose_actions(pub1, topn=len(pub1.legal_actions()), return_stats=True)
        sc2, _ = ag2.choose_actions(pub2, topn=len(pub2.legal_actions()), return_stats=True)
        self.assertEqual([a for a, _ in sc1], [a for a, _ in sc2])
        for (_, v1), (_, v2) in zip(sc1, sc2):
            self.assertAlmostEqual(v1, v2, places=7)

    def test_extract_split_positions_rejects_test_and_scrubs_board(self):
        """硬拒绝 split='test'，且从 train 提取的局面暗格必须已全部脱敏且 Zobrist 无重复。"""
        with self.assertRaises(ValueError):
            extract_split_positions(split="test", max_positions=10)

        if os.path.exists("datasets/p1_v5/metadata.json") and (
            os.path.isdir("军旗复盘") or os.path.isdir("../军旗复盘")
        ):
            recs = extract_split_positions(
                p1_dir="datasets/p1_v5", split="train", max_positions=30, seed=42, max_games=5
            )
            self.assertGreater(len(recs), 0)
            z_keys = set()
            for r in recs:
                st = r["state"]
                z = compute_zobrist(st)
                self.assertNotIn(z, z_keys, "提取结果中不得存在重复公开局面")
                z_keys.add(z)
                for pc in st.board.values():
                    if not pc.revealed:
                        self.assertEqual((pc.color, pc.rank), ("r", Rank.GONG))

    def test_scheme_b_soft_targets_filter_human_blunders(self):
        """方案 B 温度校准：严厉压制丢子着法，且当人类着法属严重败着时自动置零 human_blend。"""
        act_indices = np.full((2, 96), -1, dtype=np.int16)
        act_scores = np.zeros((2, 96), dtype=np.float32)
        masks = np.zeros((2, ACTION_SPACE_SIZE), dtype=bool)
        # 样本 0：动作 10 最优(0分)，动作 20 狂丢工兵(-45分，人类误选了动作 20 败着！)
        # 样本 1：动作 10 最优(20分)，动作 20 次优(12分，人类选了动作 20 属合理走法)
        for i in range(2):
            act_indices[i, :3] = [10, 20, 30]
            masks[i, [10, 20, 30]] = True
        act_scores[0, :3] = [0.0, -45.0, -45.0]
        act_scores[1, :3] = [20.0, 12.0, -30.0]
        human_actions = np.array([20, 20], dtype=np.int16)
        degraded = np.array([False, False])

        pi, w, top1 = build_soft_policy_targets(
            act_indices, act_scores, masks, human_actions, degraded,
            temperature=20.0, tac_min_spread=12.0, human_blend=0.25, blunder_margin=28.0,
        )
        self.assertEqual(int(top1[0]), 10)
        self.assertAlmostEqual(float(pi[0].sum()), 1.0, places=5)
        # 样本 0 人类选了 -45 败着，human_blend 必须被归零，p(20) 仅剩纯 softmax exp(-45/20) < 0.12
        self.assertLess(float(pi[0, 20]), 0.12)
        self.assertGreater(float(pi[0, 10]), 0.78)

        # 样本 1 人类选了仅差 8 分的合理次优着法，应获得 human_blend 加成
        pure_p20 = np.exp(-8.0 / 20.0) / (1.0 + np.exp(-8.0 / 20.0) + np.exp(-50.0 / 20.0))
        self.assertGreater(float(pi[1, 20]), float(pure_p20) + 0.08)

    def test_cold_cpp_tt_reset_eliminates_cross_state_contamination(self):
        """复用同一 ExpertAgent 实例时，reset_cold_teacher 必须彻底清除 C++ TT 跨局残留。"""
        rng = random.Random(99)
        s_a = deal(rng, RuleConfig()).apply(Action("flip", (3, 1)))
        s_b = s_a.apply(Action("flip", (3, 3)))

        reused = ExpertAgent(SearchConfig(depth=3, time_limit_ms=500), seed=7)
        reused.choose_actions(s_a, topn=len(s_a.legal_actions()))
        reset_cold_teacher(reused)
        sc_reused, _ = reused.choose_actions(s_b, topn=len(s_b.legal_actions()), return_stats=True)

        fresh = ExpertAgent(SearchConfig(depth=3, time_limit_ms=500), seed=7)
        sc_fresh, _ = fresh.choose_actions(s_b, topn=len(s_b.legal_actions()), return_stats=True)

        for (a1, v1), (a2, v2) in zip(sc_reused, sc_fresh):
            self.assertEqual(a1, a2)
            self.assertAlmostEqual(v1, v2, places=7)

    def test_best_pt_overwrite_rejected_and_end_to_end_pipeline(self):
        """禁止覆盖 best.pt，且小规模离线打标 + 双头蒸馏闭环可正常收敛保存。"""
        with self.assertRaises(ValueError):
            train_dual_distill(out_path="models/best.pt")

        if not (os.path.exists("datasets/p1_v5/metadata.json") and
                (os.path.isdir("军旗复盘") or os.path.isdir("../军旗复盘"))):
            self.skipTest("缺少 p1_v5 或 军旗复盘")

        with tempfile.TemporaryDirectory() as td:
            t_dir = os.path.join(td, "teacher_ds")
            base_p = os.path.join(td, "tiny_base.pt")
            out_p = os.path.join(td, "tiny_distilled.pt")

            tiny_net = JunqiNet(in_channels=38, num_blocks=1, channels=16, scalar_skip=True)
            with torch.no_grad():
                tiny_net.value_head[-1].weight.zero_()
                tiny_net.value_head[-1].bias.zero_()
            tiny_net.save(base_p)

            meta = build_teacher_dataset(
                out_dir=t_dir, p1_dir="datasets/p1_v5",
                train_states=16, val_states=8,
                depth=2, time_limit_ms=120, workers=2, seed=42, max_games=3,
            )
            self.assertEqual(meta["train"]["samples"], 16)
            self.assertEqual(meta["val"]["samples"], 8)

            with np.load(os.path.join(t_dir, "train.npz")) as tr_d:
                self.assertEqual(float(np.abs(tr_d["states"][:, 35]).max()), 0.0)

            res = train_dual_distill(
                teacher_dir=t_dir, p1_dir="datasets/p1_v5",
                base_model=base_p, out_path=out_p,
                epochs=2, batch_size=8, device="cpu", seed=42,
            )
            self.assertTrue(os.path.exists(out_p))
            loaded = JunqiNet.load_from_file(out_p, device="cpu")
            self.assertTrue(loaded.scalar_skip)
            self.assertGreater(
                float(loaded.value_head[-1].weight.norm().item()), 0.0,
                "原本置零的 value_head[-1] 必须已被激活打通梯度",
            )
            self.assertIn("best", res)


if __name__ == "__main__":
    unittest.main()
