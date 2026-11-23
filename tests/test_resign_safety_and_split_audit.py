"""回归测试：认输安全性判据 + Value 数据集切分组成审计。

背景（2026-09-18 第三轮实测）：
  · P3 的认输加速按 value ≤ −0.95 连续 8 回合判终局；**忠实模拟**其在
    p1_v5/test 上的表现：bc_v5.pt 触发 20 局、精度仅 **35%**（真实基率 22.5%）
    ⇒ 误判会把该局终局写错。故必须有一条独立判据，且默认只告警、可选硬门槛。
  · `train_bc` 曾**同种子不可复现**（cuDNN 非确定性）：bc_v5.pt 与同种子重跑只有
    10/106 张量逐位相同。修复后本测试用"纯函数 + 数据审计"两侧守住这些结论。
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from junqi.train_rl import (VALUE_RESIGN_MAX_CUT,  # noqa: E402
                            VALUE_RESIGN_MIN_PRECISION, resign_safety)
from junqi.train_value_distill import resign_tracker_metrics  # noqa: E402


def _game(n: int, plies_start: int = 0):
    return np.arange(plies_start, plies_start + n, dtype=np.float64)


def _labels_seat0_loses(n: int):
    """座位 0（偶数行）全输、座位 1 全赢。"""
    return np.array([2 if k % 2 == 0 else 0 for k in range(n)], dtype=np.int64)


class TestResignTrackerMetrics(unittest.TestCase):

    def test_fires_and_counts_correct_resign(self):
        """座位 0 从 ply=40 起连续 8 次己方回合都 ≤ −0.95，且它确实输 ⇒ 认输正确。"""
        n = 80
        pv = np.full(n, -0.99)
        r = resign_tracker_metrics(pv, _labels_seat0_loses(n), _game(n))
        self.assertEqual(r["fired"], 1)
        self.assertEqual(r["correct"], 1)
        self.assertEqual(r["wrong"], 0)
        self.assertEqual(r["precision"], 1.0)
        self.assertGreater(r["cut_share"], 0.0)

    def test_fires_but_misjudges_when_that_seat_wins(self):
        """同一触发条件，但该座位其实赢 ⇒ 误判（会把终局标签写错）。"""
        n = 80
        pv = np.full(n, -0.99)
        labels = np.array([0 if k % 2 == 0 else 2 for k in range(n)], dtype=np.int64)
        r = resign_tracker_metrics(pv, labels, _game(n))
        self.assertEqual(r["fired"], 1)
        self.assertEqual(r["correct"], 0)
        self.assertEqual(r["wrong"], 1)
        self.assertEqual(r["precision"], 0.0)

    def test_min_ply_guard_prevents_firing(self):
        """ply < min_ply 时不得触发（开局评估不确定）。"""
        n = 80
        pv = np.full(n, -1.0)
        r = resign_tracker_metrics(pv, _labels_seat0_loses(n), _game(n), min_ply=200)
        self.assertEqual(r["fired"], 0)
        self.assertIsNone(r["precision"])

    def test_needs_consecutive_own_turns(self):
        """断续的超低估值不得触发（必须"连续"，且两个座位都要被打断）。"""
        n = 80
        pv = np.full(n, -0.99)
        pv[(np.arange(n) % 4) >= 2] = 0.5      # 两个座位各被打断一次
        r = resign_tracker_metrics(pv, _labels_seat0_loses(n), _game(n))
        self.assertEqual(r["fired"], 0)

    def test_segments_are_per_game(self):
        """ply 归零切局：两局各自独立计数。"""
        n = 60
        plies = np.concatenate([np.arange(n), np.arange(n)])
        pv = np.full(2 * n, -0.99)
        labels = np.concatenate([_labels_seat0_loses(n), _labels_seat0_loses(n)])
        r = resign_tracker_metrics(pv, labels, plies)
        self.assertEqual(r["fired"], 2)
        self.assertEqual(r["correct"], 2)

    def test_empty_input_is_safe(self):
        r = resign_tracker_metrics(np.zeros(0), np.zeros(0, dtype=np.int64),
                                   np.zeros(0))
        self.assertEqual(r["fired"], 0)
        self.assertIsNone(r["precision"])

    def test_matches_real_resign_tracker_on_random_data(self):
        """与 `train_rl.ResignTracker` 逐步对齐 —— 防止纯函数复制逻辑漂移。

        （本函数的存在理由就是"忠实模拟"；一旦与真实判定器不一致，
         它给出的认输精度就没有意义。曾因把"清零对方座位"写错而低估触发率。）
        """
        from junqi.train_rl import ResignTracker
        rng = np.random.RandomState(7)
        n_games, n_plies = 20, 90
        plies = np.concatenate([np.arange(n_plies) for _ in range(n_games)])
        pv = rng.choice([-1.0, -0.97, -0.5, 0.2, 0.9, -0.99],
                        size=n_games * n_plies)
        labels = rng.choice([0, 2], size=n_games * n_plies)
        for threshold in (-0.99, -0.95, -0.5):
            fired = 0
            for g in range(n_games):
                base = g * n_plies
                # 真实用法是**每局新建**一个 tracker（play_selfplay_game 内部构造）
                tr = ResignTracker(threshold=threshold, consecutive=8, min_ply=40)
                for k in range(n_plies):
                    if tr.observe(k % 2, float(pv[base + k]), k):
                        fired += 1
                        break
            got = resign_tracker_metrics(pv, labels, plies, threshold=threshold)
            self.assertEqual(got["fired"], fired,
                             f"threshold={threshold} 与真实判定器不一致")


class TestResignSafety(unittest.TestCase):

    def test_missing_metric_is_unsafe(self):
        """没有 resign 指标 = 未证明 ⇒ 判不安全（不得静默放行）。"""
        ok, detail = resign_safety({"balanced_acc": 0.6, "mae": 0.4,
                                    "collapse_warning": False})
        self.assertFalse(ok)
        self.assertIn("无认输模拟数据", detail)

    def test_never_firing_is_unsafe(self):
        ok, detail = resign_safety({"resign": {"fired": 0, "precision": None,
                                               "cut_share": 0.0}})
        self.assertFalse(ok)
        self.assertIn("永不触发", detail)

    def test_low_precision_is_unsafe(self):
        """实测 bc_v5.pt：20 局 / 35% ⇒ 必须判不安全。"""
        ok, detail = resign_safety({"resign": {"fired": 20, "precision": 0.35,
                                               "cut_share": 0.126}})
        self.assertFalse(ok)
        self.assertIn("误判会写错终局", detail)

    def test_high_precision_but_excessive_cut_is_unsafe(self):
        ok, _ = resign_safety({"resign": {"fired": 30, "precision": 0.95,
                                          "cut_share": VALUE_RESIGN_MAX_CUT + 0.01}})
        self.assertFalse(ok)

    def test_safe_case(self):
        ok, detail = resign_safety({"resign": {"fired": 12, "precision": 0.95,
                                               "cut_share": 0.06}})
        self.assertTrue(ok)
        self.assertIn("95.0%", detail)
        self.assertGreaterEqual(VALUE_RESIGN_MIN_PRECISION, 0.9)


class TestSplitCompositionAudit(unittest.TestCase):
    """`scripts/audit_value_dataset_splits.py` 必须能区分"健全"与"方向反转"的数据集。"""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        path = os.path.join(BASE, "scripts", "audit_value_dataset_splits.py")
        spec = importlib.util.spec_from_file_location("audit_value_splits", path)
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def test_new_dataset_is_flagged_healthy(self):
        p1 = os.path.join(BASE, "datasets", "p1_v5")
        if not os.path.exists(os.path.join(p1, "test.npz")):
            self.skipTest("datasets/p1_v5 不存在")
        r = self.mod.audit_split(p1, "test")
        self.assertGreater(r["baseline_material_sign"]["auc"], 0.6,
                           "p1_v5/test 的纯子力差方向必须健全")
        self.assertAlmostEqual(r["baseline_const_draw"]["balanced_acc"], 0.3333,
                               places=3)

    def test_old_dataset_is_flagged_broken(self):
        """旧集（seat_index 参考系）必须被标成方向可疑 —— 这正是它不可用于验收的原因。"""
        p1 = os.path.join(BASE, "datasets", "p1_v3")
        if not os.path.exists(os.path.join(p1, "test.npz")):
            self.skipTest("datasets/p1_v3 不存在")
        r = self.mod.audit_split(p1, "test")
        self.assertLess(r["baseline_material_sign"]["auc"], 0.6)

    def test_split_composition_is_visible(self):
        """和棋占比必须逐划分暴露（val 44.8% vs test 54.8% 是阈值不可跨用的根因）。"""
        p1 = os.path.join(BASE, "datasets", "p1_v5")
        if not os.path.exists(os.path.join(p1, "val.npz")):
            self.skipTest("datasets/p1_v5 不存在")
        val = self.mod.audit_split(p1, "val")
        test = self.mod.audit_split(p1, "test")
        self.assertGreater(abs(val["draw_share"] - test["draw_share"]), 0.05,
                           "两个划分的和棋占比差异应被记录（>5pp）")


if __name__ == "__main__":
    unittest.main()
