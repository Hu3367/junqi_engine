"""P3 入口修复回归：热启动基座的实测选择 + 对手配比预置。

背景（2026-09-18）：
- 旧热启动是"候选列表里第一个存在的文件就用"，其依据（注释里的 0.735/0.288）
  已被定证为**跨版本泄漏值**，而首选文件后来被重建为诚实值 0.3247（低于 1/3 随机）。
- P3 的认输加速直接读 Value 头输出判终局 ⇒ 从无判别力的 Value 头起步会毒化 z 标签
  （历史实证：认输标签进 Value 会自证回路，准确率 60% -> 16%）。
故基座改为**按实测 Value 健康度选择**，并新增显式 `--base` 与 `--require-healthy-base`。
"""
from __future__ import annotations

import os
import tempfile
import unittest

from junqi.train_rl import (OPP_MIX, OPP_MIX_PRESETS, VALUE_ACCEPT_AUC,
                            WARMSTART_BASE_CANDIDATES,
                            WARMSTART_LEGACY_PROBE_INVALID,
                            _probe_base_value_health, select_warmstart_base,
                            summarize_opponent_mix, value_acceptance)


def _health(acc: float, mae: float = 0.40, collapse: bool = False,
            auc: float = 0.75) -> dict:
    """构造一个探针返回值（accepted 由调用方按验收线自行给出）。"""
    accepted = ((acc >= 0.45) and (mae < 0.55) and (auc >= VALUE_ACCEPT_AUC)
                and not collapse)
    return {"balanced_acc": acc, "mae": mae, "auc": auc,
            "collapse_warning": collapse, "accepted": accepted,
            "detail": f"acc={acc}"}


class TestWarmstartBaseSelection(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _mk(self, name: str) -> str:
        p = os.path.join(self.dir, name)
        with open(p, "wb") as f:
            f.write(b"stub")
        return p

    def test_picks_first_accepted_and_early_exits(self):
        """首个达标者即采用，且不再探测后续候选（成本控制）。"""
        a, b, c = self._mk("a.pt"), self._mk("b.pt"), self._mk("c.pt")
        calls = []

        def probe(path):
            calls.append(path)
            return _health(0.50 if path == b else 0.30)

        chosen, report = select_warmstart_base([a, b, c], probe)

        self.assertEqual(chosen, b)
        self.assertEqual(calls, [a, b], "达标后必须提前退出，不该再探 c")
        rows = {r["path"]: r for r in report}
        self.assertFalse(rows[a]["accepted"])
        self.assertTrue(rows[b]["accepted"])
        self.assertTrue(rows[c]["skipped"], "未探测的候选应标 skipped")

    def test_falls_back_to_first_in_priority_order(self):
        """无达标者时按**候选表顺序**取第一个可用者，而不是准确率最高者。

        反泄漏理由：探针集（p1_v3/test）与 p1_v2 血统模型的训练语料重叠约 80%，
        p1_v2 血统候选（如 models/best.pt）在本探针上被系统性虚高；
        若按"跨候选准确率排序"回退，会优先选中被虚高的旧血统模型。
        候选表顺序本身按血统可信度排列，故按顺序取第一个才安全。
        """
        a, b = self._mk("a.pt"), self._mk("b.pt")
        accs = {a: 0.20, b: 0.44}          # b 准确率更高，但都没达标

        chosen, report = select_warmstart_base(
            [a, b], lambda p: _health(accs[p]))

        self.assertEqual(chosen, a, "必须按顺序取第一个可用者，而非准确率最高的 b")
        self.assertFalse(any(r.get("accepted") for r in report if r.get("exists")))

    def test_require_healthy_raises_when_none_accepted(self):
        """硬门槛开启时，无达标基座必须报错，而不是静默用差基座。"""
        a = self._mk("a.pt")
        with self.assertRaises(RuntimeError) as ctx:
            select_warmstart_base([a], lambda p: _health(0.31),
                                  require_healthy=True)
        msg = str(ctx.exception)
        self.assertIn("--require-healthy-base", msg)
        self.assertIn(os.path.basename(a), msg)

    def test_does_not_accept_collapsed_head(self):
        """即使 balanced_acc 高，塌缩告警也必须判为不达标。"""
        a = self._mk("a.pt")
        chosen, report = select_warmstart_base(
            [a], lambda p: _health(0.60, collapse=True), require_healthy=False)
        self.assertFalse(report[0]["accepted"])
        self.assertTrue(report[0]["collapse_warning"])
        self.assertEqual(chosen, a, "非硬门槛下仍应返回最佳候选供上层强告警")

    def test_missing_and_unloadable_candidates(self):
        """不存在的文件标 skipped；加载失败的标 error，且不炸掉整个选择。"""
        good = self._mk("good.pt")
        missing = os.path.join(self.dir, "nope.pt")
        bad = self._mk("bad.pt")

        def probe(path):
            if path == bad:
                return None
            return _health(0.50)

        chosen, report = select_warmstart_base([missing, bad, good], probe)
        rows = {r["path"]: r for r in report}

        self.assertEqual(chosen, good)
        self.assertTrue(rows[missing]["skipped"])
        self.assertFalse(rows[missing]["exists"])
        self.assertEqual(rows[bad].get("error"), "无法加载")

    def test_no_usable_candidate_returns_none(self):
        """全部缺失时返回 None（冷启动），硬门槛下抛错。"""
        chosen, _ = select_warmstart_base(
            [os.path.join(self.dir, "x.pt")], lambda p: _health(0.9))
        self.assertIsNone(chosen)

        with self.assertRaises(RuntimeError):
            select_warmstart_base([os.path.join(self.dir, "x.pt")],
                                  lambda p: _health(0.9),
                                  require_healthy=True)

    def test_candidate_table_is_sane(self):
        self.assertTrue(WARMSTART_BASE_CANDIDATES)
        self.assertEqual(len(set(WARMSTART_BASE_CANDIDATES)),
                         len(WARMSTART_BASE_CANDIDATES))
        self.assertTrue(all(p.endswith(".pt") for p in WARMSTART_BASE_CANDIDATES))

    def test_legacy_lineage_excluded_from_auto_candidates(self):
        """旧血统（探针被污染、结果被虚高）的模型不得进入自动候选表。

        实测证据（2026-09-18 在新验收集 p1_v5 上复算）：这些模型在**修正后**的
        验收集上依然全部不达标（多数栽在 MAE 或 AUC 线）—— 例如 `models/best.pt`
        平衡acc 0.4972 / MAE 0.6051 / AUC 0.4374。故"不得进自动表"的结论不变，
        理由从"探针不可信"变为"探针可信、它们确实不健康"。
        """
        for legacy in WARMSTART_LEGACY_PROBE_INVALID:
            self.assertNotIn(legacy, WARMSTART_BASE_CANDIDATES)
        self.assertIn("models/best.pt", WARMSTART_LEGACY_PROBE_INVALID)

    def test_candidate_table_has_lineage_clean_base_first(self):
        """候选表首位必须是**主干只在 p1_v5/train 上训过**的干净基座。

        2026-09-18 第二十六批起首位是 `value_v5_scalar.pt`（p1_v5 主干 + 只训的
        17 维标量旁路）：实测 test 平衡acc 0.4853 / MAE 0.4831 / AUC 0.8207、
        干净子集 AUC 0.9394，且 **4 个 seed 全部过线**（均值 0.4971/0.4878/0.8286）
        —— 对比旧的 `bc_v5.pt`（0.4515，仅 +0.0015，多种子 1/5）。
        """
        self.assertEqual(WARMSTART_BASE_CANDIDATES[0], "models/value_v5_scalar.pt")
        self.assertIn("models/bc_v5.pt", WARMSTART_BASE_CANDIDATES)   # 回退
        for legacy in WARMSTART_LEGACY_PROBE_INVALID:
            self.assertNotIn(legacy, WARMSTART_BASE_CANDIDATES)

    def test_low_auc_candidate_is_not_accepted(self):
        """AUC 低于线（方向反转/无判别力）的候选不得被判达标。"""
        a = self._mk("a.pt")
        chosen, report = select_warmstart_base(
            [a], lambda p: _health(0.60, auc=0.45), require_healthy=False)
        self.assertFalse(report[0]["accepted"])
        ok, detail = value_acceptance({"balanced_acc": 0.60, "mae": 0.40,
                                       "auc": 0.45, "collapse_warning": False})
        self.assertFalse(ok)
        self.assertIn("AUC", detail)

    def test_real_probe_reports_auc_and_passes_on_corrected_base(self):
        """真实探针必须给出 auc 字段；若干净基座在场，它应当被判达标。

        这是"新验收集上线 + --require-healthy-base 能报通过"的端到端守卫。
        """
        p = "models/bc_v5.pt"
        if not os.path.exists(p):
            self.skipTest("models/bc_v5.pt 不存在（未重建基座）")
        h = _probe_base_value_health(p, "cpu")
        self.assertIsNotNone(h)
        self.assertIn("auc", h)
        self.assertGreaterEqual(h["auc"], VALUE_ACCEPT_AUC)
        self.assertTrue(h["accepted"], h["detail"])

    def test_real_probe_returns_none_on_garbage(self):
        """真实探针遇到坏文件必须返回 None（而不是抛异常炸掉训练启动）。"""
        p = self._mk("garbage.pt")
        self.assertIsNone(_probe_base_value_health(p, "cpu"))


class TestOppMixPresets(unittest.TestCase):

    def test_all_presets_sum_to_one(self):
        for name, mix in OPP_MIX_PRESETS.items():
            self.assertAlmostEqual(sum(mix.values()), 1.0, places=6,
                                   msg=f"预置 {name} 概率和不为 1")

    def test_baseline_unchanged(self):
        """baseline 是已验收基线，不得被顺手改动。"""
        self.assertEqual(OPP_MIX_PRESETS["baseline"], dict(OPP_MIX))
        self.assertAlmostEqual(OPP_MIX["mirror"], 0.50)

    def test_diverse_preset_unchanged(self):
        self.assertEqual(OPP_MIX_PRESETS["diverse"],
                         {"mirror": 0.30, "best": 0.30, "expert": 0.20,
                          "greedy": 0.15, "random": 0.05})

    def test_diverse_hard_reduces_inbreeding(self):
        """B1 的目标：mirror 落进 20%~30% 且 expert 显著提高。"""
        hard = OPP_MIX_PRESETS["diverse_hard"]
        self.assertLessEqual(hard["mirror"], 0.25)
        self.assertGreaterEqual(hard["mirror"], 0.20)
        self.assertGreaterEqual(hard["expert"], 0.30)
        self.assertGreater(hard["expert"], OPP_MIX_PRESETS["diverse"]["expert"])
        self.assertLess(hard["mirror"], OPP_MIX_PRESETS["diverse"]["mirror"])
        # 外部梯度（expert + best + greedy + random）必须占绝对多数
        self.assertGreaterEqual(1.0 - hard["mirror"], 0.75)


class TestOpponentMixSummary(unittest.TestCase):
    """B1 补：逐轮对手实际占比汇总（P4.4"真实对手多样性"门槛的取证口径）。"""

    def test_subkeys_do_not_inflate_denominator(self):
        """回归：best 的**子键**不得被当成独立对手计入分母。

        这是实现时真实踩到的 bug：计数器里同时有 `best` 与
        `best_released`/`best_snapshot`，若用 `sum(counts.values())` 当分母，
        best 会被重复计入（分母虚高、所有占比被人为压低）。
        """
        counts = {"mirror": 20, "best": 30, "best_released": 10,
                  "best_snapshot": 20, "expert": 30, "greedy": 15, "random": 5}
        actual, subsplit, _dev = summarize_opponent_mix(
            counts, OPP_MIX_PRESETS["diverse_hard"])
        # 分母必须是 100（主键和），不是 130（含子键）
        self.assertAlmostEqual(actual["best"], 0.30, places=6)
        self.assertAlmostEqual(actual["mirror"], 0.20, places=6)
        self.assertAlmostEqual(sum(actual.values()), 1.0, places=6)
        # 拆分：10/30 与 20/30
        self.assertAlmostEqual(subsplit["best_released"], 0.333, places=3)
        self.assertAlmostEqual(subsplit["best_snapshot"], 0.667, places=3)

    def test_deviation_is_reported_in_percentage_points(self):
        """偏差单位必须是**百分点**（P4.4 门槛写的是 >10pp）。"""
        counts = {"mirror": 50, "best": 25, "expert": 10, "greedy": 10,
                  "random": 5}
        _a, _s, dev = summarize_opponent_mix(counts, OPP_MIX_PRESETS["baseline"])
        for k, v in dev.items():
            self.assertAlmostEqual(v, 0.0, places=6, msg=f"{k} 应无偏差")
        counts["mirror"] = 60
        counts["best"] = 20            # 保持总数 100，使偏差可整数核对
        counts["random"] = 0
        _a2, _s2, dev2 = summarize_opponent_mix(counts, OPP_MIX_PRESETS["baseline"])
        self.assertAlmostEqual(dev2["mirror"], 10.0, places=1)
        self.assertAlmostEqual(dev2["random"], -5.0, places=1)
        self.assertAlmostEqual(dev2["best"], -5.0, places=1)

    def test_no_best_samples_yields_empty_subsplit(self):
        counts = {"mirror": 50, "expert": 25, "greedy": 20, "random": 5}
        actual, subsplit, _dev = summarize_opponent_mix(
            counts, OPP_MIX_PRESETS["baseline"])
        self.assertEqual(subsplit, {})
        self.assertAlmostEqual(actual["best"], 0.0)

    def test_empty_counts_does_not_divide_by_zero(self):
        actual, subsplit, dev = summarize_opponent_mix({}, OPP_MIX_PRESETS["baseline"])
        self.assertEqual(subsplit, {})
        self.assertAlmostEqual(sum(actual.values()), 0.0)
        self.assertEqual(set(dev), set(OPP_MIX_PRESETS["baseline"]))


if __name__ == "__main__":
    unittest.main()
