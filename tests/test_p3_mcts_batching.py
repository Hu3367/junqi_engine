"""P3/B2 验收：MCTS 波式叶子批处理（`MCTS(batch_size=...)`）。

阶段归属：**P3（强化学习自博弈）**。计划：
`docs/05-ExecutionPlans/P3_SELFPLAY_UNLOCK_PLAN_2026-09-18.md` §2 B2。

验收语义（**已按用户 2026-09-18 确认修正**，原计划"逐位一致 + ≥3×"在单局搜索内
数学上不可兼得：PUCT 第 k+1 次模拟的选择依赖第 k 次反传后的统计）：
  1. `batch_size=1` 必须与**改动前**逐位一致 —— 由
     `scratch/p3_mcts_baseline.py capture|verify` 承担（改动前已 capture 12 局面）；
     本文件用**同一次搜索内自洽**的方式固化"串行路径未被波式改动"这一点：
     `batch_size=1` 与显式不传 batch_size 必须给出完全相同的动作序列与访问分布。
  2. `batch_size>1` 只要求"近似"（决策/访问分布在合理带宽内），**不得**用它做
     可复现性声明。
  3. 边界：sims 非批宽整倍数、单合法动作、全终局波、网络无 predict_batch。
"""
from __future__ import annotations

import random
import unittest

import numpy as np
import torch

from junqi.config import RuleConfig
from junqi.mcts import MCTS
from junqi.net import JunqiNet
from junqi.state import GameState, deal


class _StubNet:
    """最小网络替身：`predict_state` + `predict_batch`。

    ⚠️ `predict_batch` 是**改动前既有契约**：MCTS 根节点展开要对 K=4 个采样世界
    做一次批量先验（`mcts.py` 根节点段），因此任何能跑搜索的网络都必须实现它。
    本替身的批量实现逐条转发给 `predict_state`，保证两条路径给出相同数值，
    从而让"波式 vs 串行"的差异只来自调度、不来自实现不一致。
    """

    def __init__(self):
        self.single_calls = 0
        self.batch_calls = 0
        self.batch_sizes = []

    def predict_state(self, state, seat=None, world=None, history_counts=None,
                      device="cpu", acts=None):
        self.single_calls += 1
        acts = acts if acts is not None else state.legal_actions()
        if not acts:
            return {}, 0.0
        # 固定、可复现的伪先验 + 伪价值（依赖动作顺序，不依赖随机源）
        n = len(acts)
        pol = {}
        for i, a in enumerate(acts):
            pol[a] = (i + 1) / (n * (n + 1) / 2)
        return pol, (0.25 if n % 2 else -0.25)

    def predict_batch(self, items, device="cpu"):
        self.batch_calls += 1
        self.batch_sizes.append(len(items))
        out = []
        for it in items:
            st, seat, world = it[0], it[1], it[2]
            hist = it[3] if len(it) > 3 else None
            out.append(self.predict_state(st, seat=seat, world=world,
                                          history_counts=hist, device=device))
        return out


class _RootOnlyNet:
    """只有 predict_batch、没有真正逐条推理——用于验证波式路径**不走**逐条 API。

    `predict_batch` 自行生成伪先验/伪价值（**不转发**给 predict_state），
    因此一旦 MCTS 在任何叶子评估处退回逐条 `predict_state`，本替身会直接
    抛 AssertionError 而不是静默通过。
    """

    def __init__(self):
        self.batch_calls = 0
        self.batch_sizes = []

    def predict_batch(self, items, device="cpu"):
        self.batch_calls += 1
        self.batch_sizes.append(len(items))
        out = []
        for it in items:
            st = it[0]
            acts = st.legal_actions()
            if not acts:
                out.append(({}, 0.0))
                continue
            n = len(acts)
            pol = {a: (i + 1) / (n * (n + 1) / 2) for i, a in enumerate(acts)}
            out.append((pol, 0.25 if n % 2 else -0.25))
        return out

    def predict_state(self, *a, **kw):                # pragma: no cover
        raise AssertionError(
            "波式路径不得调用逐条 predict_state（应当只走 predict_batch）")


def _wave_batch_sizes(net) -> list[int]:
    """剔除根节点那一次批量（改动前既有行为）后的波式批宽序列。"""
    return list(net.batch_sizes[1:])


def _state(seed: int = 3) -> GameState:
    return deal(random.Random(seed), RuleConfig())


def _run(net, st, sims, batch_size=None, seed=101):
    rng = random.Random(seed)
    kw = {} if batch_size is None else {"batch_size": batch_size}
    mcts = MCTS(net, simulations=sims, device="cpu", **kw)
    act, pi_vec, pi_dict, leaf, rv = mcts.search(
        st, temperature=1.0, add_noise=False, rng=rng, history_counts=None)
    return act, pi_dict, pi_vec, leaf, rv


class TestSerialPathUnchanged(unittest.TestCase):
    """batch_size=1 必须与"未引入 batch 参数"的行为完全一致。"""

    def test_default_equals_explicit_one(self):
        net = _StubNet()
        st = _state(11)
        a0, pi0, vec0, leaf0, rv0 = _run(net, st, sims=16, batch_size=None, seed=7)
        a1, pi1, vec1, leaf1, rv1 = _run(net, st, sims=16, batch_size=1, seed=7)
        self.assertEqual(a0, a1)
        self.assertEqual({str(k): v for k, v in pi0.items()},
                         {str(k): v for k, v in pi1.items()})
        self.assertTrue(np.array_equal(vec0, vec1))
        self.assertEqual(leaf0 and len(leaf0), leaf1 and len(leaf1))
        self.assertEqual(rv0, rv1)

    def test_batch_size_one_only_uses_root_batch(self):
        """batch_size=1：只允许**根节点**那一次单样本公共态批量（world=None），
        模拟循环内不得出现任何批量调用。"""
        net = _StubNet()
        _run(net, _state(12), sims=12, batch_size=1, seed=5)
        self.assertEqual(net.batch_calls, 1,
                         f"batch_size=1 只应发生根节点批量；实测 {net.batch_sizes}")
        self.assertEqual(net.batch_sizes[0], 1,
                         "根节点批量的宽度应为 1（纯公共状态 world=None 单次先验评估）")
        self.assertEqual(_wave_batch_sizes(net), [],
                         "模拟循环内不得有任何批量调用")


class TestWavePath(unittest.TestCase):
    """batch_size>1：走批量 API、模拟数与 sims 精确一致、边界不崩。"""

    def test_wave_calls_batch_api(self):
        net = _StubNet()
        _run(net, _state(13), sims=16, batch_size=4, seed=9)
        waves = _wave_batch_sizes(net)
        self.assertGreater(len(waves), 0, "batch>1 必须在模拟循环内使用 predict_batch")
        self.assertTrue(all(1 <= n <= 4 for n in waves),
                        f"波宽不得超过 batch_size：{waves}")
        self.assertEqual(sum(waves), 16,
                         f"所有模拟都必须进批（不漏模拟）：{waves}")

    def test_sims_not_multiple_of_batch(self):
        """sims 非批宽整倍数时最后一波必须收窄，且总模拟数精确等于 sims。"""
        net = _StubNet()
        _run(net, _state(14), sims=13, batch_size=4, seed=3)
        waves = _wave_batch_sizes(net)
        self.assertEqual(sum(waves), 13, f"总模拟数必须为 13：{waves}")
        self.assertEqual(waves[-1], 1, f"13 = 4+4+4+1，末波应为 1：{waves}")

    def test_no_per_item_inference_in_wave_path(self):
        """波式路径只走 predict_batch，不得退回逐条 predict_state。"""
        net = _RootOnlyNet()
        _run(net, _state(15), sims=16, batch_size=8, seed=4)
        self.assertGreater(len(_wave_batch_sizes(net)), 0)

    def test_wave_visits_match_sims(self):
        """访问分布必须归一（波式漏反传会破坏归一性）。"""
        net = _StubNet()
        # _run 返回顺序: (act, pi_dict, pi_vec, leaf, rv)
        _act, pi_dict, pi_vec, _leaf, _rv = _run(
            net, _state(15), sims=24, batch_size=8, seed=21)
        self.assertAlmostEqual(float(np.asarray(pi_vec).sum()), 1.0, places=6,
                               msg="访问分布必须归一（pi_vec）")
        self.assertAlmostEqual(sum(pi_dict.values()), 1.0, places=6,
                               msg="访问分布必须归一（pi_dict）")

    def test_wave_handles_single_action_state(self):
        """单合法动作：MCTS 直接返回该动作，不进模拟循环（波式也不得崩）。"""
        net = _StubNet()
        st = _state(16)
        acts = st.legal_actions()
        self.assertGreater(len(acts), 1, "本测试需要 ≥2 个合法动作的前置检查")
        mcts = MCTS(net, simulations=8, device="cpu", batch_size=8)
        with unittest.mock.patch.object(GameState, "legal_actions",
                                        return_value=[acts[0]]):
            a, _vec, pd, _leaf, rv = mcts.search(st, temperature=1.0,
                                                 add_noise=False,
                                                 rng=random.Random(1))
        self.assertEqual(a, acts[0])
        self.assertEqual(pd, {acts[0]: 1.0})
        self.assertIsNone(rv, "强制单着无树统计，root_value 应为 None")

    def test_batch_size_downgraded_without_predict_batch(self):
        """网络缺 predict_batch ⇒ 构造时把 batch_size 降为 1（不静默走波式）。"""
        class _NoBatch:
            def predict_state(self, *a, **kw):
                return {}, 0.0

        mcts = MCTS(_NoBatch(), simulations=8, device="cpu", batch_size=8)
        self.assertEqual(mcts.batch_size, 1,
                         "无 predict_batch 时必须把 batch_size 降为 1")

    def test_batch_size_zero_or_negative_coerced(self):
        """batch_size<=0 必须夹到 1（等价串行），不得产生空波死循环。"""
        net = _StubNet()
        for bs in (0, -3):
            mcts = MCTS(net, simulations=4, device="cpu", batch_size=bs)
            self.assertEqual(mcts.batch_size, 1)

    def test_wave_deterministic_under_same_seed(self):
        """同一 batch_size 与同一种子必须完全可复现（波式内部无未播种随机源）。"""
        net = _StubNet()
        st = _state(18)
        r1 = _run(net, st, sims=16, batch_size=4, seed=33)
        r2 = _run(net, st, sims=16, batch_size=4, seed=33)
        self.assertEqual(r1[0], r2[0])
        self.assertEqual({str(k): v for k, v in r1[1].items()},
                         {str(k): v for k, v in r2[1].items()})


class TestRealNetEquivalence(unittest.TestCase):
    """真实网络上的 batch=1 逐位自洽（与 scratch/p3_mcts_baseline.py verify 互补）。"""

    def setUp(self):
        self.net = JunqiNet(num_blocks=1, channels=16)
        self.net.eval()

    def test_batch_one_bitwise_stable_across_runs(self):
        st = _state(19)
        a0, pi0, v0, _l0, rv0 = _run(self.net, st, sims=10, batch_size=1, seed=77)
        a1, pi1, v1, _l1, rv1 = _run(self.net, st, sims=10, batch_size=1, seed=77)
        self.assertEqual(a0, a1)
        self.assertTrue(np.array_equal(v0, v1))
        self.assertEqual(rv0, rv1)
        for k in pi0:
            self.assertAlmostEqual(pi0[k], pi1[k], places=12)


if __name__ == "__main__":
    unittest.main()
