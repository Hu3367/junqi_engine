"""回归测试：Value 头的**显式标量旁路**（`scalar_skip`，2026-09-18 新增）。

为什么要这个旁路（实测依据）：17 维显式特征的线性模型在 `p1_v5/test` 上
AUC 0.8593、干净子集 0.9553，而同信息的卷积网络只有 0.7190 / 0.7863
⇒ 网络没吃上"常数平面/计数平面"里的信息。旁路给 Value 分支一条短梯。

本测试守住三件事：
  1. 标量特征与状态张量的语义一致（不是随手算的噪声）；
  2. **默认架构逐位不变**（老检查点必须仍能严格加载 —— 这是开关能引入的前提）；
  3. 落盘/读取能带住开关；裸 state_dict 也能从键名推断。
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from junqi.net import (SCALAR_DIM, SCALAR_MEAN, SCALAR_STD,  # noqa: E402
                       JunqiNet, state_scalars)
from junqi.train_rl import infer_scalar_skip  # noqa: E402


class TestStateScalars(unittest.TestCase):

    def test_shape_and_semantics(self):
        """语义按 `normalize=False` 校验（可读），再单独验标准化公式。"""
        x = torch.zeros(3, 38, 12, 5)
        x[:, 25] = 0.4          # 子力差广播平面
        x[:, 33] = 0.5          # 暗子数 = 0.5*50 = 25 个
        x[:, 32] = 0.25         # ply = 250
        x[:, 34] = 1.0          # phase = 2（尾盘）
        s = state_scalars(x, normalize=False)
        self.assertEqual(tuple(s.shape), (3, SCALAR_DIM))
        # 0=md, 1=|md|, 2=md², 5=暗子数(计数), 6=ply(计数), 7=phase, 16=|md|·尾盘
        self.assertAlmostEqual(float(s[0, 0]), 0.4, places=6)
        self.assertAlmostEqual(float(s[0, 1]), 0.4, places=6)
        self.assertAlmostEqual(float(s[0, 2]), 0.16, places=6)
        self.assertAlmostEqual(float(s[0, 5]), 25.0, places=5)
        self.assertAlmostEqual(float(s[0, 6]), 250.0, places=4)
        self.assertAlmostEqual(float(s[0, 7]), 2.0, places=6)
        self.assertAlmostEqual(float(s[0, 16]), 0.4, places=6)

    def test_normalization_is_fixed_constants(self):
        """标准化必须用**固定常数**（不看批次）：逐元素等于 (raw-mean)/std。"""
        x = torch.rand(8, 38, 12, 5)
        raw = state_scalars(x, normalize=False)
        norm = state_scalars(x, normalize=True)
        expect = (raw - torch.tensor(SCALAR_MEAN)) / torch.tensor(SCALAR_STD)
        self.assertTrue(torch.allclose(norm, expect, atol=1e-6))
        # 单样本与批量结果一致 ⇒ 没有跨样本耦合
        self.assertTrue(torch.allclose(state_scalars(x[:1]),
                                       norm[:1], atol=1e-6))

    def test_short_channel_input_does_not_crash(self):
        """旧版 31/36 通道输入：缺失平面按 0，不抛错（兼容旧模型）。"""
        s = state_scalars(torch.zeros(2, 31, 12, 5))
        self.assertEqual(tuple(s.shape), (2, SCALAR_DIM))
        self.assertTrue(torch.isfinite(s).all())


class TestArchitectureCompatibility(unittest.TestCase):

    def test_default_has_no_scalar_branch(self):
        """默认必须是**老架构**：不能因为加了开关就改变历史模型的键集合。"""
        default = JunqiNet()
        self.assertFalse(default.scalar_skip)
        extra = set(JunqiNet(scalar_skip=True).state_dict()) - set(default.state_dict())
        self.assertEqual(extra, {"value_scalar.0.weight", "value_scalar.0.bias",
                                 "value_scalar.2.weight", "value_scalar.2.bias"})
        # 反向：开旁路的网少了什么？不该少任何键
        self.assertEqual(set(default.state_dict())
                         - set(JunqiNet(scalar_skip=True).state_dict()), set())

    def test_zeroed_branch_reproduces_default_value(self):
        """把旁路权重置 0 后，与默认网络在相同主权重下输出一致。"""
        a, b = JunqiNet(), JunqiNet(scalar_skip=True)
        b.load_state_dict(a.state_dict(), strict=False)   # 缺的只有旁路两对键
        for p in b.value_scalar.parameters():
            p.data.zero_()
        a.eval(); b.eval()
        x = torch.rand(4, 38, 12, 5)
        with torch.no_grad():
            la, va = a(x)
            lb, vb = b(x)
        self.assertTrue(torch.equal(la, lb))
        self.assertTrue(torch.allclose(va, vb, atol=1e-6))

    def test_flag_survives_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.path.join(tmp, "old.pt")
            new = os.path.join(tmp, "new.pt")
            JunqiNet().save(old)
            JunqiNet(scalar_skip=True).save(new)
            self.assertFalse(JunqiNet.load_from_file(old, "cpu").scalar_skip)
            self.assertTrue(JunqiNet.load_from_file(new, "cpu").scalar_skip)
            self.assertFalse(infer_scalar_skip(torch.load(old, map_location="cpu",
                                                          weights_only=False)))
            self.assertTrue(infer_scalar_skip(torch.load(new, map_location="cpu",
                                                         weights_only=False)))

    def test_bare_state_dict_inferrs_from_keys(self):
        """裸 state_dict 没有元信息时按键名推断。"""
        self.assertTrue(infer_scalar_skip(JunqiNet(scalar_skip=True).state_dict()))
        self.assertFalse(infer_scalar_skip(JunqiNet().state_dict()))

    def test_old_checkpoint_still_loads_strictly(self):
        """真正的底线：**已保留的历史权重**与当前主战权重必须一个键都不缺地载入。"""
        for rel in ("models/bc_v5.pt", "models/bc_best.pt"):
            p = os.path.join(BASE, rel)
            if not os.path.exists(p):
                continue
            net = JunqiNet.load_from_file(p, "cpu")
            self.assertFalse(net.scalar_skip, rel)
            self.assertEqual(len(net.state_dict()), 106, rel)
        best_p = os.path.join(BASE, "models/best.pt")
        if os.path.exists(best_p):
            net = JunqiNet.load_from_file(best_p, "cpu")
            expected_len = 110 if net.scalar_skip else 106
            self.assertEqual(len(net.state_dict()), expected_len, "models/best.pt")


if __name__ == "__main__":
    unittest.main()
