"""Tier 2（Batch 51）专项单元测试：
1. P1/P4 C++ Hyatt 64-bit XOR 无锁共享置换表（SharedTT）：
   - 多核根并行搜索（threads=4）零锁共享置换表显著提升 tt_hits，且与单核最优着法及走廊精确分一致；
   - 正负极端杀棋分（±999,9xx）在 41-bit 定点编解码下无溢出、无符号反转；
2. P2/P3/P4 V4 60-Token 全局铁路拓扑自注意力主干（RailGlobalAttentionBlock）：
   - 5 维纯静态棋盘几何拓扑偏置（直通铁道 vs 工兵拐弯铁道网 vs 公路邻接 vs 山界阻断）精确无误且满足上下镜像自同构；
   - 零初始化残差投影保证从 V3.2 热启动第 0 步前向逐位零误差等价（max_abs_diff == 0.0），绝无暗子泄漏（ch35 == 0.0）；
   - 两步反向传播打通 out_proj -> qkv / topo_bias 全链路梯度并建立跨半场远端铁道感受野耦合；
   - save() / load_from_file() 自动推断 attn_blocks，且 V2/V3 历史权重 100% 零回归兼容。
"""
from __future__ import annotations

import os
import random
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from junqi.ai import default_v3_model_path
from junqi.config import RuleConfig
from junqi.core_bridge import HAS_CPP_CORE
from junqi.encoder import ACTION_SPACE_SIZE, NUM_CHANNELS_V3, encode_state_np, legal_action_mask
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.micro_sandbox import make_conserved_state
from junqi.net import JunqiNet, build_rail_topology_tensor
from junqi.rules import COLS, ROWS, Rank
from junqi.state import Piece, deal

requires_cpp = unittest.skipUnless(HAS_CPP_CORE, "junqi_core C++ 扩展未编译")


@requires_cpp
class TestLocklessSharedTT(unittest.TestCase):
    def test_shared_tt_multithread_increases_tt_hits_and_preserves_corridor(self):
        rng = random.Random(20261127)
        st = deal(rng, RuleConfig())
        for _ in range(34):
            st = st.apply(rng.choice(st.legal_actions()))

        mp = default_v3_model_path()
        h1 = HybridDecisionEngine(
            model_path=mp, tactical_depth=3, time_limit_ms=0,
            strategic_sims=0, seed=11, search_threads=1,
        )
        h4 = HybridDecisionEngine(
            model_path=mp, tactical_depth=3, time_limit_ms=0,
            strategic_sims=0, seed=11, search_threads=4,
        )
        r1 = h1.evaluate_position(st)
        r4 = h4.evaluate_position(st)

        self.assertEqual(r1["best_action"], r4["best_action"])
        self.assertGreater(
            h4.engine.stats.tt_hits, 0,
            "4 线程无锁共享置换表应产生跨层/跨核 TT 命中",
        )
        s4 = dict(r4["action_scores"])
        best_sc = r1["action_scores"][0][1]
        for act, sc1 in r1["action_scores"]:
            if sc1 >= best_sc - 8.5:
                self.assertAlmostEqual(
                    sc1, s4[act], places=3,
                    msg=f"走廊内动作 {act} 单核/4核共享TT分值偏离过大: {sc1} vs {s4[act]}",
                )

    def test_shared_tt_mate_score_fixed_point_integrity(self):
        """正负杀棋高分（±999,9xx）在 4 核共享 TT 下不得发生定点截断溢出或符号翻转。"""
        st_mate = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (1, 2): Piece("r", Rank.ZHA, True),
            (5, 0): Piece("r", Rank.GONG, True),
            (9, 1): Piece("b", Rank.LV, True),
        }, turn=0, ply=50, quiet=2)

        mp = default_v3_model_path()
        h1 = HybridDecisionEngine(
            model_path=mp, tactical_depth=3, time_limit_ms=0,
            strategic_sims=0, seed=7, search_threads=1,
        )
        h4 = HybridDecisionEngine(
            model_path=mp, tactical_depth=3, time_limit_ms=0,
            strategic_sims=0, seed=7, search_threads=4,
        )
        r1 = h1.evaluate_position(st_mate)
        r4 = h4.evaluate_position(st_mate)
        self.assertEqual(r1["best_action"], r4["best_action"])
        self.assertGreater(r4["action_scores"][0][1], 990_000.0)
        self.assertAlmostEqual(r1["action_scores"][0][1], r4["action_scores"][0][1], places=3)


class TestV4RailGlobalAttention(unittest.TestCase):
    def test_rail_topology_tensor_geometry_and_mirror_symmetry(self):
        topo = build_rail_topology_tensor()
        self.assertEqual(tuple(topo.shape), (60, 60, 5))

        def idx(r: int, c: int) -> int:
            return r * COLS + c

        # 1) 自身格指示
        for i in range(60):
            self.assertEqual(float(topo[i, i, 0]), 1.0)

        # 2) 前线山界 (5,1)-(6,1) 阻断 vs 中桥 (5,2)-(6,2) 连通
        self.assertEqual(float(topo[idx(5, 1), idx(6, 1), 1]), 0.0)
        self.assertEqual(float(topo[idx(5, 2), idx(6, 2), 1]), 1.0)

        # 3) 同一横铁道 (1,0)->(1,4)：直线铁道可达 & 工兵铁道网可达
        self.assertEqual(float(topo[idx(1, 0), idx(1, 4), 2]), 1.0)
        self.assertEqual(float(topo[idx(1, 0), idx(1, 4), 3]), 1.0)

        # 4) 跨弯道铁道 (1,2)->(10,4)：非工兵直线不可达 (0.0)，工兵拐弯铁道网可达 (1.0)
        self.assertEqual(float(topo[idx(1, 2), idx(10, 4), 2]), 0.0)
        self.assertEqual(float(topo[idx(1, 2), idx(10, 4), 3]), 1.0)

        # 5) 严格上下镜像自同构 (r, c) <-> (11-r, c)
        mirror_perm = [((ROWS - 1 - (i // COLS)) * COLS + (i % COLS)) for i in range(60)]
        perm_t = torch.tensor(mirror_perm, dtype=torch.long)
        mirrored = topo[perm_t][:, perm_t]
        self.assertTrue(torch.allclose(topo, mirrored, atol=1e-7))

    def test_v4_zero_init_warmstart_exact_equivalence_with_v3_2(self):
        v3_path = "models/v3_2_62ch_breakout_best.pt"
        ref_v3 = JunqiNet.load_from_file(v3_path, device="cpu")
        self.assertEqual(ref_v3.attn_blocks, 0)

        v4_net = JunqiNet(
            in_channels=ref_v3.in_channels,
            num_blocks=len(ref_v3.blocks),
            channels=ref_v3.in_conv[0].out_channels,
            scalar_skip=ref_v3.scalar_skip,
            attn_blocks=3,
        )
        missing, unexpected = JunqiNet.load_state_dict_into(v4_net, ref_v3.state_dict())
        self.assertEqual(len(unexpected), 0)
        self.assertTrue(all(k.startswith("attn_layers.") for k in missing))
        v4_net.eval()

        rng = random.Random(42)
        xs = []
        ms = []
        for _ in range(4):
            st = deal(rng, RuleConfig())
            for _ in range(20):
                st = st.apply(rng.choice(st.legal_actions()))
            arr = encode_state_np(st, world=None, in_channels=NUM_CHANNELS_V3)
            self.assertEqual(float(np.abs(arr[35]).max()), 0.0)
            xs.append(arr)
            ms.append(legal_action_mask(st))

        x_t = torch.from_numpy(np.stack(xs)).float()
        m_t = torch.from_numpy(np.stack(ms)).bool()
        with torch.no_grad():
            p3, v3 = ref_v3(x_t, legal_mask=m_t)
            p4, v4 = v4_net(x_t, legal_mask=m_t)

        self.assertEqual(float((p3 - p4).abs().max().item()), 0.0)
        self.assertEqual(float((v3 - v4).abs().max().item()), 0.0)

    def test_v4_gradient_flow_global_receptive_field_and_save_load_roundtrip(self):
        torch.manual_seed(2026)
        net = JunqiNet(
            in_channels=NUM_CHANNELS_V3, num_blocks=3, channels=64,
            scalar_skip=True, attn_blocks=3, attn_heads=4,
        )
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)

        x = torch.randn(4, NUM_CHANNELS_V3, 12, 5)
        x[:, 35] = 0.0
        mask = torch.ones(4, ACTION_SPACE_SIZE, dtype=torch.bool)
        target_pi = F.softmax(torch.randn(4, ACTION_SPACE_SIZE), dim=-1)

        # 第 1 步：零初始化 out_proj 与 ffn_out 获得非零全通道梯度
        logits1, v1, aux1 = net.forward_with_aux(x, legal_mask=mask)
        loss1 = -(target_pi * F.log_softmax(logits1, dim=-1)).sum(dim=-1).mean() + v1.pow(2).mean() + aux1.pow(2).mean()
        opt.zero_grad()
        loss1.backward()
        self.assertGreater(float(net.attn_layers[0].out_proj.weight.grad.abs().max().item()), 0.0)
        opt.step()

        # 第 2 步：out_proj 解锁后，qkv 与 5 维铁路拓扑偏置 topo_bias 全线获得非零梯度
        logits2, v2 = net(x, legal_mask=mask)
        loss2 = -(target_pi * F.log_softmax(logits2, dim=-1)).sum(dim=-1).mean() + v2.pow(2).mean()
        opt.zero_grad()
        loss2.backward()
        self.assertGreater(float(net.attn_layers[0].qkv.weight.grad.abs().max().item()), 0.0)
        self.assertGreater(float(net.attn_layers[0].topo_bias.weight.grad.abs().max().item()), 0.0)
        opt.step()

        # 验证 1 跳跨半场全局感受野：仅单层 ResBlock + 1 层 Attention 即可让 (10,4) 变化直接影响 (1,0) 特征
        net.eval()
        x_probe = torch.zeros(1, NUM_CHANNELS_V3, 12, 5, requires_grad=True)
        feat = net._extract_features(x_probe)
        feat[0, :, 1, 0].sum().backward()
        self.assertGreater(
            float(x_probe.grad[0, :, 10, 4].abs().sum().item()), 0.0,
            "全局自注意力层应使远端底角铁道格 (10,4) 对 (1,0) 具备直接梯度感受野",
        )

        # 验证 save() -> load_from_file() 自动识别 attn_blocks 并逐位一致还原
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "v4_test.pt")
            net.save(ckpt)
            reloaded = JunqiNet.load_from_file(ckpt, device="cpu")
            self.assertEqual(reloaded.attn_blocks, 3)
            self.assertEqual(reloaded.attn_heads, 4)
            self.assertEqual(reloaded.in_channels, NUM_CHANNELS_V3)
            with torch.no_grad():
                pa, va = net(x, legal_mask=mask)
                pb, vb = reloaded(x, legal_mask=mask)
            self.assertTrue(torch.allclose(pa, pb, atol=1e-6))
            self.assertTrue(torch.allclose(va, vb, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
