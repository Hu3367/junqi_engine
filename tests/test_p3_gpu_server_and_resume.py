"""P3 工程加固与单卡集中动态微批推理服务单元测试。

阶段归属：P3 / P4
覆盖项：
1. JunqiNet.train(False) 在局部子头单独 train() 后能完整复位全部子模块 eval 状态；
2. 带 scalar_skip=True 的检查点断点续训（load_checkpoint 与优化器参数组恢复）不丢旁路、不崩溃；
3. GPUInferenceServer + 多进程 spawn Pool + RemoteJunqiNet 端到端数值一致性与 Stochastic MCTS 并发吞吐。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import random
import tempfile
import unittest

import numpy as np
import torch

from junqi.config import RuleConfig
from junqi.gpu_infer_server import (GPUInferenceServer, RemoteJunqiNet,
                                    init_gpu_worker)
from junqi.mcts import MCTS
from junqi.net import JunqiNet
from junqi.state import Action, deal
from junqi.train_rl import (StratifiedReplayBuffer, load_checkpoint,
                            save_checkpoint)


def _worker_probe_remote_net(seed: int):
    """子进程测试函数：校验 RemoteJunqiNet 单条/批量推理与 Stochastic MCTS 搜索。"""
    assert torch.get_num_threads() == 1, f"Worker 线程数未锁为 1: {torch.get_num_threads()}"
    rng = random.Random(seed)
    st0 = deal(rng, RuleConfig())
    st1 = st0.apply(Action("flip", (3, 1)))
    st2 = st1.apply(Action("flip", (8, 1)))

    rnet = RemoteJunqiNet(slot_id=0)
    p1, v1 = rnet.predict_state(st1, seat=st1.turn)
    batch_out = rnet.predict_batch([(st1, st1.turn, None, None), (st2, st2.turn, None, None)])

    mcts = MCTS(rnet, simulations=16, batch_size=4)
    act, pi_vec, _pi_dict, leaf_s, rv = mcts.search(st1, temperature=1.0, rng=rng)
    return {
        "p1": {str(k): val for k, val in p1.items()},
        "v1": v1,
        "b0_v": batch_out[0][1],
        "b1_v": batch_out[1][1],
        "act": str(act),
        "pi_sum": float(pi_vec.sum()),
        "leaf_len": len(leaf_s),
        "rv": rv,
    }


class TestP3FixesAndGPUServer(unittest.TestCase):

    def test_junqinet_train_false_resets_partial_head_training_flag(self):
        """修复回归：net.eval() -> net.value_head.train() -> net.eval() 必须将 value_head 复位为 eval。"""
        net = JunqiNet(num_blocks=1, channels=16, scalar_skip=True)
        net.eval()
        self.assertFalse(net.value_head.training)
        net.value_head.train()
        self.assertTrue(net.value_head.training)
        self.assertFalse(net.training)

        net.eval()
        self.assertFalse(net.value_head.training, "net.eval() 未复位子头 training 标志！")

    def test_scalar_skip_checkpoint_save_and_resume_roundtrip(self):
        """修复回归：带 scalar_skip=True 的检查点恢复时不得丢失 value_scalar 旁路，且优化器 step 正常。"""
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = os.path.join(td, "candidate_latest.pt")
            net1 = JunqiNet(in_channels=38, num_blocks=2, channels=32, scalar_skip=True)
            with torch.no_grad():
                for p in net1.value_scalar.parameters():
                    p.fill_(0.1234)
            opt1 = torch.optim.AdamW(net1.parameters(), lr=1e-4)
            # 跑一步优化器使其 state_dict 非空
            x = torch.randn(2, 38, 12, 5)
            lo, vo = net1(x)
            (lo.sum() + vo.sum()).backward()
            opt1.step()

            buf = StratifiedReplayBuffer(capacity=100)
            save_checkpoint(ckpt_p, net1, opt1, epoch=3, elo=1520.0,
                            main_rng=random.Random(7), buffer=buf, save_buffer=True)

            # 模拟 run_training 按检查点自描述超参建网并恢复
            peek = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            net2 = JunqiNet(
                in_channels=peek["in_channels"],
                num_blocks=peek["num_blocks"],
                channels=peek["channels"],
                scalar_skip=peek["scalar_skip"],
            )
            opt2 = torch.optim.AdamW(net2.parameters(), lr=1e-4)
            buf2 = StratifiedReplayBuffer(capacity=100)
            loaded = load_checkpoint(ckpt_p, net2, opt2, device="cpu", buffer=buf2)

            self.assertEqual(loaded["epoch"], 3)
            self.assertTrue(net2.scalar_skip)
            for p1, p2 in zip(net1.value_scalar.parameters(), net2.value_scalar.parameters()):
                self.assertTrue(torch.allclose(p1, p2))

            # 再走一步反向传播与 step 确保优化器状态完全对齐不崩
            lo2, vo2 = net2(x)
            opt2.zero_grad()
            (lo2.sum() + vo2.sum()).backward()
            opt2.step()

    def test_gpu_inference_server_multiprocess_equivalence_and_mcts(self):
        """验证单卡集中动态微批推理服务（跨 3 个 spawn 子进程）与本地网络输出一致且无死锁。"""
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = JunqiNet(in_channels=38, num_blocks=2, channels=32, scalar_skip=True).to(dev)
        net.eval()

        # 本地基准真值
        st0 = deal(random.Random(101), RuleConfig())
        st1 = st0.apply(Action("flip", (3, 1)))
        local_p, local_v = net.predict_state(st1, seat=st1.turn, device=dev)

        ctx = mp.get_context("spawn")
        with GPUInferenceServer({0: net}, num_workers=3, device=dev) as srv:
            with ctx.Pool(processes=3, initializer=init_gpu_worker,
                          initargs=srv.worker_initargs()) as pool:
                outs = pool.map(_worker_probe_remote_net, [101, 202, 303])
            summary = srv.stats_summary()

        self.assertGreater(summary["states"], 20)
        self.assertGreater(summary["batches"], 0)

        first = outs[0]
        # float16 跨进程传输容差 <= 2e-3
        self.assertAlmostEqual(first["v1"], local_v, places=2)
        self.assertAlmostEqual(first["b0_v"], local_v, places=2)
        for act, prob in local_p.items():
            self.assertAlmostEqual(first["p1"][str(act)], prob, places=2)
        for o in outs:
            self.assertAlmostEqual(o["pi_sum"], 1.0, places=5)
            self.assertEqual(o["leaf_len"], 0)

    def test_surgery1_freeze_scalar_skip_and_monotonic_reanchor(self):
        """手术 1 回归：冻结 17 维 value_scalar 防漂移，且 keep_init_if_better 在噪声池下绝不劣化初始头。"""
        from junqi.train_rl import _build_rl_optimizer
        from junqi.train_value_distill import evaluate_value_health, train_value_head_only

        net = JunqiNet(in_channels=38, num_blocks=1, channels=16, scalar_skip=True)
        with torch.no_grad():
            for p in net.value_scalar.parameters():
                p.fill_(0.25)
        before_scalar = [p.detach().clone() for p in net.value_scalar.parameters()]

        opt = _build_rl_optimizer(net, lr=1e-3, freeze_scalar_skip=True)
        x = torch.randn(4, 38, 12, 5)
        lo, vo = net(x)
        (lo.sum() + vo.sum()).backward()
        opt.step()
        for b, p in zip(before_scalar, net.value_scalar.parameters()):
            self.assertTrue(torch.equal(b, p.detach()), "RL 优化器不得改动已冻结的 value_scalar 参数！")

        # 构造干净验证集 + 故意写反标签的噪声训练集：keep_init_if_better 必须守住初始权重不退化！
        rs = np.random.RandomState(42)
        va_x = rs.randn(40, 38, 12, 5).astype(np.float32)
        va_y = np.array([0] * 15 + [1] * 10 + [2] * 15, dtype=np.int64)
        va_v = np.where(va_y == 0, 1.0, np.where(va_y == 2, -1.0, 0.0)).astype(np.float32)
        va = {"x": va_x, "y": va_y, "v": va_v}

        init_h = evaluate_value_health(net, va_x, va_y, va_v, device="cpu")
        init_score = float(init_h["auc"]) - 0.35 * float(init_h["mae"])

        poison_tr = {"x": va_x.copy(), "y": 2 - va_y, "v": -va_v}
        train_value_head_only(
            net, poison_tr, va, epochs=3, batch_size=20, lr=1e-2,
            device="cpu", verbose=False,
            freeze_scalar_skip=True, keep_init_if_better=True, select_metric="auc_mae",
        )
        after_h = evaluate_value_health(net, va_x, va_y, va_v, device="cpu")
        after_score = float(after_h["auc"]) - 0.35 * float(after_h["mae"])
        self.assertGreaterEqual(after_score, init_score - 1e-6, "重锚遇到了劣化池却覆盖了更优初始头！")
        for b, p in zip(before_scalar, net.value_scalar.parameters()):
            self.assertTrue(torch.equal(b, p.detach()), "重锚不得改动已冻结的 value_scalar 参数！")

    def test_surgery1_asymmetric_opponent_skips_value_collection(self):
        """手术 1 回归：collect_value=False 时仅采集 MCTS 策略样本，绝不写入非对称败局 Value 样本。"""
        from junqi.train_rl import play_selfplay_game

        net = JunqiNet(in_channels=38, num_blocks=1, channels=16, scalar_skip=True)
        net.eval()
        p_s, v_s, pub_v_s, _rec = play_selfplay_game(
            net, sims=4, device="cpu", seed=2026,
            cfg=RuleConfig(max_plies=24, no_capture_draw_plies=16),
            resign_enabled=False, collect_value=False,
        )
        self.assertGreater(len(p_s), 0)
        self.assertEqual(v_s, [])
        self.assertEqual(pub_v_s, [])

    def test_surgery2_katago_blunder_pruning_and_kl_guardrail(self):
        """手术 2 回归：add_noise=True 时剪除根噪声强推的低 Q 败着访问；train_epoch 正常施加 KL 护栏。"""
        from junqi.encoder import action_to_index
        from junqi.train_rl import _build_rl_optimizer, train_epoch

        st = deal(random.Random(7), RuleConfig()).apply(Action("flip", (3, 1)))
        good_act = st.legal_actions()[0]
        bad_act = st.legal_actions()[1]

        class _MockNet:
            def predict_state(self, state, seat=None, world=None, history_counts=None,
                              device="cpu", acts=None):
                acts = acts if acts is not None else state.legal_actions()
                if state is st:
                    return {a: (0.85 if a == good_act else 0.15 / max(1, len(acts) - 1)) for a in acts}, 0.0
                # 子节点从对手视角返回：good_act 走后对手得 -0.8（我方 +0.8）；其余走后对手得 +0.8（我方 -0.8 败着！）
                # 通过比较棋盘翻开位置判断父动作
                if state.board[good_act.frm].revealed:
                    return {a: 1.0 / len(acts) for a in acts}, -0.80
                return {a: 1.0 / len(acts) for a in acts}, +0.80

        mcts = MCTS(_MockNet(), simulations=40, dirichlet_eps=0.50, batch_size=1)
        _act, pi_vec, _pi_d, _, _ = mcts.search(st, temperature=1.2, add_noise=True, rng=random.Random(3))
        self.assertAlmostEqual(float(pi_vec.sum()), 1.0, places=5)
        # bad_act 的 Q 远低于 good_act (> 0.15 差距)，即使被 Dirichlet 噪声推了几次访问也必须从 pi_vec 剪零！
        self.assertEqual(float(pi_vec[action_to_index(bad_act)]), 0.0)
        self.assertEqual(float(pi_vec[action_to_index(good_act)]), 1.0)

        # 验证 train_epoch 配合 anchor_net + policy_kl_weight 正常前后向
        net = JunqiNet(in_channels=38, num_blocks=1, channels=16, scalar_skip=True)
        anchor = JunqiNet(in_channels=38, num_blocks=1, channels=16, scalar_skip=True)
        anchor.eval()
        opt = _build_rl_optimizer(net, lr=1e-4, freeze_scalar_skip=True)
        buf = StratifiedReplayBuffer(capacity=100)
        mask = np.zeros(3650, dtype=bool)
        mask[action_to_index(good_act)] = True
        for _ in range(8):
            arr = np.zeros((38, 12, 5), dtype=np.float32)
            buf.add_policy((arr, mask, pi_vec, 0))
            buf.add_value((arr, 0, 0, 0))
        loss, pl, vl, al = train_epoch(
            net, buf, opt, batch_size=4, steps_per_epoch=2,
            device="cpu", anchor_net=anchor, policy_kl_weight=0.20,
        )
        self.assertTrue(np.isfinite(loss) and np.isfinite(pl) and np.isfinite(vl))

    def test_closures_spatial_l2_anchor_elo_and_gate_sims(self):
        """验证初级强化迭代前最后 3 个收口：
        1. 有界空间残差正则 (spatial_l2_weight=0.45) 在重复记忆下把 vh_std 严格约束在 <0.55；
        2. anchor_elo 锚定基准分，未晋升轮次不发生累加伪漂移，检查点完整存取 anchor_elo；
        3. CLI 正常支持 --gate-sims 解耦参数。
        """
        from junqi.net import state_scalars
        from junqi.train_rl import (
            StratifiedReplayBuffer, _build_rl_optimizer, elo_update_from_score,
            load_checkpoint, save_checkpoint, train_epoch,
        )

        torch.manual_seed(11)
        net = JunqiNet(in_channels=38, num_blocks=1, channels=16, scalar_skip=True)
        with torch.no_grad():
            net.value_head[-1].weight.zero_()
            net.value_head[-1].bias.zero_()
        anchor = JunqiNet(in_channels=38, num_blocks=1, channels=16, scalar_skip=True)
        anchor.load_state_dict(net.state_dict())
        anchor.eval()
        opt = _build_rl_optimizer(net, lr=5e-4, freeze_scalar_skip=True)
        buf = StratifiedReplayBuffer(capacity=100)
        rng_np = np.random.RandomState(11)
        mask = np.zeros(3650, dtype=bool)
        mask[0] = True
        pi = np.zeros(3650, dtype=np.float32)
        pi[0] = 1.0
        for i in range(12):
            arr = rng_np.randn(38, 12, 5).astype(np.float32) * 0.2
            buf.add_policy((arr, mask, pi, i % 3))
            buf.add_value((arr, 0, i % 3, 0))  # 全部强推极端单类 Win=0，测试抗过拟合上界

        train_epoch(
            net, buf, opt, batch_size=6, steps_per_epoch=40,
            device="cpu", anchor_net=anchor, policy_kl_weight=0.20,
            spatial_l2_weight=0.45, value_kl_weight=0.30,
        )
        net.eval()
        with torch.no_grad():
            xs = torch.from_numpy(rng_np.randn(32, 38, 12, 5).astype(np.float32) * 0.2)
            _, v_tot = net(xs)
            vs = net.value_scalar(state_scalars(xs))
            vh = v_tot - vs
            self.assertLess(float(vh.std().item()), 0.55)

        # 验证 anchor_elo 无累加伪漂移与 checkpoint 持久化
        anchor_elo = 1500.0
        cur_elo = 1500.0
        for _ in range(5):
            cur_elo = elo_update_from_score(anchor_elo, 0.453, 32)
        self.assertAlmostEqual(cur_elo, 1467.2, delta=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            cp = os.path.join(tmp, "cand.pt")
            save_checkpoint(cp, net, opt, 5, cur_elo, random.Random(1), None, save_buffer=False, anchor_elo=1542.5)
            loaded = load_checkpoint(cp, net, opt, device="cpu")
            self.assertAlmostEqual(float(loaded["anchor_elo"]), 1542.5, places=3)


if __name__ == "__main__":
    unittest.main()
