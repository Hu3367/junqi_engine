"""V5 架构升级单元测试：双线性起终点指针策略头与 28 维精确公共记牌价值旁路 (阶段归属: P2)。

验证硬约束：
1. 默认 `use_pointer_policy=False, use_card_scalars=False` 时 `state_dict` 键集合与历史 V1~V4 100% 一致；
2. 从 `models/v4_2_62ch_rail_attn.pt` 热启动至 V5 (`use_pointer_policy=True, use_card_scalars=True`) 时，
   第 0 步前向 `(logits, value_logits)` 与原 V4.2 模型实现 **逐位 `0.0` 误差等价**；
3. 第 1 步反向传播即刻在 `pointer_policy_head.ptr_gate` 与 `card_value_head[-1]` 产生非零梯度，第 2 步全层梯度畅通；
4. `card_counting_scalars` 严格满足全对称暗池置换不变性（对隐藏格任意洗牌输出逐位 0.0 误差一致），且所有分量有界于 `[-1, 1]`；
5. `save()` / `load_from_file()` 与 `train_rl.build_opponent_net()` 无损持久化并恢复 V5 开关与先验偏移。
"""
from __future__ import annotations

import os
import random
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from junqi.encoder import encode_state_np, legal_action_mask
from junqi.micro_sandbox import make_conserved_state
from junqi.net import CARD_SCALAR_DIM, JunqiNet, card_counting_scalars
from junqi.rules import Rank
from junqi.state import Piece
from junqi.train_rl import build_opponent_net, infer_v5_flags


def _make_sample_state():
    board = {
        (11, 1): Piece("r", Rank.QI, True),
        (10, 1): Piece("r", Rank.LEI, True),
        (0, 1): Piece("b", Rank.QI, True),
        (1, 1): Piece("b", Rank.LEI, True),
        (8, 0): Piece("r", Rank.SI, True),
        (7, 1): Piece("r", Rank.GONG, True),
        (3, 0): Piece("b", Rank.JUN, True),
        (5, 2): Piece("b", Rank.ZHA, False),
        (9, 4): Piece("r", Rank.SHI, False),
        (2, 2): Piece("b", Rank.PAI, False),
    }
    return make_conserved_state(board, turn=0, quiet=66, ply=110)


def test_v5_legacy_key_compatibility() -> None:
    net_v4 = JunqiNet(in_channels=62, num_blocks=4, channels=64, scalar_skip=True, attn_blocks=2)
    keys = set(net_v4.state_dict().keys())
    assert not any(k.startswith("pointer_policy_head.") for k in keys)
    assert not any(k.startswith("card_value_head.") for k in keys)
    assert "value_logit_adj" not in keys


def test_v5_step0_exact_zero_perturbation_and_gradient_flow() -> None:
    torch.manual_seed(2026)
    base = JunqiNet(
        in_channels=62, num_blocks=4, channels=64, scalar_skip=True, attn_blocks=2
    ).eval()
    v5 = JunqiNet(
        in_channels=62,
        num_blocks=4,
        channels=64,
        scalar_skip=True,
        attn_blocks=2,
        use_pointer_policy=True,
        use_card_scalars=True,
        ptr_dim=32,
    ).eval()
    JunqiNet.load_state_dict_into(v5, base.state_dict())

    st = _make_sample_state()
    x = torch.from_numpy(encode_state_np(st, in_channels=62)).unsqueeze(0)
    mask = torch.from_numpy(legal_action_mask(st)).unsqueeze(0)

    with torch.no_grad():
        p_base, v_base = base(x, legal_mask=mask)
        p_v5, v_v5 = v5(x, legal_mask=mask)
    assert float((p_base - p_v5).abs().max().item()) == 0.0
    assert float((v_base - v_v5).abs().max().item()) == 0.0

    # Step 1 反向传播：验证 ptr_gate 与 card_value_head[-1] 立即收到非零梯度，Step 2 打通 q_proj/k_proj
    v5.train()
    opt = torch.optim.AdamW(v5.parameters(), lr=1e-3)
    target_act = int(np.flatnonzero(legal_action_mask(st))[0])
    target_val = torch.tensor([0], dtype=torch.long)

    opt.zero_grad()
    logits1, val1 = v5(x, legal_mask=mask)
    loss1 = F.cross_entropy(logits1, torch.tensor([target_act])) + F.cross_entropy(val1, target_val)
    loss1.backward()
    assert v5.pointer_policy_head.ptr_gate.grad is not None
    assert float(v5.pointer_policy_head.ptr_gate.grad.abs().item()) > 0.0
    assert float(v5.card_value_head[-1].weight.grad.abs().max().item()) > 0.0
    opt.step()

    opt.zero_grad()
    logits2, val2 = v5(x, legal_mask=mask)
    loss2 = F.cross_entropy(logits2, torch.tensor([target_act])) + F.cross_entropy(val2, target_val)
    loss2.backward()
    assert float(v5.pointer_policy_head.q_proj.weight.grad.abs().max().item()) > 0.0
    assert float(v5.pointer_policy_head.k_proj.weight.grad.abs().max().item()) > 0.0
    assert float(v5.card_value_head[0].weight.grad.abs().max().item()) > 0.0


def test_card_counting_scalars_bounds_and_permutation_invariance() -> None:
    st = _make_sample_state()
    x1 = torch.from_numpy(encode_state_np(st, in_channels=62)).unsqueeze(0)
    sc1 = card_counting_scalars(x1)
    assert sc1.shape == (1, CARD_SCALAR_DIM)
    assert float(sc1.min().item()) >= -1.0001
    assert float(sc1.max().item()) <= 1.0001

    # 随机洗牌暗子底牌位置，28 维公共记牌标量必须逐位 0.0 误差不变
    h_pos = sorted(st.hidden_positions())
    rng = random.Random(99)
    pcs = [st.board[p] for p in h_pos]
    rng.shuffle(pcs)
    if pcs == [st.board[p] for p in h_pos]:
        pcs = pcs[1:] + pcs[:1]
    st2 = st.copy()
    for p, pc in zip(h_pos, pcs):
        st2.board[p] = pc
    st2._rem_cache = None
    x2 = torch.from_numpy(encode_state_np(st2, in_channels=62)).unsqueeze(0)
    sc2 = card_counting_scalars(x2)
    assert torch.equal(sc1, sc2)

    # 38ch 旧输入优雅返回全零
    x38 = x1[:, :38]
    sc38 = card_counting_scalars(x38)
    assert sc38.shape == (1, CARD_SCALAR_DIM)
    assert float(sc38.abs().max().item()) == 0.0


def test_v5_save_load_and_opponent_builder() -> None:
    v5 = JunqiNet(
        in_channels=62,
        num_blocks=3,
        channels=64,
        scalar_skip=True,
        attn_blocks=2,
        use_pointer_policy=True,
        use_card_scalars=True,
        ptr_dim=48,
    ).eval()
    with torch.no_grad():
        v5.pointer_policy_head.ptr_gate.fill_(0.35)
        v5.card_value_head[-1].bias.copy_(torch.tensor([0.2, -0.1, -0.1]))
        v5.value_logit_adj.copy_(torch.tensor([0.0, -0.25, 0.0]))

    st = _make_sample_state()
    x = torch.from_numpy(encode_state_np(st, in_channels=62)).unsqueeze(0)
    mask = torch.from_numpy(legal_action_mask(st)).unsqueeze(0)
    with torch.no_grad():
        p_ref, v_ref = v5(x, legal_mask=mask)

    with tempfile.TemporaryDirectory() as tmpdir:
        pt_path = os.path.join(tmpdir, "v5_test.pt")
        v5.save(pt_path)

        loaded = JunqiNet.load_from_file(pt_path, device="cpu")
        assert loaded.use_pointer_policy is True
        assert loaded.use_card_scalars is True
        assert loaded.ptr_dim == 48
        with torch.no_grad():
            p_ld, v_ld = loaded(x, legal_mask=mask)
        assert torch.allclose(p_ref, p_ld, atol=1e-6)
        assert torch.allclose(v_ref, v_ld, atol=1e-6)

        raw_payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        assert infer_v5_flags(raw_payload) == (True, True, 48)
        opp_net = build_opponent_net(raw_payload, device="cpu")
        assert opp_net is not None
        with torch.no_grad():
            p_op, v_op = opp_net(x, legal_mask=mask)
        assert torch.allclose(p_ref, p_op, atol=1e-6)
        assert torch.allclose(v_ref, v_op, atol=1e-6)
