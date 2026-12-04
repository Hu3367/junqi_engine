"""V8 动态盘面边图架构（JunqiNet use_v8_arch=True）与纯强手陪练池（strong_v8_league）专项验收单测。"""
from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from junqi.config import RuleConfig
from junqi.encoder import NUM_CHANNELS_V6, encode_state_np, legal_action_mask
from junqi.micro_sandbox import make_conserved_state
from junqi.net import JunqiNet
from junqi.rules import Rank
from junqi.state import Piece, deal
from junqi.train_rl import (
    OPP_MIX_PRESETS,
    _build_rl_optimizer,
    build_opponent_net,
    infer_v8_arch,
    warmstart_candidate,
)
from junqi.v6_tactical_planes import V8_DYN_EDGE_DIM, compute_v8_dynamic_edges_torch


def test_v8_dynamic_edges_pure_public_and_exact_rules():
    cfg = RuleConfig()
    # 构造带未翻暗子与明子直瞄/空营进入的守恒局面
    st1 = make_conserved_state(
        {
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 0): Piece("r", Rank.SI, True),       # 铁道 (1,0)
            (5, 0): Piece("b", Rank.JUN, True),      # 铁道 (5,0)，无遮挡被红司令直瞄
            (2, 2): Piece("r", Rank.SHI, True),      # 邻接空营 (2,1) 与 (3,2)
            (8, 4): Piece("r", Rank.PAI, False),     # 暗子 1
            (9, 4): Piece("b", Rank.ZHA, False),     # 暗子 2
        },
        turn=0,
        seat_color={0: "r", 1: "b"},
        cfg=cfg,
    )
    # 互换两枚暗子的真实身份：纯公共特征与动态边图必须逐位零差异
    st2 = st1.copy()
    st2.board[(8, 4)], st2.board[(9, 4)] = st2.board[(9, 4)], st2.board[(8, 4)]

    x1 = encode_state_np(st1, seat=0, world=None, in_channels=NUM_CHANNELS_V6)
    x2 = encode_state_np(st2, seat=0, world=None, in_channels=NUM_CHANNELS_V6)
    assert float(np.abs(x1[35]).max()) == 0.0
    assert np.array_equal(x1, x2)

    t1 = torch.from_numpy(x1).unsqueeze(0)
    t2 = torch.from_numpy(x2).unsqueeze(0)
    e1 = compute_v8_dynamic_edges_torch(t1)
    e2 = compute_v8_dynamic_edges_torch(t2)
    assert e1.shape == (1, 60, 60, V8_DYN_EDGE_DIM)
    assert float((e1 - e2).abs().max().item()) == 0.0
    assert float(e1.min().item()) >= -1.0 - 1e-6 and float(e1.max().item()) <= 1.0 + 1e-6

    src_si = 1 * 5 + 0
    dst_jun = 5 * 5 + 0
    # 1. 无遮挡直线铁道通视边 edge_0 == 1.0，实时交战净赚边 edge_2 > 0
    assert float(e1[0, src_si, dst_jun, 0].item()) == 1.0
    assert float(e1[0, src_si, dst_jun, 2].item()) > 0.5

    # 2. 在 (3,0) 插入一枚暗子遮挡铁道后，通视边与交战边均应立刻清零
    st_blk = st1.copy()
    st_blk.board[(3, 0)] = Piece("b", Rank.LIAN, False)
    tb = torch.from_numpy(encode_state_np(st_blk, seat=0, world=None, in_channels=NUM_CHANNELS_V6)).unsqueeze(0)
    eb = compute_v8_dynamic_edges_torch(tb)
    assert float(eb[0, src_si, dst_jun, 0].item()) == 0.0
    assert float(eb[0, src_si, dst_jun, 2].item()) == 0.0

    # 3. 邻接空行营 (2,2)->(2,1) 应激活我方一步入空营边 edge_3 == +1.0
    assert float(e1[0, 2 * 5 + 2, 2 * 5 + 1, 3].item()) == 1.0


def test_v8_step0_zero_perturbation_and_step1_gradient_flow(tmp_path):
    v75_path = "models/v7_5_74ch_wdl_rl.pt"
    if not os.path.isfile(v75_path):
        pytest.skip("V7.5 baseline model not present")

    net_v75 = JunqiNet.load_from_file(v75_path, device="cpu")
    assert getattr(net_v75, "use_v8_arch", False) is False

    # 构造 V8 架构并从 V7.5 执行 Step-0 热启动
    net_v8 = JunqiNet(
        in_channels=net_v75.in_channels,
        num_blocks=len(net_v75.blocks),
        channels=net_v75.in_conv[0].out_channels,
        scalar_skip=net_v75.scalar_skip,
        attn_blocks=net_v75.attn_blocks,
        attn_heads=net_v75.attn_heads,
        use_pointer_policy=net_v75.use_pointer_policy,
        use_card_scalars=net_v75.use_card_scalars,
        ptr_dim=net_v75.ptr_dim,
        use_macro_wdl=net_v75.use_macro_wdl,
        use_v8_arch=True,
    )
    JunqiNet.load_state_dict_into(net_v8, net_v75.state_dict())
    net_v8.eval()

    rng = random.Random(202680)
    cfg = RuleConfig()
    xs, ms = [], []
    for _ in range(4):
        st = deal(rng, cfg)
        for _ in range(rng.randint(6, 20)):
            if st.is_terminal():
                break
            st = st.apply(rng.choice(st.legal_actions()))
        xs.append(encode_state_np(st, seat=st.turn, world=None, in_channels=NUM_CHANNELS_V6))
        ms.append(legal_action_mask(st))
    xb = torch.from_numpy(np.stack(xs)).float()
    mb = torch.from_numpy(np.stack(ms)).bool()

    with torch.no_grad():
        p75, v75, a75 = net_v75.forward_with_aux(xb, legal_mask=mb)
        p8, v8, a8 = net_v8.forward_with_aux(xb, legal_mask=mb)
        p75_f, v75_f = net_v75(xb, legal_mask=mb)
        p8_f, v8_f = net_v8(xb, legal_mask=mb)

    assert float((p75 - p8).abs().max().item()) < 1e-5
    assert float((v75 - v8).abs().max().item()) < 1e-5
    assert float((a75 - a8).abs().max().item()) < 1e-5
    assert float((p75_f - p8_f).abs().max().item()) < 1e-5
    assert float((v75_f - v8_f).abs().max().item()) < 1e-5

    # Step-1 反向传播：验证全部四个 V8 新增模块首步均获得非零梯度（无双重零初始化鞍点）
    net_v8.train()
    opt = _build_rl_optimizer(net_v8, lr=1e-4, weight_decay=1e-4, freeze_scalar_skip=True)
    opt.zero_grad()
    p_tr, v_tr, _ = net_v8.forward_with_aux(xb, legal_mask=mb)
    target_p = F.softmax(torch.randn_like(p_tr).masked_fill(~mb, -1e9), dim=-1)
    loss = -(target_p * F.log_softmax(p_tr, dim=-1)).sum(dim=-1).mean() + F.cross_entropy(
        v_tr, torch.tensor([0, 1, 2, 0], dtype=torch.long)
    )
    loss.backward()

    assert net_v8.v8_dyn_attn_biases[0].weight.grad is not None
    assert float(net_v8.v8_dyn_attn_biases[0].weight.grad.abs().sum().item()) > 0.0
    assert float(net_v8.v8_global_attn[0].out_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(net_v8.v8_global_attn[1].ffn_out.weight.grad.abs().sum().item()) > 0.0
    assert float(net_v8.v8_edge_policy_head.pair_mlp[-1].weight.grad.abs().sum().item()) > 0.0
    assert float(net_v8.v8_edge_policy_head.flip_mlp[-1].weight.grad.abs().sum().item()) > 0.0
    assert float(net_v8.v8_value_attn_pool.proj[-1].weight.grad.abs().sum().item()) > 0.0
    opt.step()

    # 往返落盘、自动识别、对手载入与热启动全链路一致性
    save_p = str(tmp_path / "v8_roundtrip.pt")
    net_v8.eval()
    net_v8.save(save_p)

    payload = torch.load(save_p, map_location="cpu", weights_only=False)
    assert infer_v8_arch(payload) is True
    net_loaded = JunqiNet.load_from_file(save_p, device="cpu")
    assert net_loaded.use_v8_arch is True
    opp = build_opponent_net(payload, device="cpu")
    assert opp is not None and opp.use_v8_arch is True

    base_dummy = JunqiNet()
    opt_dummy = torch.optim.AdamW(base_dummy.parameters(), lr=1e-4)
    ws_net, _ws_opt = warmstart_candidate(base_dummy, opt_dummy, save_p, device="cpu", lr=1e-4, freeze_scalar_skip=True)
    assert ws_net.use_v8_arch is True
    ws_net.eval()

    with torch.no_grad():
        po1, vo1 = net_v8(xb, legal_mask=mb)
        po2, vo2 = net_loaded(xb, legal_mask=mb)
        po3, vo3 = ws_net(xb, legal_mask=mb)
    assert float((po1 - po2).abs().max().item()) < 1e-5
    assert float((vo1 - vo2).abs().max().item()) < 1e-5
    assert float((po1 - po3).abs().max().item()) < 1e-5
    assert float((vo1 - vo3).abs().max().item()) < 1e-5


def test_strong_v8_league_preset():
    mix = OPP_MIX_PRESETS["strong_v8_league"]
    assert mix["greedy"] == 0.0
    assert mix["random"] == 0.0
    assert mix["expert"] >= 0.25
    assert abs(sum(mix.values()) - 1.0) < 1e-9
