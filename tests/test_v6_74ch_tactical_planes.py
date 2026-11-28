"""阶段 C（P2 / P3）V6 74ch 显式纯公共铁道攻防射线编码与无损热启动专项单测：
1. 纯 NumPy 单态路径 `_compute_v6_single_np` 与 PyTorch CPU/CUDA 批量路径 `compute_v6_tactical_planes_torch`
   在 100 个随机对局状态上逐位对齐（`max_abs_diff < 1e-6`），且全部值域严格落于 `[0.0, 1.0]`；
2. 零暗子身份泄漏铁律：随机洗牌场上全部未翻暗子真实底牌，`encode_state_np(..., in_channels=74)`
   全部 74 个通道逐位 `0.0` 误差恒等；
3. 铁道直线阻挡、工兵拐弯飞行阻挡、已占行营免战、空行营免危险、孤帅受困告警（`ch 72 == 1.0`）物理语义校验；
4. 从现役冠军 `models/v5_1_62ch_rl.pt` 热启动至 `JunqiNet(in_channels=74, ...)` 的 Step-0 严格零扰动等价
   （`max_policy_diff == 0.0` 且 `max_value_diff == 0.0`），以及首步反向传播 `in_conv.0.weight[:, 62:74]` 梯度畅通验证；
5. `JunqiNet._align_channels` 对输入 `62ch` 张量原位合成 `74ch` 与直接输入 `74ch` 输出逐位一致（`< 1e-6`）。
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from junqi.config import RuleConfig
from junqi.encoder import NUM_CHANNELS_V3, NUM_CHANNELS_V6, encode_state_np, legal_action_mask
from junqi.micro_sandbox import make_conserved_state
from junqi.net import JunqiNet
from junqi.rules import Rank
from junqi.state import GameState, Piece, deal
from junqi.v6_tactical_planes import compute_v6_tactical_planes_torch, upgrade_62ch_to_74ch_np


def _sample_random_states(n: int = 80, seed: int = 20261128):
    rng = random.Random(seed)
    cfg = RuleConfig()
    out = []
    while len(out) < n:
        st = deal(rng, cfg)
        steps = rng.randint(2, 110)
        for _ in range(steps):
            if st.is_terminal():
                break
            st = st.apply(rng.choice(st.legal_actions()))
        if not st.is_terminal() and st.my_color() is not None:
            out.append(st)
    return out


def test_74ch_numpy_torch_parity_and_zero_dark_leakage() -> None:
    states = _sample_random_states(80, seed=202660)
    arrs_74 = np.stack([encode_state_np(st, seat=st.turn, world=None, in_channels=NUM_CHANNELS_V6) for st in states])
    arrs_62 = np.stack([encode_state_np(st, seat=st.turn, world=None, in_channels=NUM_CHANNELS_V3) for st in states])

    assert arrs_74.shape == (80, 74, 12, 5)
    assert float(np.abs(arrs_74[:, 35]).max()) == 0.0
    assert float(arrs_74[:, 62:74].min()) >= 0.0
    assert float(arrs_74[:, 62:74].max()) <= 1.0 + 1e-6
    assert np.array_equal(arrs_74[:, :62], arrs_62)

    t_ext = compute_v6_tactical_planes_torch(torch.from_numpy(arrs_62)).numpy()
    max_diff = float(np.abs(arrs_74[:, 62:74] - t_ext).max())
    assert max_diff < 1e-6, f"NumPy vs Torch 74ch mismatch: {max_diff}"

    up_74 = upgrade_62ch_to_74ch_np(arrs_62, device="cpu")
    assert float(np.abs(arrs_74 - up_74).max()) < 1e-6

    # 零暗子泄漏：洗牌未翻暗子底牌，74ch 全部平面 0.0 误差不变
    rng = random.Random(99)
    for st in states[:25]:
        hid_pos = [p for p, pc in st.board.items() if not pc.revealed]
        if len(hid_pos) < 2:
            continue
        base_74 = encode_state_np(st, seat=st.turn, world=None, in_channels=NUM_CHANNELS_V6)
        hid_pcs = [st.board[p] for p in hid_pos]
        rng.shuffle(hid_pcs)
        perm_b = dict(st.board)
        for p, pc in zip(hid_pos, hid_pcs):
            perm_b[p] = pc
        st_perm = GameState(
            board=perm_b, dead=list(st.dead), seat_color=dict(st.seat_color),
            turn=st.turn, first_flip_done=st.first_flip_done,
            ply=st.ply, quiet=st.quiet, cfg=st.cfg,
        )
        perm_74 = encode_state_np(st_perm, seat=st.turn, world=None, in_channels=NUM_CHANNELS_V6)
        assert np.array_equal(base_74, perm_74), "74ch 编码发生暗子身份泄漏！"


def test_74ch_railway_blocker_camp_immunity_and_pin_semantics() -> None:
    # 构造精确战术验证盘面：
    # - 蓝司令在 (1,0) 铁道，直瞄纵线 (2,0)..(10,0)，但在 (5,0) 放一枚暗子阻挡 -> (4,0) 受威胁，(6,0) 被挡清零！
    # - 红工兵在 (10,4) 铁道，拐弯经 (10,3)->(10,2)->(10,1) 可挖蓝地雷 (10,0)！
    # - 红师长驻营 (7,1) 绝对免战 -> ch67 悬子告警必为 0.0！
    # - 蓝排长在 (0,0) 角格被己方 (0,1) 军旗与 (1,0) 蓝司令封死 0 逃路 -> ch72 受困告警 == 1.0！
    board = {
        (11, 1): Piece("r", Rank.QI, True),
        (0, 1): Piece("b", Rank.QI, True),
        (1, 0): Piece("b", Rank.SI, True),
        (5, 0): Piece("r", Rank.PAI, False),   # 暗子阻挡左翼纵铁道！
        (10, 4): Piece("r", Rank.GONG, True),
        (10, 0): Piece("b", Rank.LEI, True),
        (7, 1): Piece("r", Rank.SHI, True),    # 已占行营
        (6, 1): Piece("b", Rank.ZHA, True),    # 紧贴红师长行营但无法攻入行营
        (0, 0): Piece("b", Rank.PAI, True),    # 被 (0,1) 己旗 + (1,0) 己司令堵死 0 出路！
    }
    st = make_conserved_state(board, turn=0, seat_color={0: "r", 1: "b"})
    t74 = encode_state_np(st, seat=0, world=None, in_channels=NUM_CHANNELS_V6)

    # 1. 铁道直线射线阻挡：(4,0) 受蓝司令 1.0 威胁且为送子禁区；(5,0) 后方的 (8,0) 蓝司令直瞄被截断为 0.0（(6,0) 仅受旁格 (6,1) 蓝炸弹 0.92 威胁而非司令 1.0）
    assert t74[63, 4, 0] == 1.0 and t74[68, 4, 0] == 1.0
    assert abs(float(t74[63, 6, 0]) - 0.92) < 1e-6
    assert t74[63, 8, 0] == 0.0

    # 2. 红工兵跨底横铁道拐弯直挖 (10,0) 蓝地雷：ch64 工兵可达 0.5，ch66 净赚排雷 > 0.85
    assert t74[64, 10, 0] >= 0.5
    assert t74[66, 10, 0] >= 0.85

    # 3. 驻营红师长 (7,1) 绝对免战（即使紧贴蓝炸弹 (6,1)）：ch63==0, ch65==0, ch67==0
    assert t74[63, 7, 1] == 0.0
    assert t74[65, 7, 1] == 0.0
    assert t74[67, 7, 1] == 0.0
    # 空行营 (8,2) 即使在火力旁也绝非送子禁区：ch68 == 0.0
    assert t74[68, 8, 2] == 0.0

    # 4. 角格 (0,0) 蓝排长 0 安全去向 -> ch72 受困告警满格 1.0
    assert abs(float(t74[72, 0, 0]) - 1.0) < 1e-6


def test_v6_74ch_step0_zero_perturbation_warmstart_and_grad_flow() -> None:
    base_path = "models/v5_1_62ch_rl.pt"
    assert os.path.isfile(base_path)
    v5_net = JunqiNet.load_from_file(base_path, device="cpu")
    v5_net.eval()

    v6_net = JunqiNet(
        in_channels=NUM_CHANNELS_V6,
        num_blocks=len(v5_net.blocks),
        channels=v5_net.in_conv[0].out_channels,
        scalar_skip=v5_net.scalar_skip,
        attn_blocks=v5_net.attn_blocks,
        attn_heads=v5_net.attn_heads,
        use_pointer_policy=v5_net.use_pointer_policy,
        use_card_scalars=v5_net.use_card_scalars,
        ptr_dim=v5_net.ptr_dim,
    )
    JunqiNet.load_state_dict_into(v6_net, v5_net.state_dict())
    v6_net.eval()

    states = _sample_random_states(12, seed=202674)
    x62 = torch.from_numpy(np.stack([encode_state_np(s, seat=s.turn, world=None, in_channels=62) for s in states]))
    x74 = torch.from_numpy(np.stack([encode_state_np(s, seat=s.turn, world=None, in_channels=74) for s in states]))
    masks = torch.from_numpy(np.stack([legal_action_mask(s) for s in states]))

    with torch.no_grad():
        p5, v5 = v5_net(x62, legal_mask=masks)
        p6, v6 = v6_net(x74, legal_mask=masks)
        p6_from_62, v6_from_62 = v6_net(x62, legal_mask=masks)

    assert float((p5 - p6).abs().max().item()) == 0.0, "V6 Step-0 Policy 未严格归零！"
    assert float((v5 - v6).abs().max().item()) == 0.0, "V6 Step-0 Value 未严格归零！"
    assert float((p6 - p6_from_62).abs().max().item()) < 1e-6
    assert float((v6 - v6_from_62).abs().max().item()) < 1e-6

    # 验证首步梯度即可流入新增的 12 个战术输入通道卷积核 in_conv.0.weight[:, 62:74]
    v6_net.train()
    lg, vl = v6_net(x74, legal_mask=masks)
    loss = F.log_softmax(lg, dim=-1)[:, 0].sum() + vl.sum()
    loss.backward()
    new_ch_grad = v6_net.in_conv[0].weight.grad[:, 62:74]
    assert new_ch_grad is not None and float(new_ch_grad.abs().max().item()) > 0.0
