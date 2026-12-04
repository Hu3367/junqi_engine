"""双头策略-价值深度神经网络（Policy-Value ResNet）。

输入: 棋盘多通道张量 [Batch, 31, 12, 5]
输出:
  - Policy Logits: [Batch, 3650] 动作分布
  - Value: [Batch, 1] 局面胜率估值 (-1.0 ~ +1.0)
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import (ACTION_SPACE_SIZE, NUM_CHANNELS, action_to_index,
                    encode_state, encode_state_np, legal_action_mask)
from .rules import COLS, NEIGHBORS, PLAY_POSITIONS, ROWS, is_rail
from .state import Action, GameState, _engineer_flights, _rail_slides


def _mask_from_actions(acts) -> "np.ndarray":
    """由已算出的合法动作列表直接生成掩码，省掉一次 legal_actions() 遍历。"""
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
    for a in acts:
        mask[action_to_index(a)] = True
    return mask


_RAIL_TOPOLOGY_CACHE: Optional[torch.Tensor] = None
RAIL_TOPO_DIM = 5


def build_rail_topology_tensor() -> torch.Tensor:
    """构建 100% 纯静态公共棋盘几何拓扑偏置张量 `[60, 60, 5]`（零私有信息，严格镜像对称）。

    5 个几何特征维度（对任意格对 `i=(ri,ci)` 与 `j=(rj,cj)`）：
      0. `self_cell`: `i == j` 自身格指示；
      1. `road_adj`: 公路一步 / 行营斜道邻接（遵守前线山界隔断 `CROSS_BLOCKED`）；
      2. `straight_rail`: 非工兵直线铁道直通域（空盘 `_rail_slides` 可达，`i != j`）；
      3. `sapper_rail_net`: 工兵全铁道拐弯连通网（空盘 `_engineer_flights` 可达，`i != j`）；
      4. `norm_manhattan`: 归一化曼哈顿距离 `(|ri - rj| + |ci - cj|) / 15.0`。
    """
    global _RAIL_TOPOLOGY_CACHE
    if _RAIL_TOPOLOGY_CACHE is not None:
        return _RAIL_TOPOLOGY_CACHE

    n_cells = ROWS * COLS
    topo = np.zeros((n_cells, n_cells, RAIL_TOPO_DIM), dtype=np.float32)
    empty_board: dict = {}
    always_ok = lambda *_: True
    straight_map = {
        (r, c): _rail_slides(empty_board, (r, c), always_ok)
        for r in range(ROWS) for c in range(COLS) if is_rail((r, c))
    }
    sapper_map = {
        (r, c): _engineer_flights(empty_board, (r, c), always_ok, can_fly_over_pieces=False)
        for r in range(ROWS) for c in range(COLS) if is_rail((r, c))
    }

    for i in range(n_cells):
        ri, ci = divmod(i, COLS)
        pi = (ri, ci)
        nb_set = set(NEIGHBORS[pi])
        st_set = straight_map.get(pi, set())
        sp_set = sapper_map.get(pi, set())
        topo[i, i, 0] = 1.0
        for j in range(n_cells):
            rj, cj = divmod(j, COLS)
            pj = (rj, cj)
            if pj in nb_set:
                topo[i, j, 1] = 1.0
            if i != j and pj in st_set:
                topo[i, j, 2] = 1.0
            if i != j and pj in sp_set:
                topo[i, j, 3] = 1.0
            topo[i, j, 4] = float(abs(ri - rj) + abs(ci - cj)) / 15.0

    _RAIL_TOPOLOGY_CACHE = torch.from_numpy(topo)
    return _RAIL_TOPOLOGY_CACHE


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class RailGlobalAttentionBlock(nn.Module):
    """V4 棋盘 60 格全局铁路拓扑自注意力块（Pre-LN + 5维静态几何注意力偏置 + 零初始化残差投影）。

    设计要点：
      1. 军棋盘面仅 `12×5 = 60` 格，60-token 多头自注意力单块计算量（~8.8M MACs）不足单个
         `3×3` 残差块的一半，却能一跳耦合跨半场长铁道偷旗、炸弹破雷开路与双翼联防；
      2. 使用 `LayerNorm` 替代 `BatchNorm`，彻底消除单样本 MCTS 推理与小批微调时的统计漂移；
      3. `out_proj` 与 `ffn_out` 采用零初始化（ControlNet / LoRA B=0 同构策略）：从 V3.2 热启动时
         第 0 步前向与原 V3.2 网络逐位零误差等价，同时反向传播首步即可向 128 维全通道注入梯度。
    """

    def __init__(self, channels: int = 128, num_heads: int = 4, ffn_mult: int = 2,
                 dyn_edge_dim: int = 0):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) 必须能被 num_heads ({num_heads}) 整除")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.dyn_edge_dim = max(0, int(dyn_edge_dim))

        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels, bias=False)
        self.topo_bias = nn.Linear(RAIL_TOPO_DIM, num_heads, bias=True)
        if self.dyn_edge_dim > 0:
            self.dyn_edge_bias = nn.Linear(self.dyn_edge_dim, num_heads, bias=False)
            nn.init.zeros_(self.dyn_edge_bias.weight)
        else:
            self.dyn_edge_bias = None
        self.out_proj = nn.Linear(channels, channels, bias=True)

        hidden_dim = channels * ffn_mult
        self.norm2 = nn.LayerNorm(channels)
        self.ffn_in = nn.Linear(channels, hidden_dim, bias=True)
        self.ffn_out = nn.Linear(hidden_dim, channels, bias=True)

        self.register_buffer("topo_feats", build_rail_topology_tensor().clone(), persistent=False)

        # 零初始化残差输出投影：保证热启动初始步严格恒等映射，且首步全通道梯度即刻畅通
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.ffn_out.weight)
        nn.init.zeros_(self.ffn_out.bias)

    def forward(self, x: torch.Tensor,
                dyn_edges: Optional[torch.Tensor] = None,
                extra_edge_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        tokens = x.flatten(2).transpose(1, 2)  # [B, 60, C]

        normed = self.norm1(tokens)
        qkv = self.qkv(normed).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, 60, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if n == self.topo_feats.shape[0]:
            geo_bias = self.topo_bias(self.topo_feats).permute(2, 0, 1).unsqueeze(0)
            attn_logits = attn_logits + geo_bias
        if dyn_edges is not None and self.dyn_edge_bias is not None:
            attn_logits = attn_logits + self.dyn_edge_bias(dyn_edges).permute(0, 3, 1, 2)
        if extra_edge_bias is not None:
            attn_logits = attn_logits + extra_edge_bias
        attn = F.softmax(attn_logits, dim=-1)

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        tokens = tokens + self.out_proj(ctx)
        tokens = tokens + self.ffn_out(F.gelu(self.ffn_in(self.norm2(tokens))))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


SCALAR_DIM = 17

# 固定标准化常数（在 `datasets/p1_v5/train` 的有标签样本上统计，2026-09-18）。
# 为什么必须固定而不用 BatchNorm/在线统计：① 保持推理确定性与可移植（不看批次）；
# ② 这些量纲差 4 个数量级（ply 0~1000 vs md ±1），不标准化时小 MLP 根本训不动
#    —— 实测未标准化时 20 epoch 交叉熵只从 1.00 降到 0.91（≈先验水平）。
SCALAR_MEAN = (-0.001571, 0.057781, 0.006876, 0.060693, 0.061274, 20.409000,
               76.103638, 0.881013, 0.095524, 8.801939, 8.853796, 20.409000,
               0.781660, 0.783862, -0.000600, -0.000690, 0.031669)
SCALAR_STD = (0.082905, 0.059478, 0.012969, 0.134383, 0.135809, 15.611061,
              56.230412, 0.917607, 0.111654, 4.060120, 4.049170, 15.611061,
              0.232143, 0.231689, 0.022540, 0.068228, 0.057498)


def state_scalars(x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """从状态张量抽出 **17 维固定标量特征**（非学习参数，全部是公共信息）。

    与 `scratch/p3_value_ceiling_probe.py` 的 LR 特征**逐位同源**（同一组量：
    子力差及其绝对值/平方、双方死区完备度、暗子数、步数、阶段、无吃子倒计时、
    双方明子数、暗子格数、双方工兵/地雷完备度，以及 3 个交互项）；
    `normalize=True` 时按上方固定常数标准化（推荐，见常数处说明）。

    ⚠️ 曾经把 `hidden/ply/phase` **二次归一化**（除以 50/1000/2），导致与探针特征
    最大差 62.9 —— 等于换了一组特征，LR 上限那一证据就不再适用。现已对齐。
    """
    n, c, h, w = x.shape
    z = torch.zeros((n, h, w), dtype=x.dtype, device=x.device)

    def plane(i: int) -> torch.Tensor:
        return x[:, i] if i < c else z

    def block(lo: int, hi: int) -> torch.Tensor:
        return x[:, lo:hi] if hi <= c else z.unsqueeze(1).expand(n, hi - lo, h, w)

    md = plane(25).mean(dim=(1, 2))                      # 子力差（行动方视角）
    hidden = plane(33).mean(dim=(1, 2)) * 50.0           # 暗子数（计数，0~50）
    ply = plane(32).mean(dim=(1, 2)) * 1000.0            # 步数（计数）
    phase = plane(34).mean(dim=(1, 2)) * 2.0             # 0/1/2
    my_rev = block(0, 12).sum(dim=(1, 2, 3))             # 己方明子数
    opp_rev = block(12, 24).sum(dim=(1, 2, 3))           # 对方明子数
    feats = [
        md, md.abs(), md * md,
        plane(26).mean(dim=(1, 2)),                      # 己方死区完备度
        plane(27).mean(dim=(1, 2)),                      # 对方死区完备度
        hidden, ply, phase,
        plane(31).mean(dim=(1, 2)),                      # 无吃子倒计时
        my_rev, opp_rev,
        plane(24).sum(dim=(1, 2)),                       # 暗子格数
        x[:, 30, 0:6].mean(dim=(1, 2)) if c > 30 else z.mean(dim=(1, 2)),
        x[:, 30, 6:12].mean(dim=(1, 2)) if c > 30 else z.mean(dim=(1, 2)),
        md * hidden / 50.0, md * phase / 2.0,
        md.abs() * (phase >= 2.0).to(md.dtype),          # 残局交互项
    ]
    out = torch.stack(feats, dim=1)
    if not normalize:
        return out
    mu = out.new_tensor(SCALAR_MEAN)
    sd = out.new_tensor(SCALAR_STD)
    return (out - mu) / sd


CARD_SCALAR_DIM = 28
_COMP_COUNTS = (1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 2.0, 3.0, 1.0)
_CARD_DIFF_IDXS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10)


def card_counting_scalars(x: torch.Tensor) -> torch.Tensor:
    """V5 精确公共记牌与限步耦合标量特征提取器 (`[B, 28]`，纯公共信息，零暗子泄漏)。

    直接从 62ch 输入张量的明子平面 (`ch0..23`) 与未翻暗子剩余比平面 (`ch38..61`)
    精确还原双方全兵种存活比例 (`alive = revealed + unflipped`)、司令制空权/无敌态、
    挖雷拔旗解锁条件、暗池敌我归属偏度与 70 步限步二次危险度。
    所有分量严格有界于 `[-1.0, 1.0]`，批次大小无关（单样本 MCTS 零统计漂移）。
    """
    b, c, _h, _w = x.shape
    if c < 62:
        return torch.zeros((b, CARD_SCALAR_DIM), dtype=x.dtype, device=x.device)

    comp = x.new_tensor(_COMP_COUNTS).unsqueeze(0)  # [1, 12]
    my_rev_ratio = x[:, 0:12].sum(dim=(-2, -1)) / comp
    opp_rev_ratio = x[:, 12:24].sum(dim=(-2, -1)) / comp

    # 世界模式下 ch35 == 1.0 时暗子已并入明子通道，ch38..61 为 0.0，公式同样精确成立
    my_hid_ratio = x[:, 38:50, 0, 0]
    opp_hid_ratio = x[:, 50:62, 0, 0]

    my_alive = (my_rev_ratio + my_hid_ratio).clamp(0.0, 1.0)
    opp_alive = (opp_rev_ratio + opp_hid_ratio).clamp(0.0, 1.0)

    # 1. 10 维主力/特种兵存活净优差 [-1, 1]: SI, JUN, SHI, LV, TUAN, YING, LIAN, GONG, ZHA, LEI
    diff_10 = my_alive[:, _CARD_DIFF_IDXS] - opp_alive[:, _CARD_DIFF_IDXS]

    # 2. 6 维核心决胜兵种绝对存活率 [0, 1]: 双方 SI, GONG, ZHA
    my_si, opp_si = my_alive[:, 0], opp_alive[:, 0]
    my_gong, opp_gong = my_alive[:, 8], opp_alive[:, 8]
    my_zha, opp_zha = my_alive[:, 9], opp_alive[:, 9]

    # 3. 4 维制空权与无敌司令非线性交互 [0, 1]（对齐 NNUE v2 核心高阶信号）
    my_uncontested_si = my_si * (1.0 - opp_si)
    opp_uncontested_si = opp_si * (1.0 - my_si)
    my_invincible_si = my_uncontested_si * (1.0 - opp_zha)
    opp_invincible_si = opp_uncontested_si * (1.0 - my_zha)

    # 4. 4 维拔旗解锁门控与暗子池归属/核雷浓度 [-1, 1]
    opp_mines_cleared = (opp_alive[:, 10] < 0.05).to(x.dtype) * (my_gong > 0.05).to(x.dtype)
    my_mines_cleared = (my_alive[:, 10] < 0.05).to(x.dtype) * (opp_gong > 0.05).to(x.dtype)
    my_hid_cnt = (my_hid_ratio * comp).sum(dim=1)
    opp_hid_cnt = (opp_hid_ratio * comp).sum(dim=1)
    tot_hid = my_hid_cnt + opp_hid_cnt + 1.0
    hid_owner_skew = (my_hid_cnt - opp_hid_cnt) / tot_hid
    opp_hid_nuke_density = ((opp_hid_ratio[:, 9] * 2.0 + opp_hid_ratio[:, 0]) / tot_hid).clamp(0.0, 1.0)

    # 5. 4 维行营净占领与 70 步限步二次紧迫交互 [-1, 1]
    camp_mask = (x[:, 29] > 0.75).to(x.dtype)
    camp_diff = (((x[:, 0:12].sum(dim=1) - x[:, 12:24].sum(dim=1)) * camp_mask).sum(dim=(-2, -1)) / 5.0).clamp(-1.0, 1.0)
    q_lin = x[:, 31, 0, 0].clamp(0.0, 1.0)
    q_quad = ((q_lin - 0.55).clamp(min=0.0) / 0.45) ** 2
    q_x_adv = q_quad * x[:, 25, 0, 0].clamp(-1.0, 1.0)

    extra_18 = torch.stack([
        my_si, opp_si, my_gong, opp_gong, my_zha, opp_zha,
        my_uncontested_si, opp_uncontested_si, my_invincible_si, opp_invincible_si,
        opp_mines_cleared, my_mines_cleared, hid_owner_skew, opp_hid_nuke_density,
        camp_diff, q_lin, q_quad, q_x_adv,
    ], dim=1)
    return torch.cat([diff_10, extra_18], dim=1)


MACRO_SCALAR_DIM = 20


def macro_wdl_scalars(x: torch.Tensor) -> torch.Tensor:
    """V7 宏观战略与胜和相变标量提取器 (`[B, 20]`，100% 纯公共信息，零暗子泄漏)。

    专门编码线性子力分无法区分的四类全局胜/和/负（WDL）相变信号：
      1. 强攻雷阵唯一工兵死锁（如无工兵对敌残存地雷 -> 胜率塌缩为铁桶和棋）；
      2. 劣势驻营高阶子对敌有限炸弹的守和护盾（如双师驻营对单炸弹 -> 和率跃升）；
      3. 开局空营争夺密度与己方行营饱和度（驱动开局弃边角小子抢翻占营、满营跨界拓荒）；
      4. 明炸弹对敌主帅群的威慑杠杆与 70 步限步衰减。
    """
    b, c, _h, _w = x.shape
    if c < 62:
        return torch.zeros((b, MACRO_SCALAR_DIM), dtype=x.dtype, device=x.device)

    comp = x.new_tensor(_COMP_COUNTS).unsqueeze(0)
    my_rev_ratio = x[:, 0:12].sum(dim=(-2, -1)) / comp
    opp_rev_ratio = x[:, 12:24].sum(dim=(-2, -1)) / comp
    my_hid_ratio = x[:, 38:50, 0, 0]
    opp_hid_ratio = x[:, 50:62, 0, 0]
    my_alive = (my_rev_ratio + my_hid_ratio).clamp(0.0, 1.0)
    opp_alive = (opp_rev_ratio + opp_hid_ratio).clamp(0.0, 1.0)

    md = x[:, 25, 0, 0].clamp(-1.0, 1.0)
    q_lin = x[:, 31, 0, 0].clamp(0.0, 1.0)
    hid_frac = x[:, 33, 0, 0].clamp(0.0, 1.0)
    camp_mask = (x[:, 29] > 0.75).to(x.dtype)

    my_gong, opp_gong = my_alive[:, 8], opp_alive[:, 8]
    my_lei, opp_lei = my_alive[:, 10], opp_alive[:, 10]
    my_zha, opp_zha = my_alive[:, 9], opp_alive[:, 9]

    # 1. 强攻雷阵与唯一工兵相变
    my_no_sap_vs_mines = (my_gong < 0.05).to(x.dtype) * (opp_lei > 0.05).to(x.dtype)
    opp_no_sap_vs_mines = (opp_gong < 0.05).to(x.dtype) * (my_lei > 0.05).to(x.dtype)
    my_sole_sap = ((my_gong >= 0.05) & (my_gong <= 0.36)).to(x.dtype) * (opp_lei > 0.05).to(x.dtype)
    opp_sole_sap = ((opp_gong >= 0.05) & (opp_gong <= 0.36)).to(x.dtype) * (my_lei > 0.05).to(x.dtype)
    my_sole_sap_adv = my_sole_sap * md.clamp(min=0.0)
    opp_sole_sap_def = opp_sole_sap * (-md).clamp(min=0.0)

    # 2. 行营占领饱和度与劣势双营抗炸守和护盾
    my_camp_cnt = (x[:, 0:10].sum(dim=1) * camp_mask).sum(dim=(-2, -1))
    opp_camp_cnt = (x[:, 12:22].sum(dim=1) * camp_mask).sum(dim=(-2, -1))
    my_camp_occ = (my_camp_cnt / 5.0).clamp(0.0, 1.0)
    opp_camp_occ = (opp_camp_cnt / 5.0).clamp(0.0, 1.0)
    empty_camp_ratio = (1.0 - (my_camp_cnt + opp_camp_cnt) / 10.0).clamp(0.0, 1.0)

    my_high_camp = (x[:, 0:4].sum(dim=1) * camp_mask).sum(dim=(-2, -1))
    opp_high_camp = (x[:, 12:16].sum(dim=1) * camp_mask).sum(dim=(-2, -1))
    my_high_shield = ((my_high_camp - opp_zha * 2.0) / 3.0).clamp(-1.0, 1.0)
    opp_high_shield = ((opp_high_camp - my_zha * 2.0) / 3.0).clamp(-1.0, 1.0)
    my_draw_fort = (my_camp_cnt >= 1.9).to(x.dtype) * (opp_zha <= 0.52).to(x.dtype) * (-md).clamp(0.0, 1.0)
    opp_draw_fort = (opp_camp_cnt >= 1.9).to(x.dtype) * (my_zha <= 0.52).to(x.dtype) * md.clamp(0.0, 1.0)

    # 3. 满营跨界拓荒与开局抢营节奏
    my_camp_sat = ((my_camp_cnt - 3.0) / 2.0).clamp(0.0, 1.0)
    open_flip_race = (hid_frac > 0.44).to(x.dtype) * empty_camp_ratio

    # 4. 明炸弹威慑杠杆与工兵走廊/限步交互
    my_rev_zha = (x[:, 9].sum(dim=(-2, -1)) / 2.0).clamp(0.0, 1.0)
    opp_rev_zha = (x[:, 21].sum(dim=(-2, -1)) / 2.0).clamp(0.0, 1.0)
    opp_brass_mass = ((opp_alive[:, 0] + opp_alive[:, 1] + opp_alive[:, 2] * 2.0) / 4.0).clamp(0.0, 1.0)
    my_brass_mass = ((my_alive[:, 0] + my_alive[:, 1] + my_alive[:, 2] * 2.0) / 4.0).clamp(0.0, 1.0)
    my_zha_lev = my_rev_zha * opp_brass_mass
    opp_zha_lev = opp_rev_zha * my_brass_mass

    if c >= 74:
        my_sap_corr = x[:, 70].mean(dim=(-2, -1)).clamp(0.0, 1.0)
        opp_sap_corr = x[:, 71].mean(dim=(-2, -1)).clamp(0.0, 1.0)
    else:
        my_sap_corr = torch.zeros(b, dtype=x.dtype, device=x.device)
        opp_sap_corr = torch.zeros(b, dtype=x.dtype, device=x.device)

    stalled_adv = md * q_lin

    return torch.stack([
        my_no_sap_vs_mines, opp_no_sap_vs_mines,
        my_sole_sap, opp_sole_sap,
        my_sole_sap_adv, opp_sole_sap_def,
        my_camp_occ, opp_camp_occ, empty_camp_ratio,
        my_high_shield, opp_high_shield,
        my_draw_fort, opp_draw_fort,
        my_camp_sat, open_flip_race,
        my_zha_lev, opp_zha_lev,
        my_sap_corr, opp_sap_corr,
        stalled_adv,
    ], dim=1)


class BilinearPointerPolicyHead(nn.Module):
    """V5 关系型双线性起终点指针策略头 (`~21K` 参数解耦替代坐标死记硬背)。

    将 `60` 个格点 Token 分别映射为起点 Query `Q_frm`、终点 Key `K_to` 与翻牌分，
    融合 5 维静态铁道/公路几何连通偏置，直接跨全盘共享战术关系规律。
    通过零初始化门控标量 `ptr_gate = 0` 实现从 V4.x 热启动时第 0 步严格零扰动等价，
    且第 1 步反向传播即刻产生非零门控梯度并打通全链路。
    """

    def __init__(self, channels: int = 128, d_ptr: int = 64):
        super().__init__()
        self.channels = int(channels)
        self.d_ptr = int(d_ptr)
        self.scale = self.d_ptr ** -0.5

        self.norm = nn.LayerNorm(self.channels)
        self.q_proj = nn.Linear(self.channels, self.d_ptr, bias=True)
        self.k_proj = nn.Linear(self.channels, self.d_ptr, bias=True)
        self.flip_mlp = nn.Sequential(
            nn.Linear(self.channels, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.topo_proj = nn.Linear(RAIL_TOPO_DIM, 1, bias=False)
        self.ptr_gate = nn.Parameter(torch.zeros(1))

        play_flat = torch.tensor([r * COLS + c for r, c in PLAY_POSITIONS], dtype=torch.long)
        self.register_buffer("play_flat_idx", play_flat, persistent=False)
        self.register_buffer("topo_feats", build_rail_topology_tensor().clone(), persistent=False)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, _c, h, w = feat.shape
        n = h * w
        tokens = self.norm(feat.flatten(2).transpose(1, 2))  # [B, 60, C]

        flip_all = self.flip_mlp(tokens).squeeze(-1)         # [B, 60]
        flip_logits = flip_all.index_select(1, self.play_flat_idx)  # [B, 50]

        q = self.q_proj(tokens)                              # [B, 60, d_ptr]
        k = self.k_proj(tokens)                              # [B, 60, d_ptr]
        pair_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if n == self.topo_feats.shape[0]:
            geo_bias = self.topo_proj(self.topo_feats).squeeze(-1).unsqueeze(0)
            pair_logits = pair_logits + geo_bias
        move_logits = pair_logits.reshape(b, n * n)          # [B, 3600]

        raw = torch.cat([flip_logits, move_logits], dim=1)   # [B, 3650]
        return self.ptr_gate * raw


class V8EdgePolicyRefiner(nn.Module):
    """V8 动态边图条件策略精修头（零暗子泄漏、Step-0 严格零扰动等价）。

    将 `[B, 60, 60, 5 + 4]`（静态铁道拓扑 + 实时无阻断铁道/工兵/交战/空营边图）与起终点
    低秩双线性语义交互融合，直接为 `(from, to)` 走子与 `50` 格翻棋提供实时盘面关系残差。
    仅在末层输出投影采用零初始化（杜绝双重零初始化鞍点），第 0 步输出严格恒为 `0.0`，
    第 1 步反向传播即刻全链路梯度畅通。
    """

    def __init__(self, channels: int = 128, dyn_edge_dim: int = 4, d_edge: int = 24):
        super().__init__()
        self.channels = int(channels)
        self.dyn_edge_dim = int(dyn_edge_dim)
        self.d_edge = int(d_edge)
        self.scale = self.d_edge ** -0.5

        self.norm = nn.LayerNorm(self.channels)
        self.q_edge = nn.Linear(self.channels, self.d_edge, bias=True)
        self.k_edge = nn.Linear(self.channels, self.d_edge, bias=True)
        self.pair_mlp = nn.Sequential(
            nn.Linear(RAIL_TOPO_DIM + self.dyn_edge_dim + 1, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        self.flip_mlp = nn.Sequential(
            nn.Linear(self.channels, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )
        nn.init.zeros_(self.pair_mlp[-1].weight)
        nn.init.zeros_(self.pair_mlp[-1].bias)
        nn.init.zeros_(self.flip_mlp[-1].weight)
        nn.init.zeros_(self.flip_mlp[-1].bias)

        play_flat = torch.tensor([r * COLS + c for r, c in PLAY_POSITIONS], dtype=torch.long)
        self.register_buffer("play_flat_idx", play_flat, persistent=False)
        self.register_buffer("topo_feats", build_rail_topology_tensor().clone(), persistent=False)

    def forward(self, feat: torch.Tensor, dyn_edges: torch.Tensor) -> torch.Tensor:
        b, _c, h, w = feat.shape
        n = h * w
        tokens = self.norm(feat.flatten(2).transpose(1, 2))            # [B, 60, C]
        flip_logits = self.flip_mlp(tokens).squeeze(-1).index_select(1, self.play_flat_idx)  # [B, 50]

        q = self.q_edge(tokens)                                        # [B, 60, d_edge]
        k = self.k_edge(tokens)                                        # [B, 60, d_edge]
        bilin = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).unsqueeze(-1)  # [B, 60, 60, 1]
        topo_b = self.topo_feats.unsqueeze(0).expand(b, -1, -1, -1)    # [B, 60, 60, 5]
        edge_in = torch.cat([topo_b, dyn_edges, bilin], dim=-1)        # [B, 60, 60, 10]
        move_logits = self.pair_mlp(edge_in).squeeze(-1).reshape(b, n * n)  # [B, 3600]
        return torch.cat([flip_logits, move_logits], dim=1)            # [B, 3650]


class V8ValueAttnPool(nn.Module):
    """V8 四头注意力全局盘面池化价值残差头（坐标平移无关、Step-0 严格零扰动）。

    用 4 个可学习注意力头直接从 60 格全局特征中聚焦关键棋子（司令/军长/炸弹/工兵/军旗/行营），
    克服传统 `Conv1x1 + Flatten + Linear` 对绝对坐标过拟合的缺陷。
    """

    def __init__(self, channels: int = 128, num_heads: int = 4):
        super().__init__()
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.norm = nn.LayerNorm(self.channels)
        self.attn_score = nn.Linear(self.channels, self.num_heads, bias=True)
        self.proj = nn.Sequential(
            nn.Linear(self.channels * self.num_heads, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b = feat.shape[0]
        tokens = self.norm(feat.flatten(2).transpose(1, 2))            # [B, 60, C]
        weights = F.softmax(self.attn_score(tokens), dim=1)            # [B, 60, H]
        pooled = torch.bmm(weights.transpose(1, 2), tokens)            # [B, H, C]
        return self.proj(pooled.reshape(b, self.num_heads * self.channels))


class JunqiNet(nn.Module):
    def __init__(self, in_channels: int = NUM_CHANNELS, num_blocks: int = 6,
                 channels: int = 128, action_size: int = ACTION_SPACE_SIZE,
                 scalar_skip: bool = False, attn_blocks: int = 0,
                 attn_heads: int = 4, use_pointer_policy: bool = False,
                 use_card_scalars: bool = False, ptr_dim: int = 64,
                 use_macro_wdl: bool = False, use_v8_arch: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.action_size = action_size
        # 2026-09-18：显式标量旁路（`--scalar-skip`）。动机（实测）：
        # 17 维**显式特征**的线性模型在 p1_v5/test 上 AUC 0.8593、干净子集 0.9553，
        # 而同信息的卷积网络只有 0.7190 / 0.7863 ⇒ 网络没用上已有信息。
        # 该旁路把状态张量里"常数平面/计数平面"手工压成固定标量（非学习），
        # 直接加到 Value 头的三分类 logits 上，给价值分支一条短梯。
        # 兼容性：默认 False ⇒ 老检查点的键名与结构**完全不变**，仍可严格加载。
        self.scalar_skip = bool(scalar_skip)
        self.attn_blocks = max(0, int(attn_blocks))
        self.attn_heads = int(attn_heads)
        self.use_pointer_policy = bool(use_pointer_policy)
        self.use_card_scalars = bool(use_card_scalars)
        self.ptr_dim = int(ptr_dim)
        self.use_macro_wdl = bool(use_macro_wdl)
        self.use_v8_arch = bool(use_v8_arch)

        # 特征提取主干 (Backbone)
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([ResBlock(channels) for _ in range(num_blocks)])

        # V4 全局铁路自注意力层（默认 attn_blocks=0 时不实例化任何参数，完全向后兼容 V1~V3）
        self._block_to_attn: dict[int, list[int]] = {}
        if self.attn_blocks > 0:
            self.attn_layers = nn.ModuleList([
                RailGlobalAttentionBlock(channels=channels, num_heads=self.attn_heads)
                for _ in range(self.attn_blocks)
            ])
            n_b = max(1, num_blocks)
            for k in range(self.attn_blocks):
                blk_idx = min(n_b - 1, max(0, ((k + 1) * n_b) // self.attn_blocks - 1))
                self._block_to_attn.setdefault(blk_idx, []).append(k)
        else:
            self.attn_layers = nn.ModuleList()

        # 策略头 (Policy Head)
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 12 * 5, action_size),
        )

        # 价值头 (Value Head - Win/Draw/Loss 三分类)
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * 12 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 3),  # [Win, Draw, Loss] Logits
        )

        # S2 辅助回归头：监督 material_diff（编码器通道 25，analysis.py 确定性可算）。
        # 属监督信号而非奖励塑形（不改变终局目标），为主干提供密集锚定信号，
        # 防止价值头在稀疏终局标签下塌缩（KataGo scoreLead 类比）。
        # 旧检查点无此键，加载一律走 strict=False 兼容。
        self.aux_head = nn.Sequential(
            nn.Conv2d(channels, 8, kernel_size=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 12 * 5, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),   # 输出 [-1, 1]，与 material_diff 值域一致
        )

        # 显式标量旁路（可选；见 __init__ 顶部说明）。输出直接加到 value_logits 上，
        # 不改动 value_head 的任何键名 ⇒ 老检查点兼容。
        if self.scalar_skip:
            self.value_scalar = nn.Sequential(
                nn.Linear(SCALAR_DIM, 32),
                nn.ReLU(),
                nn.Linear(32, 3),
            )

        # V5 双线性起终点指针策略残差头（默认关闭保持老检查点键集合 100% 不变；开启时 Step-0 零扰动）
        if self.use_pointer_policy:
            self.pointer_policy_head = BilinearPointerPolicyHead(channels=channels, d_ptr=self.ptr_dim)

        # V5 精确公共记牌与限步耦合价值旁路（28 -> 64 -> 3，末层零初始化保证 Step-0 严格零扰动）
        if self.use_card_scalars:
            self.card_value_head = nn.Sequential(
                nn.Linear(CARD_SCALAR_DIM, 64),
                nn.GELU(),
                nn.Linear(64, 3),
            )
            nn.init.zeros_(self.card_value_head[-1].weight)
            nn.init.zeros_(self.card_value_head[-1].bias)
            self.register_buffer("value_logit_adj", torch.zeros(3))

        # V7 宏观大局观双头注入层（20 维胜和相变标量同时调制指针策略上下文与三分类 WDL，Step-0 零扰动）
        if self.use_macro_wdl:
            self.macro_value_head = nn.Sequential(
                nn.Linear(MACRO_SCALAR_DIM, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 3),
            )
            nn.init.zeros_(self.macro_value_head[-1].weight)
            nn.init.zeros_(self.macro_value_head[-1].bias)
            self.macro_policy_ctx = nn.Sequential(
                nn.Linear(MACRO_SCALAR_DIM, 64),
                nn.GELU(),
                nn.Linear(64, channels),
            )
            nn.init.zeros_(self.macro_policy_ctx[-1].weight)
            nn.init.zeros_(self.macro_policy_ctx[-1].bias)

        # V8 动态盘面边图全局交互主干 + 边图精修策略头 + 四头注意力价值池化（默认 False 严格兼容 V1..V7）
        if self.use_v8_arch:
            from .v6_tactical_planes import V8_DYN_EDGE_DIM
            self.v8_dyn_attn_biases = nn.ModuleList([
                nn.Linear(V8_DYN_EDGE_DIM, self.attn_heads, bias=False)
                for _ in range(self.attn_blocks)
            ])
            for lin in self.v8_dyn_attn_biases:
                nn.init.zeros_(lin.weight)
            v8_heads = 8 if (channels % 8 == 0) else self.attn_heads
            self.v8_global_attn = nn.ModuleList([
                RailGlobalAttentionBlock(
                    channels=channels, num_heads=v8_heads, ffn_mult=3, dyn_edge_dim=V8_DYN_EDGE_DIM
                )
                for _ in range(2)
            ])
            self.v8_edge_policy_head = V8EdgePolicyRefiner(channels=channels, dyn_edge_dim=V8_DYN_EDGE_DIM)
            self.v8_value_attn_pool = V8ValueAttnPool(channels=channels, num_heads=4)

    def _align_channels(self, x: torch.Tensor) -> torch.Tensor:
        """输入通道数对齐（裁剪/补零；62ch 喂入 74ch V6 模型时在 GPU 上原位无损合成 12 维显式攻防平面）。"""
        if x.shape[1] == self.in_channels:
            return x
        if self.in_channels == 74 and x.shape[1] == 62:
            from .v6_tactical_planes import compute_v6_tactical_planes_torch
            return torch.cat([x, compute_v6_tactical_planes_torch(x)], dim=1)
        if x.shape[1] > self.in_channels:
            x = x[:, :self.in_channels, :, :]
        elif x.shape[1] < self.in_channels:
            pad = torch.zeros((x.shape[0], self.in_channels - x.shape[1], x.shape[2], x.shape[3]),
                              dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad], dim=1)
        return x

    def _extract_features(self, x: torch.Tensor,
                          dyn_edges: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat = self.in_conv(x)
        if not self._block_to_attn:
            for block in self.blocks:
                feat = block(feat)
        else:
            for i, block in enumerate(self.blocks):
                feat = block(feat)
                attn_idxs = self._block_to_attn.get(i)
                if attn_idxs:
                    for ak in attn_idxs:
                        eb = None
                        if self.use_v8_arch and dyn_edges is not None and ak < len(self.v8_dyn_attn_biases):
                            eb = self.v8_dyn_attn_biases[ak](dyn_edges).permute(0, 3, 1, 2)
                        feat = self.attn_layers[ak](feat, extra_edge_bias=eb)
        if self.use_v8_arch:
            for v8_blk in self.v8_global_attn:
                feat = v8_blk(feat, dyn_edges=dyn_edges)
        return feat

    def forward(self, x: torch.Tensor,
                legal_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向计算。
        x: [B, C, 12, 5]
        legal_mask: [B, Action_Size] 布尔或 0/1 张量
        返回: (logits [B, Action_Size], value_logits [B, 3] 或 value [B, 1])
        """
        x = self._align_channels(x)
        dyn_edges = None
        if self.use_v8_arch:
            from .v6_tactical_planes import compute_v8_dynamic_edges_torch
            dyn_edges = compute_v8_dynamic_edges_torch(x)
        feat = self._extract_features(x, dyn_edges=dyn_edges)
        m_sc = macro_wdl_scalars(x) if self.use_macro_wdl else None

        logits = self.policy_head(feat)
        if self.use_pointer_policy:
            feat_ptr = feat + self.macro_policy_ctx(m_sc).unsqueeze(-1).unsqueeze(-1) if m_sc is not None else feat
            logits = logits + self.pointer_policy_head(feat_ptr)
        if self.use_v8_arch and dyn_edges is not None:
            feat_edge = feat + self.macro_policy_ctx(m_sc).unsqueeze(-1).unsqueeze(-1) if m_sc is not None else feat
            logits = logits + self.v8_edge_policy_head(feat_edge, dyn_edges)
        if legal_mask is not None:
            # 过滤非法走法
            inv_mask = ~legal_mask.bool()
            logits = logits.masked_fill(inv_mask, -1e9)

        value_logits = self.value_head(feat)
        if self.scalar_skip:
            value_logits = value_logits + self.value_scalar(state_scalars(x))
        if self.use_card_scalars:
            value_logits = value_logits + self.card_value_head(card_counting_scalars(x)) + self.value_logit_adj
        if m_sc is not None:
            value_logits = value_logits + self.macro_value_head(m_sc)
        if self.use_v8_arch:
            value_logits = value_logits + self.v8_value_attn_pool(feat)
        return logits, value_logits

    def forward_with_aux(self, x: torch.Tensor,
                         legal_mask: Optional[torch.Tensor] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练专用前向：额外输出辅助回归值 aux [B]（material_diff 监督目标）。
        推理链路仍用 forward（保持 2 元组接口不变）。"""
        x = self._align_channels(x)
        dyn_edges = None
        if self.use_v8_arch:
            from .v6_tactical_planes import compute_v8_dynamic_edges_torch
            dyn_edges = compute_v8_dynamic_edges_torch(x)
        feat = self._extract_features(x, dyn_edges=dyn_edges)
        m_sc = macro_wdl_scalars(x) if self.use_macro_wdl else None

        logits = self.policy_head(feat)
        if self.use_pointer_policy:
            feat_ptr = feat + self.macro_policy_ctx(m_sc).unsqueeze(-1).unsqueeze(-1) if m_sc is not None else feat
            logits = logits + self.pointer_policy_head(feat_ptr)
        if self.use_v8_arch and dyn_edges is not None:
            feat_edge = feat + self.macro_policy_ctx(m_sc).unsqueeze(-1).unsqueeze(-1) if m_sc is not None else feat
            logits = logits + self.v8_edge_policy_head(feat_edge, dyn_edges)
        if legal_mask is not None:
            inv_mask = ~legal_mask.bool()
            logits = logits.masked_fill(inv_mask, -1e9)

        value_logits = self.value_head(feat)
        if self.scalar_skip:
            value_logits = value_logits + self.value_scalar(state_scalars(x))
        if self.use_card_scalars:
            value_logits = value_logits + self.card_value_head(card_counting_scalars(x)) + self.value_logit_adj
        if m_sc is not None:
            value_logits = value_logits + self.macro_value_head(m_sc)
        if self.use_v8_arch:
            value_logits = value_logits + self.v8_value_attn_pool(feat)
        aux = self.aux_head(feat).squeeze(-1)
        return logits, value_logits, aux

    # ------------------------------------------------------------- 模式切换短路
    #
    # 批次 4（2026-09-14）：自博弈热路径每次单状态推理都调用 self.eval()，而
    # nn.Module.train/eval 会**递归遍历全部子模块**并逐个 __setattr__ 改 training 标志。
    # 实测代价（cProfile，1 局 301 手 / sims=20）：369,812 次子模块遍历、约 8.7s 累计
    # （占单局墙钟 123.7s 的约 7%，另叠加 module.__setattr__ 4.8s）。
    # 模式未变时直接返回；语义与 nn.Module.train 一致（仅在已是目标模式时跳过遍历）。
    def train(self, mode: bool = True):
        if (self.training == mode
                and self.policy_head.training == mode
                and self.value_head.training == mode
                and self.aux_head.training == mode
                and (len(self.attn_layers) == 0 or self.attn_layers[0].training == mode)
                and (not self.use_pointer_policy or self.pointer_policy_head.training == mode)
                and (not self.use_card_scalars or self.card_value_head.training == mode)
                and (not self.use_macro_wdl or self.macro_value_head.training == mode)
                and (not self.use_v8_arch or self.v8_value_attn_pool.training == mode)):
            return self
        return super().train(mode)

    def eval(self):
        return self.train(False)

    # ------------------------------------------------------------- 实用推理方法

    @torch.no_grad()
    def predict_state(self, state: GameState, seat: int | None = None,
                      world: Optional[dict] = None,
                      history_counts: Optional[dict] = None,
                      device: torch.device | str = "cpu",
                      acts: Optional[list] = None,
                      mask: Optional["torch.Tensor"] = None,
                      draw_offset: float = 0.0) -> Tuple[dict[Action, float], float]:
        """单状态便捷推理：输出合法走法概率字典及当前局面的标量期望估值 (-1.0 ~ +1.0)。

        P2 优化（审查 P2，2026-09-15）：原本内部调用两次 `state.legal_actions()`
        （一次生成掩码、一次组装 policy 字典）。MCTS 叶子评估这条热路径上，
        调用方通常已经算过合法动作，可通过 `acts` / `mask` 传入避免重复遍历棋盘。
        """
        self.eval()
        if acts is None:
            acts = state.legal_actions()
        if mask is None:
            mask_np = _mask_from_actions(acts)
            mask = torch.from_numpy(mask_np).unsqueeze(0).to(device)

        if world is None:
            tensor = encode_state(state, seat=seat, world=None,
                                  history_counts=history_counts, device=device,
                                  in_channels=self.in_channels)
            logits, val_out = self.forward(tensor, legal_mask=mask)
            pub_logits = logits
            wld_val_out = val_out
        else:
            # P0 硬约束对齐：Policy 必须严格以公共状态 (world=None) 为输入，
            # 采样世界 world 仅用于 Value 评估，杜绝暗子身份泄漏与 Policy OOD 失配。
            pub_arr = encode_state_np(state, seat=seat, world=None,
                                      history_counts=history_counts,
                                      in_channels=self.in_channels)
            wld_arr = encode_state_np(state, seat=seat, world=world,
                                      history_counts=history_counts,
                                      in_channels=self.in_channels)
            pair_t = torch.from_numpy(np.stack([pub_arr, wld_arr])).float().to(device)
            pair_mask = mask.expand(2, -1)
            all_logits, all_val = self.forward(pair_t, legal_mask=pair_mask)
            pub_logits = all_logits[0:1]
            wld_val_out = all_val[1:2]

        probs = F.softmax(pub_logits, dim=-1).squeeze(0).cpu().numpy()

        if wld_val_out.shape[-1] == 3:
            val_probs = F.softmax(wld_val_out, dim=-1).squeeze(0).cpu().numpy()
            v = float(val_probs[0] - val_probs[2] + float(draw_offset) * val_probs[1])
        else:
            v = float(torch.tanh(wld_val_out).item()) if not hasattr(self.value_head[-1], 'tanh') else float(wld_val_out.item())

        policy = {}
        for act in acts:
            idx = action_to_index(act)
            policy[act] = float(probs[idx])
        return policy, v

    @torch.no_grad()
    def predict_probabilities(self, state: GameState, seat: int | None = None,
                              world: Optional[dict] = None,
                              history_counts: Optional[dict] = None,
                              device: torch.device | str = "cpu") -> Tuple[dict[Action, float], dict[str, float]]:
        """输出策略分布及完整的胜/和/负概率字典 {"win": p, "draw": p, "loss": p}。"""
        self.eval()
        tensor = encode_state(state, seat=seat, world=world,
                              history_counts=history_counts, device=device,
                              in_channels=self.in_channels)
        mask_np = legal_action_mask(state)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)

        logits, val_out = self.forward(tensor, legal_mask=mask_t)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        if val_out.shape[-1] == 3:
            v_p = F.softmax(val_out, dim=-1).squeeze(0).cpu().numpy()
            v_dict = {"win": float(v_p[0]), "draw": float(v_p[1]), "loss": float(v_p[2])}
        else:
            # 兼容旧 1 维 value
            v_val = float(val_out.item())
            p_win = max(0.0, v_val)
            p_loss = max(0.0, -v_val)
            p_draw = max(0.0, 1.0 - p_win - p_loss)
            v_dict = {"win": p_win, "draw": p_draw, "loss": p_loss}

        policy = {act: float(probs[action_to_index(act)]) for act in state.legal_actions()}
        return policy, v_dict

    @torch.no_grad()
    def predict_root_wdl(self, state: GameState, seat: int | None = None,
                         history_counts: Optional[dict] = None,
                         device: torch.device | str = "cpu",
                         acts: Optional[list] = None
                         ) -> Tuple[dict[Action, float], Tuple[float, float, float]]:
        """纯公共态单次根节点推理：返回 `(policy_map, (p_win, p_draw, p_loss))`。"""
        self.eval()
        if acts is None:
            acts = state.legal_actions()
        mask_np = _mask_from_actions(acts)
        mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)
        tensor = encode_state(state, seat=seat, world=None,
                              history_counts=history_counts, device=device,
                              in_channels=self.in_channels)
        logits, val_out = self.forward(tensor, legal_mask=mask_t)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        if val_out.shape[-1] == 3:
            vp = F.softmax(val_out, dim=-1).squeeze(0).cpu().numpy()
            wdl = (float(vp[0]), float(vp[1]), float(vp[2]))
        else:
            vv = float(val_out.squeeze().item())
            pw = max(0.0, vv)
            pl = max(0.0, -vv)
            wdl = (pw, max(0.0, 1.0 - pw - pl), pl)
        policy = {act: float(probs[action_to_index(act)]) for act in acts}
        return policy, wdl

    @torch.no_grad()
    def predict_batch(self, items: List[Tuple],
                      device: torch.device | str = "cpu") -> List[Tuple[dict[Action, float], float]]:
        """批量状态推理：items 为 [(state, seat, world), ...] 或 [(state, seat, world, history_counts), ...] 列表。
        一次性打包张量与掩码做 GPU 前向推理，返回 [(policy_dict, value), ...]。
        """
        if not items:
            return []
        self.eval()
        has_any_world = any(item[2] is not None for item in items)
        acts_per_item = [item[0].legal_actions() for item in items]
        masks = [_mask_from_actions(acts) for acts in acts_per_item]

        if not has_any_world:
            tensors = []
            for item in items:
                st, seat = item[0], item[1]
                hist = item[3] if len(item) > 3 else None
                tensors.append(encode_state_np(st, seat=seat, world=None,
                                               history_counts=hist,
                                               in_channels=self.in_channels))
            batch_tensor = torch.from_numpy(np.stack(tensors)).float().to(device)
            batch_mask = torch.from_numpy(np.stack(masks)).bool().to(device)
            pub_logits, wld_val_out = self.forward(batch_tensor, legal_mask=batch_mask)
        else:
            # P0 硬约束对齐：前半批为公共状态求 Policy，后半批为采样世界求 Value
            n = len(items)
            pub_tensors = []
            wld_tensors = []
            for item in items:
                st, seat, world = item[0], item[1], item[2]
                hist = item[3] if len(item) > 3 else None
                pub_arr = encode_state_np(st, seat=seat, world=None,
                                          history_counts=hist,
                                          in_channels=self.in_channels)
                pub_tensors.append(pub_arr)
                if world is None:
                    wld_tensors.append(pub_arr)
                else:
                    wld_tensors.append(encode_state_np(st, seat=seat, world=world,
                                                       history_counts=hist,
                                                       in_channels=self.in_channels))
            batch_tensor = torch.from_numpy(np.stack(pub_tensors + wld_tensors)).float().to(device)
            mask_stack = np.stack(masks)
            batch_mask = torch.from_numpy(np.concatenate([mask_stack, mask_stack], axis=0)).bool().to(device)
            all_logits, all_val = self.forward(batch_tensor, legal_mask=batch_mask)
            pub_logits = all_logits[:n]
            wld_val_out = all_val[n:]

        probs = F.softmax(pub_logits, dim=-1).cpu().numpy()

        if wld_val_out.shape[-1] == 3:
            val_probs = F.softmax(wld_val_out, dim=-1).cpu().numpy()
            draws_np = val_probs[:, 1]
            vals = val_probs[:, 0] - val_probs[:, 2]
        else:
            draws_np = None
            vals = wld_val_out.squeeze(1).cpu().numpy() if wld_val_out.dim() > 1 else wld_val_out.cpu().numpy()

        results = []
        for i, acts in enumerate(acts_per_item):
            p_map = {act: float(probs[i, action_to_index(act)]) for act in acts}
            v_i = float(vals[i]) if hasattr(vals, '__len__') else float(vals)
            if draws_np is not None and len(items[i]) > 5 and items[i][5]:
                v_i += float(items[i][5]) * float(draws_np[i])
            results.append((p_map, v_i))
        return results

    # ------------------------------------------------------------- 模型持久化

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "model_state": self.state_dict(),
            "in_channels": self.in_channels,
            "num_blocks": len(self.blocks),
            "channels": self.in_conv[0].out_channels,
            "scalar_skip": self.scalar_skip,     # 2026-09-18：架构开关必须落盘
        }
        if self.attn_blocks > 0:
            payload["attn_blocks"] = self.attn_blocks
            payload["attn_heads"] = self.attn_heads
        if self.use_pointer_policy:
            payload["use_pointer_policy"] = True
            payload["ptr_dim"] = self.ptr_dim
        if self.use_card_scalars:
            payload["use_card_scalars"] = True
        if self.use_macro_wdl:
            payload["use_macro_wdl"] = True
        if self.use_v8_arch:
            payload["use_v8_arch"] = True
        torch.save(payload, path)

    # ------------------------------------------------- 权重读取与就地载入

    @staticmethod
    def unwrap_state_dict(obj) -> dict:
        """把 checkpoint 产物规范成裸 state_dict。

        `self.save()` 写出的文件带有 {"model_state", "in_channels", ...} 包装，
        而 `torch.load` 只是把它原样读回。历史上曾有调用点把这个包装字典直接
        喂给 `load_state_dict(..., strict=False)`：键名无一匹配、STATIC 静默通过，
        使自博弈 25% 的 "best 对手" 退化为随机初始化网络（审查 R2）。
        所有载入路径必须先过本方法。
        """
        if isinstance(obj, dict):
            if isinstance(obj.get("model_state"), dict):
                return obj["model_state"]
            return obj
        return obj.state_dict()          # 直接 pickle 出来的 nn.Module

    @classmethod
    def adapt_state_dict(cls, state_dict: dict, in_channels: int) -> dict:
        """按目标网络的输入通道/价值头维度改写旧格式 state_dict。"""
        adapted = {}
        for k, v in state_dict.items():
            if k == "in_conv.0.weight" and v.shape[1] < in_channels:
                new_w = torch.zeros((v.shape[0], in_channels, v.shape[2], v.shape[3]),
                                    dtype=v.dtype)
                new_w[:, :v.shape[1], :, :] = v
                adapted[k] = new_w
            elif k == "value_head.6.weight" and v.shape[0] == 1:
                new_w = torch.zeros((3, v.shape[1]), dtype=v.dtype)
                new_w[0, :] = v[0, :]
                new_w[2, :] = -v[0, :]
                adapted[k] = new_w
            elif k == "value_head.6.bias" and v.shape[0] == 1:
                new_b = torch.zeros(3, dtype=v.dtype)
                new_b[0] = v[0]
                new_b[2] = -v[0]
                adapted[k] = new_b
            else:
                adapted[k] = v
        return adapted

    @classmethod
    def load_state_dict_into(cls, net: "JunqiNet", state_dict) -> Tuple[list, list]:
        """把权重**就地**载入已存在的 net，返回 (missing_keys, unexpected_keys)。

        与 `load_from_file` 的区别：本方法不新建对象，因此在其之前构造的
        optimizer/LR scheduler 仍与 net 保持绑定。热启动链路必须使用本方法，
        禁止 `net = JunqiNet.load_from_file(...)` 式的变量名重绑（审查 R1）。
        """
        sd = cls.adapt_state_dict(cls.unwrap_state_dict(state_dict), net.in_channels)
        res = net.load_state_dict(sd, strict=False)
        return list(res.missing_keys), list(res.unexpected_keys)

    @classmethod
    def load_from_file(cls, path: str, device: torch.device | str = "cpu",
                       in_channels: Optional[int] = None, num_blocks: int = 6,
                       channels: int = 128, attn_blocks: Optional[int] = None) -> "JunqiNet":
        """从磁盘加载并**新建**一个网络（供推理/策略构造使用）。

        兼容三种文件形态，并自动从检查点元数据或键名推断 `in_channels` 与 `attn_blocks`（支持 38ch / 62ch / V4 共存）：
          · `net.save()` 的包装字典 `{"model_state": ...}`
          · `save_checkpoint()` 的完整检查点 `{"net": ..., "optimizer": ...}`
          · 裸 state_dict 或直接 pickle 的 nn.Module
        """
        obj = torch.load(path, map_location=device, weights_only=False)
        scalar_skip = False
        inferred_in = None
        inferred_attn = None
        inferred_heads = 4
        use_ptr = False
        use_card = False
        use_macro = False
        use_v8 = False
        ptr_dim = 64
        if isinstance(obj, dict) and "model_state" in obj:
            b = obj.get("num_blocks", num_blocks)
            c = obj.get("channels", channels)
            inferred_in = obj.get("in_channels")
            inferred_attn = obj.get("attn_blocks")
            inferred_heads = int(obj.get("attn_heads", 4))
            scalar_skip = bool(obj.get("scalar_skip", False))
            use_ptr = bool(obj.get("use_pointer_policy", False))
            use_card = bool(obj.get("use_card_scalars", False))
            use_macro = bool(obj.get("use_macro_wdl", False))
            use_v8 = bool(obj.get("use_v8_arch", False))
            ptr_dim = int(obj.get("ptr_dim", 64))
            sd = obj["model_state"]
        elif isinstance(obj, dict) and isinstance(obj.get("net"), dict):
            # 完整训练检查点（save_checkpoint 产物）
            b = obj.get("num_blocks", num_blocks)
            c = obj.get("channels", channels)
            inferred_in = obj.get("in_channels")
            inferred_attn = obj.get("attn_blocks")
            inferred_heads = int(obj.get("attn_heads", 4))
            scalar_skip = bool(obj.get("scalar_skip", False))
            use_ptr = bool(obj.get("use_pointer_policy", False))
            use_card = bool(obj.get("use_card_scalars", False))
            use_macro = bool(obj.get("use_macro_wdl", False))
            use_v8 = bool(obj.get("use_v8_arch", False))
            ptr_dim = int(obj.get("ptr_dim", 64))
            sd = obj["net"]
        elif isinstance(obj, dict):
            # 裸 state_dict：从首层卷积与键名推断输入通道与标量旁路
            sd = obj
            b = num_blocks
            c = channels
            scalar_skip = any(k.startswith("value_scalar.") for k in obj)
        else:
            net = obj
            net.to(device)
            net.eval()
            return net

        if not use_ptr and isinstance(sd, dict):
            use_ptr = any(str(k).startswith("pointer_policy_head.") for k in sd)
        if not use_card and isinstance(sd, dict):
            use_card = any(str(k).startswith("card_value_head.") for k in sd)
        if not use_macro and isinstance(sd, dict):
            use_macro = any(str(k).startswith("macro_value_head.") for k in sd)
        if not use_v8 and isinstance(sd, dict):
            use_v8 = any(str(k).startswith(("v8_global_attn.", "v8_value_attn_pool.", "v8_edge_policy_head.")) for k in sd)
        if use_ptr and "pointer_policy_head.q_proj.weight" in sd:
            ptr_dim = int(sd["pointer_policy_head.q_proj.weight"].shape[0])

        if in_channels is not None:
            eff_in = int(in_channels)
        elif inferred_in is not None:
            eff_in = int(inferred_in)
        elif "in_conv.0.weight" in sd and hasattr(sd["in_conv.0.weight"], "shape"):
            eff_in = max(NUM_CHANNELS, int(sd["in_conv.0.weight"].shape[1]))
        else:
            eff_in = NUM_CHANNELS

        if attn_blocks is not None:
            eff_attn = int(attn_blocks)
        elif inferred_attn is not None:
            eff_attn = int(inferred_attn)
        else:
            attn_idxs = []
            for k in sd:
                if k.startswith("attn_layers."):
                    parts = k.split(".")
                    if len(parts) > 1 and parts[1].isdigit():
                        attn_idxs.append(int(parts[1]))
            eff_attn = (max(attn_idxs) + 1) if attn_idxs else 0

        if "attn_layers.0.topo_bias.weight" in sd and hasattr(sd["attn_layers.0.topo_bias.weight"], "shape"):
            inferred_heads = int(sd["attn_layers.0.topo_bias.weight"].shape[0])

        net = cls(in_channels=eff_in, num_blocks=b, channels=c,
                  scalar_skip=scalar_skip, attn_blocks=eff_attn,
                  attn_heads=inferred_heads, use_pointer_policy=use_ptr,
                  use_card_scalars=use_card, ptr_dim=ptr_dim,
                  use_macro_wdl=use_macro, use_v8_arch=use_v8)
        adapted = cls.adapt_state_dict(sd, eff_in)
        res = net.load_state_dict(adapted, strict=False)
        # 兜底告警：若绝大多数权重都没载入，说明给错了文件（例如把检查点/日志
        # 当权重传进来）。保持 strict=False 的宽容语义，但绝不静默。
        expected = len(net.state_dict())
        if expected and len(res.missing_keys) > expected * 0.5:
            print(f"⚠️ JunqiNet.load_from_file: {path} 有 {len(res.missing_keys)}/"
                  f"{expected} 个权重键未载入 —— 该文件可能不是模型权重，"
                  f"得到的网络接近随机初始化", flush=True)
        net.to(device)
        net.eval()
        return net
