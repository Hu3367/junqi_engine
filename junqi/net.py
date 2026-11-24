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
from .state import Action, GameState


def _mask_from_actions(acts) -> "np.ndarray":
    """由已算出的合法动作列表直接生成掩码，省掉一次 legal_actions() 遍历。"""
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
    for a in acts:
        mask[action_to_index(a)] = True
    return mask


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


class JunqiNet(nn.Module):
    def __init__(self, in_channels: int = NUM_CHANNELS, num_blocks: int = 6,
                 channels: int = 128, action_size: int = ACTION_SPACE_SIZE,
                 scalar_skip: bool = False):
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

        # 特征提取主干 (Backbone)
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([ResBlock(channels) for _ in range(num_blocks)])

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

    def _align_channels(self, x: torch.Tensor) -> torch.Tensor:
        """输入通道数对齐（裁剪/补零），兼容旧版 36/31 通道模型。"""
        if x.shape[1] > self.in_channels:
            x = x[:, :self.in_channels, :, :]
        elif x.shape[1] < self.in_channels:
            pad = torch.zeros((x.shape[0], self.in_channels - x.shape[1], x.shape[2], x.shape[3]),
                              dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad], dim=1)
        return x

    def forward(self, x: torch.Tensor,
                legal_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向计算。
        x: [B, C, 12, 5]
        legal_mask: [B, Action_Size] 布尔或 0/1 张量
        返回: (logits [B, Action_Size], value_logits [B, 3] 或 value [B, 1])
        """
        x = self._align_channels(x)
        feat = self.in_conv(x)
        for block in self.blocks:
            feat = block(feat)

        logits = self.policy_head(feat)
        if legal_mask is not None:
            # 过滤非法走法
            inv_mask = ~legal_mask.bool()
            logits = logits.masked_fill(inv_mask, -1e9)

        value_logits = self.value_head(feat)
        if self.scalar_skip:
            value_logits = value_logits + self.value_scalar(state_scalars(x))
        return logits, value_logits

    def forward_with_aux(self, x: torch.Tensor,
                         legal_mask: Optional[torch.Tensor] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练专用前向：额外输出辅助回归值 aux [B]（material_diff 监督目标）。
        推理链路仍用 forward（保持 2 元组接口不变）。"""
        x = self._align_channels(x)
        feat = self.in_conv(x)
        for block in self.blocks:
            feat = block(feat)

        logits = self.policy_head(feat)
        if legal_mask is not None:
            inv_mask = ~legal_mask.bool()
            logits = logits.masked_fill(inv_mask, -1e9)

        value_logits = self.value_head(feat)
        if self.scalar_skip:
            value_logits = value_logits + self.value_scalar(state_scalars(x))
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
                and self.aux_head.training == mode):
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
        torch.save({
            "model_state": self.state_dict(),
            "in_channels": self.in_channels,
            "num_blocks": len(self.blocks),
            "channels": self.in_conv[0].out_channels,
            "scalar_skip": self.scalar_skip,     # 2026-09-18：架构开关必须落盘
        }, path)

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
                       channels: int = 128) -> "JunqiNet":
        """从磁盘加载并**新建**一个网络（供推理/策略构造使用）。

        兼容三种文件形态，并自动从检查点元数据或首层卷积核推断 `in_channels`（支持 38ch / 62ch 双轨共存）：
          · `net.save()` 的包装字典 `{"model_state": ...}`
          · `save_checkpoint()` 的完整检查点 `{"net": ..., "optimizer": ...}`
          · 裸 state_dict 或直接 pickle 的 nn.Module
        """
        obj = torch.load(path, map_location=device, weights_only=False)
        scalar_skip = False
        inferred_in = None
        if isinstance(obj, dict) and "model_state" in obj:
            b = obj.get("num_blocks", num_blocks)
            c = obj.get("channels", channels)
            inferred_in = obj.get("in_channels")
            scalar_skip = bool(obj.get("scalar_skip", False))
            sd = obj["model_state"]
        elif isinstance(obj, dict) and isinstance(obj.get("net"), dict):
            # 完整训练检查点（save_checkpoint 产物）
            b = obj.get("num_blocks", num_blocks)
            c = obj.get("channels", channels)
            inferred_in = obj.get("in_channels")
            scalar_skip = bool(obj.get("scalar_skip", False))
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

        if in_channels is not None:
            eff_in = int(in_channels)
        elif inferred_in is not None:
            eff_in = int(inferred_in)
        elif "in_conv.0.weight" in sd and hasattr(sd["in_conv.0.weight"], "shape"):
            eff_in = max(NUM_CHANNELS, int(sd["in_conv.0.weight"].shape[1]))
        else:
            eff_in = NUM_CHANNELS

        net = cls(in_channels=eff_in, num_blocks=b, channels=c,
                  scalar_skip=scalar_skip)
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
