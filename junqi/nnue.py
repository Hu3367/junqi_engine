"""嵌入式超轻量纯公共态稀疏定点 NNUE（Efficiently Updatable Neural Network）叶节点评估模块。

阶段归属：P1 / P2 / P4（Tier 3 Step 6：树内百万叶节点智能化与 Python/C++ 双端逐位对齐）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2

核心保证：
1. 100% 纯公共信息：严格只读取明子位置/军衔、暗子掩码、阵亡/未翻池公共计数与无吃子时钟，绝不触碰未翻暗子真实底牌；
2. 严格零和反对称：双视角累加器 `(us, them)` + 对称隐藏层 + 差分读出，恒满足 `eval(st, 0) == -eval(st, 1)`；
3. 100% 整数定点算术（QA=256, QB=64, QO=64, 输出缩放 2^-14）：Python NumPy 与 C++ SSE2 `_mm_madd_epi16`
   输出逐位零误差相等（`max_abs_diff == 0.0`）；
4. 二进制权重文件 `.jnnue` 仅 `438,736` 字节（`428.5 KB`），常驻单核 L2 Cache。
"""
from __future__ import annotations

import os
import struct
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import RANK_LIST, RANK_TO_IDX
from .rules import COLS, COMPOSITION, NEIGHBORS, ROWS, Rank, other
from .state import GameState

NNUE_MAGIC = 0x554E514A  # "JQNU"
NNUE_VERSION = 1
NNUE_INPUT_DIM = 1648
NNUE_H1 = 128
NNUE_H2 = 32
NNUE_QA = 256
NNUE_QB = 64
NNUE_QB_SHIFT = 6
NNUE_QO = 64
NNUE_OUT_SCALE = 1.0 / 16384.0  # 1 / (256 * 64)
NNUE_CLIP_ABS = 80.0

NNUE_CANDIDATE_PATHS: Tuple[str, ...] = (
    "models/nnue_v4_v5co.jnnue",
    "models/nnue_v2.jnnue",
    "models/nnue_v1.jnnue",
)


def _resolve_default_nnue_path() -> str:
    for cand in NNUE_CANDIDATE_PATHS:
        if os.path.isfile(cand):
            return cand
    return "models/nnue_v1.jnnue"


DEFAULT_NNUE_PATH = _resolve_default_nnue_path()

CAMP_POSITIONS: Tuple[Tuple[int, int], ...] = (
    (2, 1), (2, 3), (3, 2), (4, 1), (4, 3),
    (7, 1), (7, 3), (8, 2), (9, 1), (9, 3),
)
CAMP_INDICES: Tuple[int, ...] = tuple(r * COLS + c for r, c in CAMP_POSITIONS)
RANK_COMP_ARR = np.array([COMPOSITION[rk] for rk in RANK_LIST], dtype=np.int32)
RANK_VAL_ARR = np.array([int(rk) for rk in RANK_LIST], dtype=np.uint8)

R_SI, R_JUN, R_SHI, R_LV, R_TUAN, R_YING, R_LIAN, R_PAI, R_GONG, R_ZHA, R_LEI, R_QI = range(12)


def _hidden_bucket(h: int) -> int:
    if h <= 0:
        return 0
    if h <= 2:
        return 1
    if h <= 5:
        return 2
    if h <= 10:
        return 3
    if h <= 16:
        return 4
    if h <= 24:
        return 5
    if h <= 32:
        return 6
    if h <= 40:
        return 7
    return 8


def _quiet_bucket(q: int) -> int:
    if q <= 4:
        return 0
    if q <= 14:
        return 1
    if q <= 29:
        return 2
    if q <= 44:
        return 3
    if q <= 59:
        return 4
    return 5


def extract_perspective_features_py(state: GameState, us_color: str, is_us_turn: bool) -> List[int]:
    """从 Python `GameState` 提取单侧视角稀疏特征下标（严格对齐 C++ `extract_nnue_perspective_features`）。"""
    them_color = other(us_color)
    out: List[int] = []
    board = state.board

    rev_u = [0] * 12
    rev_t = [0] * 12
    dead_u = [0] * 12
    dead_t = [0] * 12
    hidden_cnt = 0

    for pos_idx in range(ROWS * COLS):
        r, c = divmod(pos_idx, COLS)
        pc = board.get((r, c))
        if pc is None:
            continue
        if not pc.revealed:
            hidden_cnt += 1
            out.append(1440 + pos_idx)
        else:
            k = RANK_TO_IDX[pc.rank]
            if pc.color == us_color:
                rev_u[k] += 1
                out.append(pos_idx * 12 + k)
            else:
                rev_t[k] += 1
                out.append(720 + pos_idx * 12 + k)

    for pc in state.dead:
        k = RANK_TO_IDX[pc.rank]
        if pc.color == us_color:
            dead_u[k] += 1
        elif pc.color == them_color:
            dead_t[k] += 1

    alive_u = [0] * 12
    alive_t = [0] * 12
    mob_u = 0
    mob_t = 0
    for k in range(12):
        comp_k = int(RANK_COMP_ARR[k])
        au = max(0, comp_k - dead_u[k])
        at = max(0, comp_k - dead_t[k])
        alive_u[k] = au
        alive_t[k] = at
        ru = max(0, au - rev_u[k])
        out.append(1500 + k * 4 + min(3, au))
        out.append(1548 + k * 4 + min(3, ru))
        if k not in (R_LEI, R_QI):
            mob_u += rev_u[k]
            mob_t += rev_t[k]

    for ci, cpos in enumerate(CAMP_POSITIONS):
        cpc = board.get(cpos)
        if cpc is not None and cpc.revealed:
            if cpc.color == us_color:
                out.append(1596 + ci * 2)
        elif cpc is None:
            has_u = False
            has_t = False
            for nb in NEIGHBORS[cpos]:
                npc = board.get(nb)
                if npc is None or not npc.revealed or npc.rank in (Rank.LEI, Rank.QI):
                    continue
                if npc.color == us_color:
                    has_u = True
                else:
                    has_t = True
            if has_u and has_t:
                out.append(1596 + ci * 2 + 1)

    out.append(1616 + _hidden_bucket(hidden_cnt))
    out.append(1625 + _quiet_bucket(int(state.quiet)))
    _ = is_us_turn  # 严格行棋方无关（Turn-Invariant），消除 QSearch 吃子换手时的先手权倒扣悖论

    opp_flag_rev = rev_t[R_QI] > 0
    if alive_u[R_SI] > alive_t[R_SI]:
        out.append(1632)
    if alive_u[R_SI] > 0 and alive_t[R_ZHA] == 0:
        out.append(1633)
    if alive_u[R_JUN] > 0 and alive_t[R_SI] == 0 and alive_t[R_ZHA] == 0:
        out.append(1634)
    if alive_u[R_GONG] > 0 and alive_t[R_GONG] == 0:
        out.append(1635)
    if alive_u[R_GONG] == 0 and alive_t[R_LEI] > 0:
        out.append(1636)
    if opp_flag_rev:
        out.append(1637)
    if opp_flag_rev and alive_t[R_LEI] == 0:
        out.append(1638)
    if opp_flag_rev and alive_u[R_GONG] > 0:
        out.append(1639)

    mob_diff_b = max(0, min(7, (mob_u - mob_t) + 3))
    out.append(1640 + mob_diff_b)
    return out


def extract_nnue_features_py(state: GameState, seat: int) -> Tuple[List[int], List[int]]:
    if seat not in (0, 1):
        return [], []
    us_color = state.seat_color.get(seat)
    if us_color is None:
        return [], []
    them_color = other(us_color)
    fu = extract_perspective_features_py(state, us_color, state.turn == seat)
    ft = extract_perspective_features_py(state, them_color, state.turn == (1 - seat))
    return fu, ft


class QuantizedNNUE:
    """与 C++ `NNUEWeights` 100% 定点逐位等价的 Python 推理器与 `.jnnue` 读写器。"""

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w_out: np.ndarray,
    ):
        self.w1 = np.ascontiguousarray(w1, dtype=np.int16).reshape(NNUE_INPUT_DIM, NNUE_H1)
        self.b1 = np.ascontiguousarray(b1, dtype=np.int16).reshape(NNUE_H1)
        self.w2 = np.ascontiguousarray(w2, dtype=np.int16).reshape(NNUE_H2, NNUE_H1 * 2)
        self.b2 = np.ascontiguousarray(b2, dtype=np.int32).reshape(NNUE_H2)
        self.w_out = np.ascontiguousarray(w_out, dtype=np.int16).reshape(NNUE_H2)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        hdr = struct.pack("<4I", NNUE_MAGIC, NNUE_VERSION, NNUE_INPUT_DIM, (NNUE_H1 << 16) | NNUE_H2)
        with open(path, "wb") as f:
            f.write(hdr)
            f.write(self.w1.tobytes())
            f.write(self.b1.tobytes())
            f.write(self.w2.tobytes())
            f.write(self.b2.tobytes())
            f.write(self.w_out.tobytes())

    @classmethod
    def load(cls, path: str) -> "QuantizedNNUE":
        with open(path, "rb") as f:
            hdr_bytes = f.read(16)
            if len(hdr_bytes) != 16:
                raise ValueError(f"无效 .jnnue 文件头: {path}")
            magic, ver, in_dim, h_pack = struct.unpack("<4I", hdr_bytes)
            if magic != NNUE_MAGIC or ver != NNUE_VERSION or in_dim != NNUE_INPUT_DIM or h_pack != ((NNUE_H1 << 16) | NNUE_H2):
                raise ValueError(f".jnnue 头校验失败: {path}")
            w1 = np.frombuffer(f.read(NNUE_INPUT_DIM * NNUE_H1 * 2), dtype=np.int16).copy()
            b1 = np.frombuffer(f.read(NNUE_H1 * 2), dtype=np.int16).copy()
            w2 = np.frombuffer(f.read(NNUE_H2 * NNUE_H1 * 2 * 2), dtype=np.int16).copy()
            b2 = np.frombuffer(f.read(NNUE_H2 * 4), dtype=np.int32).copy()
            w_out = np.frombuffer(f.read(NNUE_H2 * 2), dtype=np.int16).copy()
        return cls(w1, b1, w2, b2, w_out)

    def eval_features(self, feats_us: List[int], feats_them: List[int]) -> float:
        if not feats_us and not feats_them:
            return 0.0
        acc_u = self.b1.astype(np.int32) + self.w1[feats_us].astype(np.int32).sum(axis=0)
        acc_t = self.b1.astype(np.int32) + self.w1[feats_them].astype(np.int32).sum(axis=0)
        a1_u = np.clip(acc_u, 0, NNUE_QA).astype(np.int32)
        a1_t = np.clip(acc_t, 0, NNUE_QA).astype(np.int32)

        w2_i32 = self.w2.astype(np.int32)
        cat_ut = np.concatenate([a1_u, a1_t], axis=0)
        cat_tu = np.concatenate([a1_t, a1_u], axis=0)

        z_u = np.clip(np.right_shift(self.b2 + w2_i32 @ cat_ut, NNUE_QB_SHIFT), 0, NNUE_QA)
        z_t = np.clip(np.right_shift(self.b2 + w2_i32 @ cat_tu, NNUE_QB_SHIFT), 0, NNUE_QA)

        raw_diff = int((self.w_out.astype(np.int32) * (z_u - z_t)).sum())
        val = float(raw_diff) * NNUE_OUT_SCALE
        if val > NNUE_CLIP_ABS:
            return NNUE_CLIP_ABS
        if val < -NNUE_CLIP_ABS:
            return -NNUE_CLIP_ABS
        return val

    def evaluate(self, state: GameState, seat: int) -> float:
        if seat not in (0, 1) or state.seat_color.get(seat) is None:
            return 0.0
        fu, ft = extract_nnue_features_py(state, seat)
        return self.eval_features(fu, ft)


# ------------------------------------------------------- 全局双端状态同步

_PY_GLOBAL_NNUE: Optional[QuantizedNNUE] = None
_LOADED_NNUE_PATH: Optional[str] = None


def load_global_nnue_dual(path: str = DEFAULT_NNUE_PATH) -> bool:
    """同时加载 Python 与 C++ 全局 NNUE 单例，确保双端估值逐位一致。"""
    global _PY_GLOBAL_NNUE, _LOADED_NNUE_PATH
    if not path or not os.path.isfile(path):
        return False
    qnet = QuantizedNNUE.load(path)
    from .core_bridge import HAS_CPP_CORE, junqi_core
    if HAS_CPP_CORE:
        ok = bool(junqi_core.load_nnue(path))
        if not ok:
            return False
    _PY_GLOBAL_NNUE = qnet
    _LOADED_NNUE_PATH = os.path.abspath(path)
    return True


def clear_global_nnue_dual() -> None:
    global _PY_GLOBAL_NNUE, _LOADED_NNUE_PATH
    _PY_GLOBAL_NNUE = None
    _LOADED_NNUE_PATH = None
    from .core_bridge import HAS_CPP_CORE, junqi_core
    if HAS_CPP_CORE:
        junqi_core.clear_nnue()


def ensure_default_nnue_loaded(path: Optional[str] = None) -> bool:
    if _PY_GLOBAL_NNUE is not None and path is None:
        from .core_bridge import HAS_CPP_CORE, junqi_core
        if not HAS_CPP_CORE or junqi_core.has_nnue():
            return True
    eff_path = path
    if not eff_path:
        for cand in NNUE_CANDIDATE_PATHS:
            if os.path.isfile(cand):
                eff_path = cand
                break
        else:
            eff_path = DEFAULT_NNUE_PATH
    return load_global_nnue_dual(eff_path)


def has_global_nnue_py() -> bool:
    return _PY_GLOBAL_NNUE is not None


def get_loaded_nnue_path() -> Optional[str]:
    return _LOADED_NNUE_PATH


def eval_nnue_python(state: GameState, seat: int) -> float:
    if _PY_GLOBAL_NNUE is None:
        if not ensure_default_nnue_loaded():
            return 0.0
    return _PY_GLOBAL_NNUE.evaluate(state, seat) if _PY_GLOBAL_NNUE is not None else 0.0


# ------------------------------------------------------- 62ch 批量特征提取与 QAT 训练器

def _build_camp_neighbor_mask() -> np.ndarray:
    mask = np.zeros((10, 60), dtype=bool)
    for ci, cpos in enumerate(CAMP_POSITIONS):
        for nr, nc in NEIGHBORS[cpos]:
            mask[ci, nr * COLS + nc] = True
    return mask


_CAMP_NB_MASK = _build_camp_neighbor_mask()


def extract_nnue_dense_from_62ch(
    states_62ch: np.ndarray,
    is_seat_turn: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """向量化从 `[N, 62, 12, 5]` 纯公共态张量提取双视角 `(X_us, X_them)` 二值矩阵 `[N, 1648]`（uint8）。"""
    n = states_62ch.shape[0]
    flat = states_62ch.reshape(n, states_62ch.shape[1], 60)

    # [N, 12, 60] -> transpose [N, 60, 12] -> reshape [N, 720]
    rev_u_grid = (flat[:, 0:12, :] > 0.5).transpose(0, 2, 1)      # [N, 60, 12]
    rev_t_grid = (flat[:, 12:24, :] > 0.5).transpose(0, 2, 1)     # [N, 60, 12]
    hid_grid = (flat[:, 24, :] > 0.5)                             # [N, 60]

    rev_u_cnt = rev_u_grid.sum(axis=1).astype(np.int32)           # [N, 12]
    rev_t_cnt = rev_t_grid.sum(axis=1).astype(np.int32)           # [N, 12]

    rem_u_cnt = np.rint(flat[:, 38:50, 0] * RANK_COMP_ARR[None, :]).astype(np.int32)
    rem_t_cnt = np.rint(flat[:, 50:62, 0] * RANK_COMP_ARR[None, :]).astype(np.int32)
    rem_u_cnt = np.clip(rem_u_cnt, 0, RANK_COMP_ARR[None, :])
    rem_t_cnt = np.clip(rem_t_cnt, 0, RANK_COMP_ARR[None, :])

    alive_u_cnt = np.clip(rev_u_cnt + rem_u_cnt, 0, RANK_COMP_ARR[None, :])
    alive_t_cnt = np.clip(rev_t_cnt + rem_t_cnt, 0, RANK_COMP_ARR[None, :])

    hid_cnt = hid_grid.sum(axis=1).astype(np.int32)
    quiet_cnt = np.rint(flat[:, 31, 0] * 70.0).astype(np.int32)

    # 移动明子掩码 [N, 60]（排除 LEI=10, QI=11）
    mob_u_cell = rev_u_grid[:, :, :10].any(axis=2)                # [N, 60]
    mob_t_cell = rev_t_grid[:, :, :10].any(axis=2)                # [N, 60]
    occ_cell = rev_u_grid.any(axis=2) | rev_t_grid.any(axis=2) | hid_grid

    def _build_side(
        self_grid: np.ndarray,
        opp_grid: np.ndarray,
        alive_s: np.ndarray,
        alive_o: np.ndarray,
        rem_s: np.ndarray,
        rev_s: np.ndarray,
        rev_o: np.ndarray,
        mob_s_cell: np.ndarray,
        mob_o_cell: np.ndarray,
        turn_flag: bool,
    ) -> np.ndarray:
        x = np.zeros((n, NNUE_INPUT_DIM), dtype=np.uint8)
        x[:, 0:720] = self_grid.reshape(n, 720)
        x[:, 720:1440] = opp_grid.reshape(n, 720)
        x[:, 1440:1500] = hid_grid

        ar = np.arange(n)
        for k in range(12):
            x[ar, 1500 + k * 4 + np.minimum(3, alive_s[:, k])] = 1
            x[ar, 1548 + k * 4 + np.minimum(3, rem_s[:, k])] = 1

        for ci, cidx in enumerate(CAMP_INDICES):
            occ_self = self_grid[:, cidx, :].any(axis=1)
            x[occ_self, 1596 + ci * 2] = 1
            empty_c = ~occ_cell[:, cidx]
            nb_m = _CAMP_NB_MASK[ci]
            contested = empty_c & mob_s_cell[:, nb_m].any(axis=1) & mob_o_cell[:, nb_m].any(axis=1)
            x[contested, 1596 + ci * 2 + 1] = 1

        hb = np.zeros(n, dtype=np.int32)
        for thresh, val in ((0, 0), (2, 1), (5, 2), (10, 3), (16, 4), (24, 5), (32, 6), (40, 7)):
            pass
        hb = np.select(
            [hid_cnt <= 0, hid_cnt <= 2, hid_cnt <= 5, hid_cnt <= 10,
             hid_cnt <= 16, hid_cnt <= 24, hid_cnt <= 32, hid_cnt <= 40],
            [0, 1, 2, 3, 4, 5, 6, 7],
            default=8,
        )
        qb = np.select(
            [quiet_cnt <= 4, quiet_cnt <= 14, quiet_cnt <= 29, quiet_cnt <= 44, quiet_cnt <= 59],
            [0, 1, 2, 3, 4],
            default=5,
        )
        x[ar, 1616 + hb] = 1
        x[ar, 1625 + qb] = 1
        _ = turn_flag  # 严格 Turn-Invariant，与 C++ extract_both_perspectives_fast 保持逐位对齐

        opp_flag_rev = rev_o[:, R_QI] > 0
        x[alive_s[:, R_SI] > alive_o[:, R_SI], 1632] = 1
        x[(alive_s[:, R_SI] > 0) & (alive_o[:, R_ZHA] == 0), 1633] = 1
        x[(alive_s[:, R_JUN] > 0) & (alive_o[:, R_SI] == 0) & (alive_o[:, R_ZHA] == 0), 1634] = 1
        x[(alive_s[:, R_GONG] > 0) & (alive_o[:, R_GONG] == 0), 1635] = 1
        x[(alive_s[:, R_GONG] == 0) & (alive_o[:, R_LEI] > 0), 1636] = 1
        x[opp_flag_rev, 1637] = 1
        x[opp_flag_rev & (alive_o[:, R_LEI] == 0), 1638] = 1
        x[opp_flag_rev & (alive_s[:, R_GONG] > 0), 1639] = 1

        mob_s = rev_s[:, :10].sum(axis=1)
        mob_o = rev_o[:, :10].sum(axis=1)
        mob_b = np.clip((mob_s - mob_o) + 3, 0, 7)
        x[ar, 1640 + mob_b] = 1
        return x

    x_us = _build_side(
        rev_u_grid, rev_t_grid, alive_u_cnt, alive_t_cnt, rem_u_cnt,
        rev_u_cnt, rev_t_cnt, mob_u_cell, mob_t_cell, is_seat_turn,
    )
    x_them = _build_side(
        rev_t_grid, rev_u_grid, alive_t_cnt, alive_u_cnt, rem_t_cnt,
        rev_t_cnt, rev_u_cnt, mob_t_cell, mob_u_cell, not is_seat_turn,
    )
    return x_us, x_them


def eval_expert_from_62ch_batch(states_62ch: np.ndarray) -> np.ndarray:
    """从 `[N, 62, 12, 5]` 纯公共态张量重建紧凑字节流并调用 C++ `eval_expert_cpp`（纯手工基线 `nnue_weight=0`）。"""
    from .config import EvalWeights
    from .core_bridge import HAS_CPP_CORE, junqi_core, make_cpp_weights

    if not HAS_CPP_CORE:
        raise RuntimeError("需要已编译的 junqi_core 以高速批量评估 62ch 专家分")

    base_w = EvalWeights(nnue_weight=0.0)
    cpp_w = make_cpp_weights(base_w)

    n = states_62ch.shape[0]
    flat = states_62ch.reshape(n, states_62ch.shape[1], 60)
    rev_u = (flat[:, 0:12, :] > 0.5)
    rev_t = (flat[:, 12:24, :] > 0.5)
    hid = (flat[:, 24, :] > 0.5)

    # 构建 board_bytes [N, 60]: us 映射为 RED(0), them 映射为 BLUE(1)
    board_arr = np.zeros((n, 60), dtype=np.uint8)
    # 暗子占位（revealed=0，随便赋 GONG=5）
    board_arr[hid] = 5
    for k in range(12):
        rv = int(RANK_VAL_ARR[k])
        board_arr[rev_u[:, k, :]] = rv | 0x40
        board_arr[rev_t[:, k, :]] = rv | 0x20 | 0x40

    rev_u_cnt = rev_u.sum(axis=2).astype(np.int32)
    rev_t_cnt = rev_t.sum(axis=2).astype(np.int32)
    rem_u_cnt = np.clip(np.rint(flat[:, 38:50, 0] * RANK_COMP_ARR[None, :]).astype(np.int32), 0, RANK_COMP_ARR[None, :])
    rem_t_cnt = np.clip(np.rint(flat[:, 50:62, 0] * RANK_COMP_ARR[None, :]).astype(np.int32), 0, RANK_COMP_ARR[None, :])
    dead_u_cnt = np.clip(RANK_COMP_ARR[None, :] - rev_u_cnt - rem_u_cnt, 0, RANK_COMP_ARR[None, :])
    dead_t_cnt = np.clip(RANK_COMP_ARR[None, :] - rev_t_cnt - rem_t_cnt, 0, RANK_COMP_ARR[None, :])

    quiet_arr = np.rint(flat[:, 31, 0] * 70.0).astype(np.int32)
    ply_arr = np.rint(flat[:, 32, 0] * 1000.0).astype(np.int32)

    out_scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        b_bytes = board_arr[i].tobytes()
        d_list = []
        for k in range(12):
            rv = int(RANK_VAL_ARR[k])
            if dead_u_cnt[i, k] > 0:
                d_list.extend([rv] * int(dead_u_cnt[i, k]))
            if dead_t_cnt[i, k] > 0:
                d_list.extend([rv | 0x20] * int(dead_t_cnt[i, k]))
        d_bytes = bytes(d_list)
        out_scores[i] = float(
            junqi_core.eval_expert_cpp(
                b_bytes, d_bytes, 0, int(ply_arr[i]), int(quiet_arr[i]),
                0, 1, True, True, False, 70, 0, cpp_w, False,
            )
        )
    return out_scores


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


class _FloorSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.floor(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


class TorchDualPerspectiveNNUE(nn.Module):
    """带直通量化感知（QAT-STE）的双视角反对称 PyTorch NNUE 训练模型。"""

    def __init__(self, input_dim: int = NNUE_INPUT_DIM, h1: int = NNUE_H1, h2: int = NNUE_H2):
        super().__init__()
        self.input_dim = input_dim
        self.h1 = h1
        self.h2 = h2

        self.w1 = nn.Parameter(torch.empty(input_dim, h1))
        self.b1 = nn.Parameter(torch.zeros(h1))
        self.w2 = nn.Parameter(torch.empty(h2, h1 * 2))
        self.b2 = nn.Parameter(torch.zeros(h2))
        self.w_out = nn.Parameter(torch.empty(h2))

        nn.init.normal_(self.w1, mean=0.0, std=0.04)
        nn.init.constant_(self.b1, 0.10)
        nn.init.kaiming_normal_(self.w2, nonlinearity="relu")
        self.w2.data.mul_(0.35)
        nn.init.normal_(self.w_out, mean=0.0, std=1.5)

    def forward(
        self,
        x_us: torch.Tensor,
        x_them: torch.Tensor,
        qat: bool = True,
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        if qat:
            w1_q = _RoundSTE.apply(self.w1.clamp(-255.0 / NNUE_QA, 255.0 / NNUE_QA) * NNUE_QA) / NNUE_QA
            b1_q = _RoundSTE.apply(self.b1.clamp(-255.0 / NNUE_QA, 255.0 / NNUE_QA) * NNUE_QA) / NNUE_QA
            w2_q = _RoundSTE.apply(self.w2.clamp(-511.0 / NNUE_QB, 511.0 / NNUE_QB) * NNUE_QB) / NNUE_QB
            b2_q = _RoundSTE.apply(self.b2.clamp(-8.0, 8.0) * (NNUE_QA * NNUE_QB)) / (NNUE_QA * NNUE_QB)
            wo_q = _RoundSTE.apply(self.w_out.clamp(-250.0, 250.0) * NNUE_QO) / NNUE_QO
        else:
            w1_q, b1_q, w2_q, b2_q, wo_q = self.w1, self.b1, self.w2, self.b2, self.w_out

        a1_u = (F.linear(x_us, w1_q.t(), b1_q)).clamp(0.0, 1.0)
        a1_t = (F.linear(x_them, w1_q.t(), b1_q)).clamp(0.0, 1.0)
        if self.training and dropout_p > 0.0:
            # 使用相同对称掩码或独立丢弃防神经元共适应（eval 时恒为 0）
            a1_u = F.dropout(a1_u, p=dropout_p, training=True)
            a1_t = F.dropout(a1_t, p=dropout_p, training=True)

        h2_u = F.linear(torch.cat([a1_u, a1_t], dim=-1), w2_q, b2_q)
        h2_t = F.linear(torch.cat([a1_t, a1_u], dim=-1), w2_q, b2_q)
        if qat:
            # 模拟 C++ `(b2 + dot) >> 6` 整数右移截断语义
            z_u = (_FloorSTE.apply(h2_u * NNUE_QA) / NNUE_QA).clamp(0.0, 1.0)
            z_t = (_FloorSTE.apply(h2_t * NNUE_QA) / NNUE_QA).clamp(0.0, 1.0)
        else:
            z_u = h2_u.clamp(0.0, 1.0)
            z_t = h2_t.clamp(0.0, 1.0)

        delta = torch.matmul(z_u - z_t, wo_q)
        return delta.clamp(-NNUE_CLIP_ABS, NNUE_CLIP_ABS)

    @torch.no_grad()
    def export_quantized(self) -> QuantizedNNUE:
        w1_i16 = torch.round(self.w1.detach().cpu().clamp(-255.0 / NNUE_QA, 255.0 / NNUE_QA) * NNUE_QA).to(torch.int16).numpy()
        b1_i16 = torch.round(self.b1.detach().cpu().clamp(-255.0 / NNUE_QA, 255.0 / NNUE_QA) * NNUE_QA).to(torch.int16).numpy()
        w2_i16 = torch.round(self.w2.detach().cpu().clamp(-511.0 / NNUE_QB, 511.0 / NNUE_QB) * NNUE_QB).to(torch.int16).numpy()
        b2_i32 = torch.round(self.b2.detach().cpu().clamp(-8.0, 8.0) * (NNUE_QA * NNUE_QB)).to(torch.int32).numpy()
        wo_i16 = torch.round(self.w_out.detach().cpu().clamp(-250.0, 250.0) * NNUE_QO).to(torch.int16).numpy()
        return QuantizedNNUE(w1_i16, b1_i16, w2_i16, b2_i32, wo_i16)
