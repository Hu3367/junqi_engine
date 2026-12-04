"""V6 显式纯公共铁道/行营一步交战攻防图谱（12 通道扩展：`62ch -> 74ch`）。

阶段归属：P2 / P3（V6 空间几何归纳偏置升级，根治 0-ply 裸网铁道视线盲区与无掩护送子）
遵守基线：AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2

核心铁律：
1. 100% 纯公共信息：严格仅读取 `x[:, 0:25]`（己方明子 `0..11`、敌方明子 `12..23`、未翻暗子位置掩码 `24`）
   与 `x[:, 38:62]`（双方剩余暗池公共记牌比），严禁触碰任何未翻暗子真实底牌；
2. 物理规则精确对齐：
   - 非工兵铁道直通射线严格受路径任意棋子（明子/暗子）与前线山界 `CROSS_BLOCKED` 阻断；
   - 工兵全铁道拐弯连通域严格按空铁道传递闭包（`can_fly_over_pieces=False`）阻断；
   - 大本营锁死（`hq_locks_pieces=True`）棋子不向外投射火力；已占行营绝对免战（受攻威胁恒为 `0.0`）；
3. NumPy 单态/批处理与 PyTorch CPU/CUDA 张量双实现逐位对齐（`max_abs_diff < 1e-6`），所有通道严格有界于 `[0.0, 1.0]`。

新增 12 个通道定义（`ch 62..73`）：
  - `ch 62` (`my_max_reach_power`)     : 我方明子一步合法可达该格的最大战力 `[0, 1]`
  - `ch 63` (`opp_max_threat_power`)   : 敌方明子一步合法可达/打击该格的最大威胁战力 `[0, 1]`
  - `ch 64` (`my_bomb_or_gong_reach`)  : 我方明炸弹一步可达 (`1.0`) / 明工兵一步可达 (`0.5`)
  - `ch 65` (`opp_bomb_or_gong_threat`): 敌方明炸弹一步威胁 (`1.0`) / 明工兵一步威胁 (`0.5`)
  - `ch 66` (`winning_capture_targets`): 敌方明子格中可被我方一步净赚吃掉（含工兵排雷/炸弹轰司军/拔旗）的收益强度 `[0, 1]`
  - `ch 67` (`our_hanging_pieces`)     : 我方明子格中正暴露于敌方一步净赚吃子/炸司军威胁下的悬子告警 `[0, 1]`
  - `ch 68` (`unsafe_landing_zone`)    : 空非营格受敌一步火力覆盖的送子禁区强度（空行营免战恒为 `0.0`）`[0, 1]`
  - `ch 69` (`trade_and_camp_contest`) : 同级兑子/炸弹对峙格 (`0.75`) 与双方均可一步抢占的空行营争夺格 (`1.0`)
  - `ch 70` (`my_sapper_corridor`)     : 我方明工兵 1~2 步安全铁道/公路破阵可达走廊 `[0, 1]`
  - `ch 71` (`opp_sapper_corridor`)    : 敌方明工兵 1~2 步安全铁道/公路渗透走廊 `[0, 1]`
  - `ch 72` (`low_mobility_pin_alert`) : 场上双方可动明子的受困/逼兑紧迫度 `max(0, 1 - safe_moves / 3)`（`0` 逃路闷杀=`1.0`）
  - `ch 73` (`dark_hazard_adjacency`)  : 未翻暗子格邻接敌方明子最大战力热度（辅助残池风险翻牌判断）`[0, 1]`
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from .rules import CAMPS, COLS, CROSS_BLOCKED, DIRS, HQS, NEIGHBORS, ROWS, in_board, is_rail

NUM_V6_EXTRA_CHANNELS = 12
NUM_CHANNELS_V6 = 62 + NUM_V6_EXTRA_CHANNELS  # 74

# 10 种可动军衔归一化战力: SI(0), JUN(1), SHI(2), LV(3), TUAN(4), YING(5), LIAN(6), PAI(7), GONG(8), ZHA(9)
_RANK_POWER_10 = np.array(
    [1.00, 0.87, 0.74, 0.62, 0.50, 0.40, 0.30, 0.20, 0.12, 0.92],
    dtype=np.float32,
)
_REG_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 9]  # 非工兵可动军衔在 0..11 中的下标


def _build_static_v6_tables() -> Dict[str, np.ndarray]:
    n_cells = ROWS * COLS
    road_adj = np.zeros((n_cells, n_cells), dtype=np.float32)
    camp_mask = np.zeros(n_cells, dtype=np.float32)
    hq_mask = np.zeros(n_cells, dtype=np.float32)
    rail_cells = []

    for r in range(ROWS):
        for c in range(COLS):
            idx = r * COLS + c
            pos = (r, c)
            if pos in CAMPS:
                camp_mask[idx] = 1.0
            if pos in HQS:
                hq_mask[idx] = 1.0
            if is_rail(pos):
                rail_cells.append(idx)
            for nr, nc in NEIGHBORS[pos]:
                road_adj[idx, nr * COLS + nc] = 1.0

    r32 = np.array(rail_cells, dtype=np.int64)
    n_rail = len(r32)
    cell_to_r32 = {int(c_idx): i for i, c_idx in enumerate(r32)}
    rail_adj_32 = np.zeros((n_rail, n_rail), dtype=np.float32)
    for ui, c_idx in enumerate(r32):
        r, c = divmod(int(c_idx), COLS)
        pos = (r, c)
        for dr, dc in DIRS.values():
            np_pos = (r + dr, c + dc)
            if not in_board(np_pos) or not is_rail(np_pos):
                continue
            if frozenset((pos, np_pos)) in CROSS_BLOCKED:
                continue
            n_idx = np_pos[0] * COLS + np_pos[1]
            vi = cell_to_r32.get(n_idx)
            if vi is not None and vi != ui:
                rail_adj_32[ui, vi] = 1.0

    # 预计算全部空盘直线铁道有序格对 (src, dst) 及其严格中间阻挡格掩码 [K, 60]
    src_list = []
    dst_list = []
    between_rows = []
    for src in range(n_cells):
        sr, sc = divmod(src, COLS)
        s_pos = (sr, sc)
        if not is_rail(s_pos):
            continue
        for dr, dc in DIRS.values():
            path = []
            cur = s_pos
            while True:
                nxt = (cur[0] + dr, cur[1] + dc)
                if not in_board(nxt) or not is_rail(nxt):
                    break
                if frozenset((cur, nxt)) in CROSS_BLOCKED:
                    break
                dst = nxt[0] * COLS + nxt[1]
                btw = np.zeros(n_cells, dtype=np.float32)
                for mid in path:
                    btw[mid] = 1.0
                src_list.append(src)
                dst_list.append(dst)
                between_rows.append(btw)
                path.append(dst)
                cur = nxt

    straight_src = np.array(src_list, dtype=np.int64)
    straight_dst = np.array(dst_list, dtype=np.int64)
    straight_between = np.stack(between_rows, axis=0).astype(np.float32)

    # 10x12 净赚吃子收益矩阵 BEAT_MAT (att in 0..9, def in 0..11) 与兑子矩阵 TRADE_MAT
    victim_val = np.array(
        [1.00, 0.88, 0.72, 0.60, 0.48, 0.38, 0.30, 0.24, 0.68, 0.75, 0.82, 1.00],
        dtype=np.float32,
    )
    beat_no_flag = np.zeros((10, 12), dtype=np.float32)
    beat_flag_col = np.zeros(10, dtype=np.float32)
    trade_mat = np.zeros((10, 12), dtype=np.float32)

    for att in range(8):  # SI(0)..PAI(7)
        for df in range(att + 1, 9):  # 严格大于更低军衔（含吃工兵 8）
            beat_no_flag[att, df] = victim_val[df]
        trade_mat[att, att] = 0.75
        trade_mat[att, 9] = 0.75  # 撞敌炸弹同尽
        beat_flag_col[att] = 1.00

    # 工兵 GONG(8)：专克地雷 LEI(10) 与拔旗 QI(11)
    beat_no_flag[8, 10] = 0.92
    beat_flag_col[8] = 1.00
    trade_mat[8, 8] = 0.75
    trade_mat[8, 9] = 0.75

    # 炸弹 ZHA(9)：轰敌司令 SI(0) / 军长 JUN(1) 记高价值威慑，轰中小子记同尽对峙
    beat_no_flag[9, 0] = 0.95
    beat_no_flag[9, 1] = 0.78
    beat_flag_col[9] = 0.90
    for df in range(2, 11):
        trade_mat[9, df] = 0.75

    # 10x12 被守方严格反杀矩阵 LOSE_MAT (att in 0..9 踏入敌明子格或被敌明子反吃)
    # 用于精确判定移动棋子的“安全/不吃亏”一步逃生格数 (ch 72)
    movable_cell = (1.0 - hq_mask).astype(np.float32)

    return {
        "road_adj": road_adj,
        "camp_mask": camp_mask,
        "hq_mask": hq_mask,
        "movable_cell": movable_cell,
        "r32": r32,
        "rail_adj_32": rail_adj_32,
        "straight_src": straight_src,
        "straight_dst": straight_dst,
        "straight_between": straight_between,
        "rank_power_10": _RANK_POWER_10,
        "beat_no_flag": beat_no_flag,
        "beat_flag_col": beat_flag_col,
        "trade_mat": trade_mat,
    }


_STATIC_NP = _build_static_v6_tables()
_STATIC_TORCH_CACHE: Dict[Tuple[torch.device, torch.dtype], Dict[str, torch.Tensor]] = {}


def _get_torch_tables(device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    key = (device, dtype)
    cached = _STATIC_TORCH_CACHE.get(key)
    if cached is not None:
        return cached
    t_dict: Dict[str, torch.Tensor] = {}
    for k, arr in _STATIC_NP.items():
        if arr.dtype == np.int64:
            t_dict[k] = torch.from_numpy(arr).to(device=device, dtype=torch.long)
        else:
            t_dict[k] = torch.from_numpy(arr).to(device=device, dtype=dtype)
    t_dict["eye_32"] = torch.eye(len(_STATIC_NP["r32"]), device=device, dtype=dtype)
    t_dict["reg_idx"] = torch.tensor(_REG_IDX, device=device, dtype=torch.long)
    _STATIC_TORCH_CACHE[key] = t_dict
    return t_dict


def compute_v6_tactical_planes_torch(x: torch.Tensor) -> torch.Tensor:
    """从 `[B, C, 12, 5]` (`C >= 30`) 纯公共张量批量计算 `[B, 12, 12, 5]` V6 显式攻防平面。"""
    b, c, h, w = x.shape
    tb = _get_torch_tables(x.device, x.dtype)
    n_cells = h * w

    flat25 = x[:, :25].reshape(b, 25, n_cells)
    my_p = (flat25[:, 0:12, :] > 0.5).to(x.dtype)
    op_p = (flat25[:, 12:24, :] > 0.5).to(x.dtype)
    hid = (flat25[:, 24, :] > 0.5).to(x.dtype)

    my_any = my_p.sum(dim=1).clamp(0.0, 1.0)
    op_any = op_p.sum(dim=1).clamp(0.0, 1.0)
    occ = (my_any + op_any + hid).clamp(0.0, 1.0)

    camp_m = tb["camp_mask"]                  # [60]
    mov_cell = tb["movable_cell"]             # [60]
    road_adj = tb["road_adj"]                 # [60, 60]
    occ_camp = camp_m.unsqueeze(0) * occ      # [B, 60]

    # 1. 直线铁道阻挡感知可达矩阵 [B, 60, 60]
    unblocked = (torch.matmul(occ, tb["straight_between"].t()) < 0.5).to(x.dtype)  # [B, K]
    straight_reach = x.new_zeros((b, n_cells, n_cells))
    straight_reach[:, tb["straight_src"], tb["straight_dst"]] = unblocked

    # 2. 工兵拐弯铁道空路传递闭包可达矩阵 [B, 60, 60] (2^5 = 32 步精确闭包，不可越子)
    r32 = tb["r32"]
    a32 = tb["rail_adj_32"]                   # [32, 32]
    e32 = 1.0 - occ.index_select(1, r32)      # [B, 32] 空铁道格掩码
    c32 = tb["eye_32"].unsqueeze(0) * e32.unsqueeze(-1) + a32.unsqueeze(0) * (
        e32.unsqueeze(-1) * e32.unsqueeze(-2)
    )
    for _ in range(5):
        c32 = torch.bmm(c32, c32).clamp(max=1.0)
    a32_b = a32.unsqueeze(0).expand(b, -1, -1)
    sap32 = (a32_b + torch.bmm(torch.bmm(a32_b, c32), a32_b)).clamp(max=1.0)
    sap32 = sap32 * (1.0 - tb["eye_32"].unsqueeze(0))
    sapper_reach = x.new_zeros((b, n_cells, n_cells))
    r32_row = r32.unsqueeze(1).expand(-1, r32.shape[0])
    r32_col = r32.unsqueeze(0).expand(r32.shape[0], -1)
    sapper_reach[:, r32_row, r32_col] = sap32

    reach_reg = (road_adj.unsqueeze(0) + straight_reach).clamp(max=1.0) * mov_cell.view(1, n_cells, 1)
    reach_sap = (road_adj.unsqueeze(0) + sapper_reach).clamp(max=1.0) * mov_cell.view(1, n_cells, 1)

    can_enter_my = (1.0 - my_any) * (1.0 - occ_camp)
    can_enter_op = (1.0 - op_any) * (1.0 - occ_camp)

    reg_idx = tb["reg_idx"]
    my_reg_arr = torch.bmm(my_p.index_select(1, reg_idx), reach_reg).clamp(max=1.0)
    my_sap_arr = torch.bmm(my_p[:, 8:9, :], reach_sap).clamp(max=1.0)
    my_arr = torch.cat([my_reg_arr[:, :8, :], my_sap_arr, my_reg_arr[:, 8:9, :]], dim=1) * can_enter_my.unsqueeze(1)

    op_reg_arr = torch.bmm(op_p.index_select(1, reg_idx), reach_reg).clamp(max=1.0)
    op_sap_arr = torch.bmm(op_p[:, 8:9, :], reach_sap).clamp(max=1.0)
    op_arr = torch.cat([op_reg_arr[:, :8, :], op_sap_arr, op_reg_arr[:, 8:9, :]], dim=1) * can_enter_op.unsqueeze(1)

    rp10 = tb["rank_power_10"].view(1, 10, 1)
    p62_my_reach = (my_arr * rp10).amax(dim=1)
    p63_op_threat = (op_arr * rp10).amax(dim=1)
    p64_my_nuke_gong = torch.maximum(my_arr[:, 9, :], 0.5 * my_arr[:, 8, :])
    p65_op_nuke_gong = torch.maximum(op_arr[:, 9, :], 0.5 * op_arr[:, 8, :])

    # 旗可拔门控：敌方地雷（明雷 ch22 + 暗池雷 ch60）全部阵亡时扛旗解锁
    if c >= 62:
        op_lei_alive = op_p[:, 10, :].sum(dim=1) + x[:, 60, 0, 0] * 3.0
        my_lei_alive = my_p[:, 10, :].sum(dim=1) + x[:, 48, 0, 0] * 3.0
    else:
        op_lei_alive = op_p[:, 10, :].sum(dim=1)
        my_lei_alive = my_p[:, 10, :].sum(dim=1)
    op_flag_open = (op_lei_alive < 0.05).to(x.dtype)
    my_flag_open = (my_lei_alive < 0.05).to(x.dtype)

    beat_nf = tb["beat_no_flag"]          # [10, 12]
    beat_fc = tb["beat_flag_col"]         # [10]
    non_camp_occ = (1.0 - occ_camp).unsqueeze(1)

    # ch 66: 我方一步净赚白吃敌明子格
    my_beat_per_def = (my_arr.unsqueeze(2) * beat_nf.view(1, 10, 12, 1)).amax(dim=1)  # [B, 12, 60]
    my_flag_hit = (my_arr * beat_fc.view(1, 10, 1)).amax(dim=1) * op_flag_open.unsqueeze(1)
    my_beat_per_def[:, 11, :] = my_flag_hit
    p66_win_cap = (my_beat_per_def * op_p * non_camp_occ).sum(dim=1).clamp(0.0, 1.0)

    # ch 67: 我方暴露悬子告警格
    op_beat_per_def = (op_arr.unsqueeze(2) * beat_nf.view(1, 10, 12, 1)).amax(dim=1)
    op_flag_hit = (op_arr * beat_fc.view(1, 10, 1)).amax(dim=1) * my_flag_open.unsqueeze(1)
    op_beat_per_def[:, 11, :] = op_flag_hit
    p67_hanging = (op_beat_per_def * my_p * non_camp_occ).sum(dim=1).clamp(0.0, 1.0)

    # ch 68: 一步送子禁区（空非营格受敌火力直瞄，空行营免战恒 0.0）
    empty_non_camp = (1.0 - occ) * (1.0 - camp_m.unsqueeze(0))
    p68_unsafe_land = (empty_non_camp * p63_op_threat).clamp(0.0, 1.0)

    # ch 69: 同级兑子/炸弹对峙 + 空行营双边争抢
    tr_mat = tb["trade_mat"].view(1, 10, 12, 1)
    trade_on_op = ((my_arr.unsqueeze(2) * tr_mat).amax(dim=1) * op_p * non_camp_occ).sum(dim=1)
    trade_on_my = ((op_arr.unsqueeze(2) * tr_mat).amax(dim=1) * my_p * non_camp_occ).sum(dim=1)
    empty_camp = camp_m.unsqueeze(0) * (1.0 - occ)
    both_contest_camp = empty_camp * (my_arr.sum(dim=1) > 0.5).to(x.dtype) * (op_arr.sum(dim=1) > 0.5).to(x.dtype)
    p69_trade_contest = torch.maximum(torch.maximum(trade_on_op, trade_on_my), both_contest_camp).clamp(0.0, 1.0)

    # ch 70 & ch 71: 双方工兵 1~2 步安全破阵走廊
    s1_my = my_arr[:, 8, :]  # [B, 60]
    safe_relay_my = s1_my * (1.0 - occ) * (1.0 - empty_non_camp * (p63_op_threat > 0.15).to(x.dtype))
    s2_my = torch.bmm(safe_relay_my.unsqueeze(1), reach_sap).squeeze(1).clamp(max=1.0) * can_enter_my
    p70_my_sap_corr = torch.maximum(s1_my, 0.5 * s2_my)

    s1_op = op_arr[:, 8, :]
    safe_relay_op = s1_op * (1.0 - occ) * (1.0 - empty_non_camp * (p62_my_reach > 0.15).to(x.dtype))
    s2_op = torch.bmm(safe_relay_op.unsqueeze(1), reach_sap).squeeze(1).clamp(max=1.0) * can_enter_op
    p71_op_sap_corr = torch.maximum(s1_op, 0.5 * s2_op)

    # ch 72: 场上可动明子受困/逼兑紧迫度 max(0, 1 - safe_moves / 3.0)
    # 对格 s 上的可动明子：安全空落点 = 空行营 或 敌火力 < 自身战力且无敌炸弹威胁的空非营格，外加一步净赚吃子格
    empty_camp_b = empty_camp.unsqueeze(1)  # [B, 1, 60]
    empty_nc_b = empty_non_camp.unsqueeze(1)
    op_has_zha_t = (op_arr[:, 9:10, :] > 0.5).to(x.dtype)
    my_has_zha_t = (my_arr[:, 9:10, :] > 0.5).to(x.dtype)

    safe_empty_for_my = empty_camp_b + empty_nc_b * (
        (p63_op_threat.unsqueeze(1) <= rp10 + 1e-4).to(x.dtype) * (1.0 - op_has_zha_t)
    )  # [B, 10, 60]
    win_or_safe_my = (safe_empty_for_my + (p66_win_cap.unsqueeze(1) > 0.1).to(x.dtype)).clamp(max=1.0)

    safe_empty_for_op = empty_camp_b + empty_nc_b * (
        (p62_my_reach.unsqueeze(1) <= rp10 + 1e-4).to(x.dtype) * (1.0 - my_has_zha_t)
    )
    win_or_safe_op = (safe_empty_for_op + (p67_hanging.unsqueeze(1) > 0.1).to(x.dtype)).clamp(max=1.0)

    # 统计每个起点 s 的安全去向数：非工兵走 reach_reg.T，工兵走 reach_sap.T
    my_safe_deg_reg = torch.bmm(win_or_safe_my.index_select(1, reg_idx), reach_reg.transpose(1, 2))
    my_safe_deg_sap = torch.bmm(win_or_safe_my[:, 8:9, :], reach_sap.transpose(1, 2))
    my_safe_deg_10 = torch.cat([my_safe_deg_reg[:, :8, :], my_safe_deg_sap, my_safe_deg_reg[:, 8:9, :]], dim=1)

    op_safe_deg_reg = torch.bmm(win_or_safe_op.index_select(1, reg_idx), reach_reg.transpose(1, 2))
    op_safe_deg_sap = torch.bmm(win_or_safe_op[:, 8:9, :], reach_sap.transpose(1, 2))
    op_safe_deg_10 = torch.cat([op_safe_deg_reg[:, :8, :], op_safe_deg_sap, op_safe_deg_reg[:, 8:9, :]], dim=1)

    my_mob_p = my_p[:, :10, :] * mov_cell.view(1, 1, n_cells)
    op_mob_p = op_p[:, :10, :] * mov_cell.view(1, 1, n_cells)
    pin_my = ((1.0 - my_safe_deg_10 / 3.0).clamp(0.0, 1.0) * my_mob_p).sum(dim=1)
    pin_op = ((1.0 - op_safe_deg_10 / 3.0).clamp(0.0, 1.0) * op_mob_p).sum(dim=1)
    p72_pin_alert = (pin_my + pin_op).clamp(0.0, 1.0)

    # ch 73: 未翻暗子格邻接敌明子最大战力风险热度
    op_cell_power = (op_p[:, :10, :] * rp10).amax(dim=1)  # [B, 60]
    # 沿公路邻接传播最大邻格敌战力: max_u (op_cell_power[u] * road_adj[u, t])
    adj_op_max = (op_cell_power.unsqueeze(2) * road_adj.unsqueeze(0)).amax(dim=1)
    p73_dark_hazard = (hid * adj_op_max).clamp(0.0, 1.0)

    planes = torch.stack(
        [
            p62_my_reach,
            p63_op_threat,
            p64_my_nuke_gong,
            p65_op_nuke_gong,
            p66_win_cap,
            p67_hanging,
            p68_unsafe_land,
            p69_trade_contest,
            p70_my_sap_corr,
            p71_op_sap_corr,
            p72_pin_alert,
            p73_dark_hazard,
        ],
        dim=1,
    )
    return planes.reshape(b, NUM_V6_EXTRA_CHANNELS, h, w)


def _compute_v6_single_np(state_62ch: np.ndarray) -> np.ndarray:
    """零 PyTorch 包装开销的纯 NumPy 单局面 `[12, 12, 5]` 极速计算路径（与 Torch 误差 < 1e-6）。"""
    c, h, w = state_62ch.shape
    n_cells = h * w
    tb = _STATIC_NP

    flat25 = state_62ch[:25].reshape(25, n_cells)
    my_p = (flat25[0:12] > 0.5).astype(np.float32)
    op_p = (flat25[12:24] > 0.5).astype(np.float32)
    hid = (flat25[24] > 0.5).astype(np.float32)

    my_any = np.clip(my_p.sum(axis=0), 0.0, 1.0)
    op_any = np.clip(op_p.sum(axis=0), 0.0, 1.0)
    occ = np.clip(my_any + op_any + hid, 0.0, 1.0)

    camp_m = tb["camp_mask"]
    mov_cell = tb["movable_cell"]
    road_adj = tb["road_adj"]
    occ_camp = camp_m * occ

    unblocked = ((occ @ tb["straight_between"].T) < 0.5).astype(np.float32)
    straight_reach = np.zeros((n_cells, n_cells), dtype=np.float32)
    straight_reach[tb["straight_src"], tb["straight_dst"]] = unblocked

    r32 = tb["r32"]
    a32 = tb["rail_adj_32"]
    e32 = 1.0 - occ[r32]
    eye32 = np.eye(len(r32), dtype=np.float32)
    c32 = eye32 * e32[:, None] + a32 * (e32[:, None] * e32[None, :])
    for _ in range(5):
        c32 = np.minimum(1.0, c32 @ c32)
    sap32 = np.minimum(1.0, a32 + (a32 @ c32) @ a32) * (1.0 - eye32)
    sapper_reach = np.zeros((n_cells, n_cells), dtype=np.float32)
    sapper_reach[np.ix_(r32, r32)] = sap32

    reach_reg = np.minimum(1.0, road_adj + straight_reach) * mov_cell[:, None]
    reach_sap = np.minimum(1.0, road_adj + sapper_reach) * mov_cell[:, None]

    can_enter_my = (1.0 - my_any) * (1.0 - occ_camp)
    can_enter_op = (1.0 - op_any) * (1.0 - occ_camp)

    my_reg_arr = np.minimum(1.0, my_p[_REG_IDX] @ reach_reg)
    my_sap_arr = np.minimum(1.0, my_p[8:9] @ reach_sap)
    my_arr = np.concatenate([my_reg_arr[:8], my_sap_arr, my_reg_arr[8:9]], axis=0) * can_enter_my[None, :]

    op_reg_arr = np.minimum(1.0, op_p[_REG_IDX] @ reach_reg)
    op_sap_arr = np.minimum(1.0, op_p[8:9] @ reach_sap)
    op_arr = np.concatenate([op_reg_arr[:8], op_sap_arr, op_reg_arr[8:9]], axis=0) * can_enter_op[None, :]

    rp10 = tb["rank_power_10"][:, None]
    p62 = (my_arr * rp10).max(axis=0)
    p63 = (op_arr * rp10).max(axis=0)
    p64 = np.maximum(my_arr[9], 0.5 * my_arr[8])
    p65 = np.maximum(op_arr[9], 0.5 * op_arr[8])

    if c >= 62:
        op_lei_alive = float(op_p[10].sum() + state_62ch[60, 0, 0] * 3.0)
        my_lei_alive = float(my_p[10].sum() + state_62ch[48, 0, 0] * 3.0)
    else:
        op_lei_alive = float(op_p[10].sum())
        my_lei_alive = float(my_p[10].sum())
    op_flag_open = 1.0 if op_lei_alive < 0.05 else 0.0
    my_flag_open = 1.0 if my_lei_alive < 0.05 else 0.0

    beat_nf = tb["beat_no_flag"][:, :, None]
    beat_fc = tb["beat_flag_col"][:, None]
    non_camp_occ = (1.0 - occ_camp)[None, :]

    my_beat_per_def = (my_arr[:, None, :] * beat_nf).max(axis=0)
    my_beat_per_def[11] = (my_arr * beat_fc).max(axis=0) * op_flag_open
    p66 = np.clip((my_beat_per_def * op_p * non_camp_occ).sum(axis=0), 0.0, 1.0)

    op_beat_per_def = (op_arr[:, None, :] * beat_nf).max(axis=0)
    op_beat_per_def[11] = (op_arr * beat_fc).max(axis=0) * my_flag_open
    p67 = np.clip((op_beat_per_def * my_p * non_camp_occ).sum(axis=0), 0.0, 1.0)

    empty_non_camp = (1.0 - occ) * (1.0 - camp_m)
    p68 = np.clip(empty_non_camp * p63, 0.0, 1.0)

    tr_mat = tb["trade_mat"][:, :, None]
    trade_on_op = ((my_arr[:, None, :] * tr_mat).max(axis=0) * op_p * non_camp_occ).sum(axis=0)
    trade_on_my = ((op_arr[:, None, :] * tr_mat).max(axis=0) * my_p * non_camp_occ).sum(axis=0)
    empty_camp = camp_m * (1.0 - occ)
    both_contest_camp = empty_camp * (my_arr.sum(axis=0) > 0.5).astype(np.float32) * (op_arr.sum(axis=0) > 0.5).astype(np.float32)
    p69 = np.clip(np.maximum(np.maximum(trade_on_op, trade_on_my), both_contest_camp), 0.0, 1.0)

    s1_my = my_arr[8]
    safe_relay_my = s1_my * (1.0 - occ) * (1.0 - empty_non_camp * (p63 > 0.15).astype(np.float32))
    s2_my = np.minimum(1.0, safe_relay_my @ reach_sap) * can_enter_my
    p70 = np.maximum(s1_my, 0.5 * s2_my)

    s1_op = op_arr[8]
    safe_relay_op = s1_op * (1.0 - occ) * (1.0 - empty_non_camp * (p62 > 0.15).astype(np.float32))
    s2_op = np.minimum(1.0, safe_relay_op @ reach_sap) * can_enter_op
    p71 = np.maximum(s1_op, 0.5 * s2_op)

    op_has_zha_t = (op_arr[9:10] > 0.5).astype(np.float32)
    my_has_zha_t = (my_arr[9:10] > 0.5).astype(np.float32)
    safe_empty_for_my = empty_camp[None, :] + empty_non_camp[None, :] * (
        (p63[None, :] <= rp10 + 1e-4).astype(np.float32) * (1.0 - op_has_zha_t)
    )
    win_or_safe_my = np.minimum(1.0, safe_empty_for_my + (p66[None, :] > 0.1).astype(np.float32))

    safe_empty_for_op = empty_camp[None, :] + empty_non_camp[None, :] * (
        (p62[None, :] <= rp10 + 1e-4).astype(np.float32) * (1.0 - my_has_zha_t)
    )
    win_or_safe_op = np.minimum(1.0, safe_empty_for_op + (p67[None, :] > 0.1).astype(np.float32))

    my_safe_deg_reg = win_or_safe_my[_REG_IDX] @ reach_reg.T
    my_safe_deg_sap = win_or_safe_my[8:9] @ reach_sap.T
    my_safe_deg_10 = np.concatenate([my_safe_deg_reg[:8], my_safe_deg_sap, my_safe_deg_reg[8:9]], axis=0)

    op_safe_deg_reg = win_or_safe_op[_REG_IDX] @ reach_reg.T
    op_safe_deg_sap = win_or_safe_op[8:9] @ reach_sap.T
    op_safe_deg_10 = np.concatenate([op_safe_deg_reg[:8], op_safe_deg_sap, op_safe_deg_reg[8:9]], axis=0)

    pin_my = (np.clip(1.0 - my_safe_deg_10 / 3.0, 0.0, 1.0) * (my_p[:10] * mov_cell[None, :])).sum(axis=0)
    pin_op = (np.clip(1.0 - op_safe_deg_10 / 3.0, 0.0, 1.0) * (op_p[:10] * mov_cell[None, :])).sum(axis=0)
    p72 = np.clip(pin_my + pin_op, 0.0, 1.0)

    op_cell_power = (op_p[:10] * rp10).max(axis=0)
    adj_op_max = (op_cell_power[:, None] * road_adj).max(axis=0)
    p73 = np.clip(hid * adj_op_max, 0.0, 1.0)

    return np.stack([p62, p63, p64, p65, p66, p67, p68, p69, p70, p71, p72, p73], axis=0).reshape(
        NUM_V6_EXTRA_CHANNELS, h, w
    )


def compute_v6_tactical_planes_np(states_62ch: np.ndarray) -> np.ndarray:
    """从 `[62, 12, 5]` 或 `[N, 62, 12, 5]` NumPy 数组计算 12 个 V6 攻防通道（单态走零开销纯 NumPy，批处理走 Torch）。"""
    if states_62ch.ndim == 3:
        return _compute_v6_single_np(states_62ch)
    with torch.no_grad():
        t = torch.from_numpy(np.ascontiguousarray(states_62ch, dtype=np.float32))
        return compute_v6_tactical_planes_torch(t).numpy()


def upgrade_62ch_to_74ch_np(states_62ch: np.ndarray, batch_size: int = 2048, device: str | None = None) -> np.ndarray:
    """将 `[N, 62, 12, 5]` 数据集高速无损升级为 `[N, 74, 12, 5]`（GPU 加速，6 万样本 < 1.5s）。"""
    if states_62ch.ndim == 3:
        extra = compute_v6_tactical_planes_np(states_62ch)
        return np.concatenate([states_62ch[:62], extra], axis=0)
    if states_62ch.shape[1] >= NUM_CHANNELS_V6:
        return states_62ch[:, :NUM_CHANNELS_V6].astype(np.float32, copy=False)

    n = len(states_62ch)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = np.empty((n, NUM_CHANNELS_V6, ROWS, COLS), dtype=np.float32)
    out[:, :62] = states_62ch[:, :62]
    with torch.no_grad():
        for s in range(0, n, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(states_62ch[s:s + batch_size, :62], dtype=np.float32)).to(dev)
            ext = compute_v6_tactical_planes_torch(xb).cpu().numpy()
            out[s:s + batch_size, 62:NUM_CHANNELS_V6] = ext
    return out


V8_DYN_EDGE_DIM = 4


def compute_v8_dynamic_edges_torch(x: torch.Tensor) -> torch.Tensor:
    """V8 纯公共态实时盘面战术有向边图 `[B, 60, 60, 4]`（零暗子泄漏、规则精确对齐）。

    4 维有向边特征（对任意格对 `i -> j`，均严格有界于 `[-1.0, 1.0]`）：
      0. `live_straight_rail`: 当前无阻断直线铁道实时通视边（含所有明/暗子遮挡与山界）；
      1. `live_sapper_rail`:   由场上任意明工兵出发的实时空铁道拐弯可达边；
      2. `live_combat_link`:   一步合法交战攻防净收益边（`+` 我方吃/兑敌明子，`-` 敌方威胁我方明子，含行营免战与清雷拔旗门控）；
      3. `live_camp_link`:     一步合法抢占空行营边（`+1` 我方入空营 / `-1` 敌方入空营）及营内据点辐射邻格边（`±0.5`）。
    """
    b, c, h, w = x.shape
    tb = _get_torch_tables(x.device, x.dtype)
    n_cells = h * w

    flat25 = x[:, :25].reshape(b, 25, n_cells)
    my_p = (flat25[:, 0:12, :] > 0.5).to(x.dtype)
    op_p = (flat25[:, 12:24, :] > 0.5).to(x.dtype)
    hid = (flat25[:, 24, :] > 0.5).to(x.dtype)

    my_any = my_p.sum(dim=1).clamp(0.0, 1.0)
    op_any = op_p.sum(dim=1).clamp(0.0, 1.0)
    occ = (my_any + op_any + hid).clamp(0.0, 1.0)

    camp_m = tb["camp_mask"]                  # [60]
    mov_cell = tb["movable_cell"]             # [60]
    road_adj = tb["road_adj"]                 # [60, 60]
    occ_camp = camp_m.unsqueeze(0) * occ      # [B, 60]
    empty_camp = camp_m.unsqueeze(0) * (1.0 - occ)  # [B, 60]

    # 1. 实时无阻断直线铁道边 [B, 60, 60]
    unblocked = (torch.matmul(occ, tb["straight_between"].t()) < 0.5).to(x.dtype)
    straight_reach = x.new_zeros((b, n_cells, n_cells))
    straight_reach[:, tb["straight_src"], tb["straight_dst"]] = unblocked

    # 2. 实时工兵空铁道拐弯可达边 [B, 60, 60]（仅对场上明工兵所在格激活）
    r32 = tb["r32"]
    a32 = tb["rail_adj_32"]
    e32 = 1.0 - occ.index_select(1, r32)
    c32 = tb["eye_32"].unsqueeze(0) * e32.unsqueeze(-1) + a32.unsqueeze(0) * (
        e32.unsqueeze(-1) * e32.unsqueeze(-2)
    )
    for _ in range(5):
        c32 = torch.bmm(c32, c32).clamp(max=1.0)
    a32_b = a32.unsqueeze(0).expand(b, -1, -1)
    sap32 = (a32_b + torch.bmm(torch.bmm(a32_b, c32), a32_b)).clamp(max=1.0)
    sap32 = sap32 * (1.0 - tb["eye_32"].unsqueeze(0))
    sapper_reach = x.new_zeros((b, n_cells, n_cells))
    r32_row = r32.unsqueeze(1).expand(-1, r32.shape[0])
    r32_col = r32.unsqueeze(0).expand(r32.shape[0], -1)
    sapper_reach[:, r32_row, r32_col] = sap32

    any_sap = (my_p[:, 8, :] + op_p[:, 8, :]).clamp(0.0, 1.0) * mov_cell.unsqueeze(0)
    edge_sapper = sapper_reach * any_sap.unsqueeze(2)

    # 3. 实时一步合法交战攻防净收益边 [B, 60, 60]
    reach_reg = (road_adj.unsqueeze(0) + straight_reach).clamp(max=1.0) * mov_cell.view(1, n_cells, 1)
    reach_sap = (road_adj.unsqueeze(0) + sapper_reach).clamp(max=1.0) * mov_cell.view(1, n_cells, 1)

    my_mob_p = my_p[:, :10, :] * mov_cell.view(1, 1, n_cells)
    op_mob_p = op_p[:, :10, :] * mov_cell.view(1, 1, n_cells)
    my_is_sap = my_mob_p[:, 8, :].unsqueeze(2)
    op_is_sap = op_mob_p[:, 8, :].unsqueeze(2)
    my_is_reg = (my_mob_p.sum(dim=1) - my_mob_p[:, 8, :]).clamp(0.0, 1.0).unsqueeze(2)
    op_is_reg = (op_mob_p.sum(dim=1) - op_mob_p[:, 8, :]).clamp(0.0, 1.0).unsqueeze(2)

    my_step_reach = (my_is_reg * reach_reg + my_is_sap * reach_sap).clamp(0.0, 1.0)
    op_step_reach = (op_is_reg * reach_reg + op_is_sap * reach_sap).clamp(0.0, 1.0)

    if c >= 62:
        op_lei_alive = op_p[:, 10, :].sum(dim=1) + x[:, 60, 0, 0] * 3.0
        my_lei_alive = my_p[:, 10, :].sum(dim=1) + x[:, 48, 0, 0] * 3.0
    else:
        op_lei_alive = op_p[:, 10, :].sum(dim=1)
        my_lei_alive = my_p[:, 10, :].sum(dim=1)
    op_flag_open = (op_lei_alive < 0.05).to(x.dtype)
    my_flag_open = (my_lei_alive < 0.05).to(x.dtype)

    # 合并净赚吃子 + 0.55×兑子战果表 [10, 12]
    combat_nf = torch.maximum(tb["beat_no_flag"], 0.55 * tb["trade_mat"])  # [10, 12]
    op_p_eff = op_p.clone()
    op_p_eff[:, 11, :] = op_p[:, 11, :] * op_flag_open.unsqueeze(1)
    my_p_eff = my_p.clone()
    my_p_eff[:, 11, :] = my_p[:, 11, :] * my_flag_open.unsqueeze(1)

    combat_full = combat_nf.clone()
    combat_full[:, 11] = tb["beat_flag_col"]
    cf_b = combat_full.unsqueeze(0).expand(b, -1, -1)  # [B, 10, 12]

    # [B, 60, 10] @ [B, 10, 12] @ [B, 12, 60] -> [B, 60, 60]
    my_payoff = torch.bmm(torch.bmm(my_mob_p.transpose(1, 2), cf_b), op_p_eff)
    op_payoff = torch.bmm(torch.bmm(op_mob_p.transpose(1, 2), cf_b), my_p_eff)
    non_camp_dst = (1.0 - occ_camp).unsqueeze(1)  # [B, 1, 60]
    my_attack_edge = (my_step_reach * my_payoff * non_camp_dst).clamp(0.0, 1.0)
    op_attack_edge = (op_step_reach * op_payoff * non_camp_dst).clamp(0.0, 1.0)
    edge_combat = (my_attack_edge - op_attack_edge).clamp(-1.0, 1.0)

    # 4. 实时一步抢空营 + 营内据点辐射边 [B, 60, 60]
    my_enter_camp = my_step_reach * empty_camp.unsqueeze(1)
    op_enter_camp = op_step_reach * empty_camp.unsqueeze(1)
    my_camp_rad = (my_any * camp_m.unsqueeze(0)).unsqueeze(2) * road_adj.unsqueeze(0)
    op_camp_rad = (op_any * camp_m.unsqueeze(0)).unsqueeze(2) * road_adj.unsqueeze(0)
    edge_camp = (my_enter_camp - op_enter_camp + 0.5 * (my_camp_rad - op_camp_rad)).clamp(-1.0, 1.0)

    return torch.stack([straight_reach, edge_sapper, edge_combat, edge_camp], dim=-1)
