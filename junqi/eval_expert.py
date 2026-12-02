"""专家级军棋翻棋评估函数 (Expert Evaluation for Junqi Fanqi)。

参照计算机暗棋 (Chinese Dark Chess / 半棋) 顶级博弈专家的特征工程体系：
1. 动态子力与制霸矩阵 (Dynamic Dominance): 司令/军长/炸弹/工兵/地雷生存状态联动
2. 棋子机动力与死子惩罚 (Mobility & Trapped Analysis)
3. 行营战术支点与围杀控制 (Camp Tactical Dominance)
4. 暗子局部攻防安全指数 (Flip Safety Index)
5. 死区势能与和棋控制 (Fortress & Draw Energy)
6. 攻防时差与节奏控制 (Tempo Differential)
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from .analysis import fortress_score, is_dead_draw
from .config import EvalWeights
from .rules import (ATTACKER_WINS, BOTH_DIE, CAMPS, COMPOSITION, CROSS_BLOCKED,
                    DEFENDER_WINS, DIRS, HQS, NEIGHBORS, PLAY_POSITIONS,
                    RANK_CN, Rank, battle, in_board, is_camp, is_hq, is_rail,
                    other)

if TYPE_CHECKING:
    from .state import GameState, Piece


# 基础子力标称分（对齐方案 B 百元分制）
DEFAULT_PIECE_VALUES: dict[Rank, float] = {
    Rank.SI: 140.0,
    Rank.JUN: 112.0,
    Rank.SHI: 78.0,
    Rank.LV: 52.0,
    Rank.TUAN: 39.0,
    Rank.YING: 31.0,
    Rank.LIAN: 24.0,
    Rank.PAI: 18.0,
    Rank.GONG: 43.0,
    Rank.ZHA: 58.0,
    Rank.LEI: 30.0,
    Rank.QI: 50.0,
}


def iter_direct_attack_targets(board: dict, pos: tuple[int, int]):
    """枚举 pos 处棋子一步可直接触达的占据格（公路一步 ∪ 铁路四向直线首碰格）。"""
    for np in NEIGHBORS[pos]:
        if np in board:
            yield np
    if is_rail(pos):
        r0, c0 = pos
        for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
            cr, cc = r0, c0
            while True:
                nr, nc = cr + dr, cc + dc
                nxt = (nr, nc)
                if not (0 <= nr < 12 and 0 <= nc < 5) or not is_rail(nxt):
                    break
                if frozenset(((cr, cc), nxt)) in CROSS_BLOCKED:
                    break
                if nxt in board:
                    yield nxt
                    break
                cr, cc = nr, nc


def _get_alive_counts(state: GameState, my: Optional[str] = None) -> tuple[dict[tuple[str, Rank], int], dict[tuple[str, Rank], int]]:
    """统计双方当前存活总数（明子 + 暗子池期望份额 = 初始编制 - 阵亡子）。

    返回: (my_alive, opp_alive) 映射 (color, rank) -> count
    实例缓存：结果仅取决于构造后不可变的 board/dead，按颜色键缓存，
    估值热路径（单局 ~50 万次调用）命中后免重算。
    """
    if my is None:
        my = state.my_color()
    cache = getattr(state, "_alive_counts_cache", None)
    if cache is None:
        cache = {}
        state._alive_counts_cache = cache
    hit = cache.get(my)
    if hit is not None:
        return hit
    opp = other(my) if my else None

    my_counts: dict[tuple[str, Rank], int] = {(my, rk): COMPOSITION[rk] for rk in COMPOSITION} if my else {}
    opp_counts: dict[tuple[str, Rank], int] = {(opp, rk): COMPOSITION[rk] for rk in COMPOSITION} if opp else {}

    # 扣除阵亡子
    for pc in state.dead:
        if my and pc.color == my:
            my_counts[(pc.color, pc.rank)] -= 1
        elif opp and pc.color == opp:
            opp_counts[(pc.color, pc.rank)] -= 1

    cache[my] = (my_counts, opp_counts)
    return my_counts, opp_counts


def evaluate_expert(state: GameState, seat: int, w: Optional[EvalWeights] = None,
                    ignore_rule_draw: bool = False) -> float:
    """专家级公开信息估值函数（seat 视角）。

    严格遵守公共信息边界，综合子力动态制霸、机动力、行营、死区、威胁网络。
    """
    if w is None:
        w = EvalWeights()

    my = state.seat_color.get(seat)
    if my is None:
        # 首翻未定色时，公共局面完全对称
        return 0.0
    opp = other(my)

    # 0. 结构性必和死锁前置断言 (Dead Draw Assertion)
    # 若满足双无工兵死锁、1v1 追逐死锁或拓扑断绝，终局胜负期望严格为 0.0，杜绝虚假分值
    is_draw, _ = is_dead_draw(state, ignore_quiet_limit=ignore_rule_draw)
    if is_draw:
        return 0.0

    # 1. 存活子力统计（用于动态制霸与物质分）
    my_counts, opp_counts = _get_alive_counts(state, my=my)

    revealed_mine: list[tuple[tuple[int, int], Piece]] = []
    revealed_opp: list[tuple[tuple[int, int], Piece]] = []
    # 单趟划分同时聚合梯队制霸所需计数（替代 6 个重复遍历的 any/sum 生成器）
    my_rev_jun = False
    my_rev_zha_cnt = 0
    my_rev_shi = 0
    my_rev_gong_cnt = 0
    opp_rev_jun = False
    opp_rev_zha_cnt = 0
    opp_rev_shi = 0
    opp_rev_gong_cnt = 0
    hidden_total = 0
    my_half_combat_up = 0
    my_half_combat_dn = 0
    opp_half_combat_up = 0
    opp_half_combat_dn = 0

    board_get = state.board.get  # 热循环局部绑定（单局 ~1.5 亿次字典访问）

    for pos, pc in state.board.items():
        if pc.revealed:
            if pc.color == my:
                revealed_mine.append((pos, pc))
                if pc.rank not in (Rank.LEI, Rank.QI):
                    if pos[0] < 6:
                        my_half_combat_up += 1
                    else:
                        my_half_combat_dn += 1
                if pc.rank == Rank.JUN:
                    my_rev_jun = True
                elif pc.rank == Rank.SHI:
                    my_rev_shi += 1
                elif pc.rank == Rank.ZHA:
                    my_rev_zha_cnt += 1
                elif pc.rank == Rank.GONG:
                    my_rev_gong_cnt += 1
            else:
                revealed_opp.append((pos, pc))
                if pc.rank not in (Rank.LEI, Rank.QI):
                    if pos[0] < 6:
                        opp_half_combat_up += 1
                    else:
                        opp_half_combat_dn += 1
                if pc.rank == Rank.JUN:
                    opp_rev_jun = True
                elif pc.rank == Rank.SHI:
                    opp_rev_shi += 1
                elif pc.rank == Rank.ZHA:
                    opp_rev_zha_cnt += 1
                elif pc.rank == Rank.GONG:
                    opp_rev_gong_cnt += 1
        else:
            hidden_total += 1
    my_rev_zha = my_rev_zha_cnt > 0
    opp_rev_zha = opp_rev_zha_cnt > 0

    # 2. 动态制霸系数与物质估值
    # 2.1 司令/军长制霸 (Hegemony)
    opp_has_si = opp_counts.get((opp, Rank.SI), 0) > 0
    my_has_si = my_counts.get((my, Rank.SI), 0) > 0
    opp_has_jun = opp_counts.get((opp, Rank.JUN), 0) > 0
    my_has_jun = my_counts.get((my, Rank.JUN), 0) > 0
    opp_has_zha = opp_counts.get((opp, Rank.ZHA), 0) > 0
    my_has_zha = my_counts.get((my, Rank.ZHA), 0) > 0
    opp_has_gong = opp_counts.get((opp, Rank.GONG), 0) > 0
    my_has_gong = my_counts.get((my, Rank.GONG), 0) > 0

    # 动态子力价值加成 (以配置中的 piece 表为基准，兼顾默认线性表与 APK 等比表)
    my_piece_values = dict(w.piece if w and w.piece else DEFAULT_PIECE_VALUES)
    opp_piece_values = dict(w.piece if w and w.piece else DEFAULT_PIECE_VALUES)

    # 敌方无司令时，我方司令大幅增值且军长称霸
    if not opp_has_si and my_has_si:
        my_piece_values[Rank.SI] += 20.0  # 绝对王者
        if not opp_has_zha:
            my_piece_values[Rank.SI] += 15.0  # 敌无炸弹，司令无解
    if not opp_has_si and not opp_has_jun and my_has_jun:
        my_piece_values[Rank.JUN] += 15.0  # 军长称霸

    # 对称计算敌方制霸
    if not my_has_si and opp_has_si:
        opp_piece_values[Rank.SI] += 20.0
        if not my_has_zha:
            opp_piece_values[Rank.SI] += 15.0
    if not my_has_si and not my_has_jun and opp_has_jun:
        opp_piece_values[Rank.JUN] += 15.0

    # 2.2 二线梯队火力网接管与补偿 (2026-09-06 实证：司令先死逆转胜 50.2%，胜负均等)
    # 当司令阵亡，但拥有盘面已就位参战的军长、师长或炸弹时，二线火力网健全度可对冲单司令制霸劣势
    # （my_rev_* / opp_rev_* 已在明子划分单趟中聚合）
    my_echelon = 0.0
    if not my_has_si and opp_has_si:
        echelon_units = (
            (1.0 if my_rev_jun else 0.0) +
            (0.5 * min(2, my_rev_shi)) +
            (0.8 if my_rev_zha else 0.0)
        )
        my_echelon = min(1.0, echelon_units / 2.0) * getattr(w, "echelon_si_compensation", 18.0)

    opp_echelon = 0.0
    if not opp_has_si and my_has_si:
        opp_echelon_units = (
            (1.0 if opp_rev_jun else 0.0) +
            (0.5 * min(2, opp_rev_shi)) +
            (0.8 if opp_rev_zha else 0.0)
        )
        opp_echelon = min(1.0, opp_echelon_units / 2.0) * getattr(w, "echelon_si_compensation", 18.0)

    base_tbl = w.piece if w and w.piece else DEFAULT_PIECE_VALUES
    _combat_order = (
        Rank.SI, Rank.JUN, Rank.SHI, Rank.LV, Rank.TUAN,
        Rank.YING, Rank.LIAN, Rank.PAI, Rank.GONG, Rank.ZHA,
    )
    base_cmat_my = 0.0
    base_cmat_opp = 0.0
    for rk_c in _combat_order:
        bv_c = float(base_tbl[rk_c])
        base_cmat_my += bv_c * my_counts.get((my, rk_c), 0)
        base_cmat_opp += bv_c * opp_counts.get((opp, rk_c), 0)
    cmat_diff = base_cmat_my - base_cmat_opp
    is_dyn_bomb = bool(getattr(w, "use_dynamic_bomb", False))

    # 敌方工兵全灭时：我方地雷与军旗安全系数飙升（但若我方子力已压倒性占优，护雷价值归零折减，根治为贪护废雷而兑掉活工兵）
    if not opp_has_gong and my_has_gong:
        def_sc_my = (
            max(0.0, min(1.0, 1.0 - (cmat_diff - 60.0) / 60.0))
            if (not is_dyn_bomb and cmat_diff > 60.0)
            else 1.0
        )
        my_piece_values[Rank.LEI] += 15.0 * def_sc_my
        my_piece_values[Rank.QI] += 25.0 * def_sc_my
    elif not my_has_gong and opp_has_gong:
        def_sc_opp = (
            max(0.0, min(1.0, 1.0 - (-cmat_diff - 60.0) / 60.0))
            if (not is_dyn_bomb and -cmat_diff > 60.0)
            else 1.0
        )
        opp_piece_values[Rank.LEI] += 15.0 * def_sc_opp
        opp_piece_values[Rank.QI] += 25.0 * def_sc_opp
    elif not my_has_gong and not opp_has_gong:
        # 双无工兵：地雷与军旗无法移动也无法被拔，纯属死棋，不计入机动进攻物质分
        my_piece_values[Rank.LEI] = 10.0
        opp_piece_values[Rank.LEI] = 10.0
        my_piece_values[Rank.QI] = 10.0
        opp_piece_values[Rank.QI] = 10.0

    # 唯一工兵火种非线性溢价：敌尚存地雷且受扛旗规则约束时，最后 1 枚工兵是唯一拔旗制胜火种（溃败防守方进攻拔旗期权按需折减）
    if state.cfg.flag_needs_mines_cleared or state.cfg.flag_gong_only:
        if my_counts.get((my, Rank.GONG), 0) == 1 and opp_counts.get((opp, Rank.LEI), 0) > 0:
            atk_sc_my = (
                max(0.20, min(1.0, 1.0 - (-cmat_diff - 60.0) / 80.0))
                if (not is_dyn_bomb and -cmat_diff > 60.0)
                else 1.0
            )
            my_piece_values[Rank.GONG] += 18.0 * atk_sc_my
        if opp_counts.get((opp, Rank.GONG), 0) == 1 and my_counts.get((my, Rank.LEI), 0) > 0:
            atk_sc_opp = (
                max(0.20, min(1.0, 1.0 - (cmat_diff - 60.0) / 80.0))
                if (not is_dyn_bomb and cmat_diff > 60.0)
                else 1.0
            )
            opp_piece_values[Rank.GONG] += 18.0 * atk_sc_opp

    # 炸弹联动价值：支持原版 APK 动态定价公式 (0x600ca) 或传统定额加成
    if getattr(w, "use_dynamic_bomb", False):
        ratio = getattr(w, "bomb_ratio", 1.0 / 3.0)
        opp_combat_ranks = [rk for (clr, rk), cnt in opp_counts.items()
                            if cnt > 0 and rk not in (Rank.LEI, Rank.QI, Rank.ZHA)]
        if opp_combat_ranks:
            opp_max_rk = max(opp_combat_ranks, key=lambda r: opp_piece_values[r])
            my_piece_values[Rank.ZHA] = opp_piece_values[opp_max_rk] * ratio
        else:
            my_piece_values[Rank.ZHA] = opp_piece_values.get(Rank.PAI, 30.0) * ratio

        my_combat_ranks = [rk for (clr, rk), cnt in my_counts.items()
                           if cnt > 0 and rk not in (Rank.LEI, Rank.QI, Rank.ZHA)]
        if my_combat_ranks:
            my_max_rk = max(my_combat_ranks, key=lambda r: my_piece_values[r])
            opp_piece_values[Rank.ZHA] = my_piece_values[my_max_rk] * ratio
        else:
            opp_piece_values[Rank.ZHA] = my_piece_values.get(Rank.PAI, 30.0) * ratio
    else:
        if opp_has_si or opp_has_jun:
            my_piece_values[Rank.ZHA] += 10.0
        else:
            opp_combat_vals = [opp_piece_values[rk] for (clr, rk), cnt in opp_counts.items()
                               if cnt > 0 and rk not in (Rank.LEI, Rank.QI, Rank.ZHA)]
            cap = (max(opp_combat_vals) if opp_combat_vals else opp_piece_values.get(Rank.PAI, 18.0)) * 0.95
            my_piece_values[Rank.ZHA] = min(my_piece_values[Rank.ZHA], cap)

        if my_has_si or my_has_jun:
            opp_piece_values[Rank.ZHA] += 10.0
        else:
            my_combat_vals = [my_piece_values[rk] for (clr, rk), cnt in my_counts.items()
                              if cnt > 0 and rk not in (Rank.LEI, Rank.QI, Rank.ZHA)]
            cap = (max(my_combat_vals) if my_combat_vals else my_piece_values.get(Rank.PAI, 18.0)) * 0.95
            opp_piece_values[Rank.ZHA] = min(opp_piece_values[Rank.ZHA], cap)

    # 计算存活物质总分 (棋盘明子 + 暗子池期望份额)
    my_material = sum(my_piece_values[rk] * cnt for (clr, rk), cnt in my_counts.items())
    opp_material = sum(opp_piece_values[rk] * cnt for (clr, rk), cnt in opp_counts.items())
    score = my_material - opp_material + (my_echelon - opp_echelon)

    # 2.3 已翻明炸弹活性威慑溢价 + 非对称攻城活工兵火种保护 + 重兵多核围营协同（零和严格反对称）
    if not is_dyn_bomb:
        if my_rev_zha_cnt > 0:
            if opp_has_si or opp_has_jun:
                score += 12.0 * my_rev_zha_cnt
            elif opp_counts.get((opp, Rank.SHI), 0) > 0:
                score += 5.0 * my_rev_zha_cnt
        if opp_rev_zha_cnt > 0:
            if my_has_si or my_has_jun:
                score -= 12.0 * opp_rev_zha_cnt
            elif my_counts.get((my, Rank.SHI), 0) > 0:
                score -= 5.0 * opp_rev_zha_cnt

        adv_my = max(0.0, min(1.0, (cmat_diff - 65.0) / 85.0))
        adv_opp = max(0.0, min(1.0, (-cmat_diff - 65.0) / 85.0))
        if state.cfg.flag_needs_mines_cleared or state.cfg.flag_gong_only:
            if adv_my > 0.0 and opp_counts.get((opp, Rank.LEI), 0) >= 2 and my_rev_gong_cnt >= 1:
                score += 38.0 * adv_my
            if adv_opp > 0.0 and my_counts.get((my, Rank.LEI), 0) >= 2 and opp_rev_gong_cnt >= 1:
                score -= 38.0 * adv_opp

        my_brass_cnt = (
            my_counts.get((my, Rank.SI), 0)
            + my_counts.get((my, Rank.JUN), 0)
            + my_counts.get((my, Rank.SHI), 0)
        )
        opp_brass_cnt = (
            opp_counts.get((opp, Rank.SI), 0)
            + opp_counts.get((opp, Rank.JUN), 0)
            + opp_counts.get((opp, Rank.SHI), 0)
        )
        if adv_my > 0.0 and my_brass_cnt >= 2:
            score += 14.0 * min(2, my_brass_cnt - 1) * adv_my
        if adv_opp > 0.0 and opp_brass_cnt >= 2:
            score -= 14.0 * min(2, opp_brass_cnt - 1) * adv_opp

    # 3. 明子位置与阵型结构特征


    my_unrev_zha = (my_counts.get((my, Rank.ZHA), 0) - my_rev_zha_cnt) > 0
    opp_unrev_zha = (opp_counts.get((opp, Rank.ZHA), 0) - opp_rev_zha_cnt) > 0
    high_nuke_opp = (1 <= hidden_total <= 6) and opp_unrev_zha
    high_nuke_my = (1 <= hidden_total <= 6) and my_unrev_zha

    # 3.1 行营控制与营内围杀（每枚被围敌子仅计一次围杀，杜绝多营叠刷“养肥不吃”假分）
    my_camps = 0
    opp_camps = 0
    my_sieged_opp_mask = 0
    opp_sieged_my_mask = 0
    for pos, pc in revealed_mine:
        if is_camp(pos):
            my_camps += 1
            # 行营绝对保护分：适度控制单营基础分，避免守营强迫症压倒出营吃连/营等实质子力收益
            score += w.camp_occ + 2.0
            in_up = pos[0] < 6
            half_c = my_half_combat_up if in_up else my_half_combat_dn
            center_pos = (3, 2) if in_up else (8, 2)
            if pos == center_pos:
                # 开局孤子过早钻中营会把四角边营全部晾空且零锁口翻棋格，折算枢纽加成；
                # 一旦半场已有第二枚己方机动子接应（腾笼换鸟）或进入中后盘，解锁完整 55% 枢纽加成
                if hidden_total >= 20 and pc.rank not in (Rank.LEI, Rank.QI) and half_c <= 1:
                    empty_corners = sum(
                        1 for np in NEIGHBORS[pos] if is_camp(np) and board_get(np) is None
                    )
                    c_fac = 0.05 if empty_corners >= 4 else (0.25 if empty_corners == 3 else 0.55)
                    score += w.camp_occ * c_fac
                else:
                    score += w.camp_occ * 0.55
            elif (hidden_total >= 20 and pc.rank not in (Rank.LEI, Rank.QI)
                  and board_get(center_pos) is None):
                # 人类正手“占边营做支点 + 锁口翻棋”：中营尚空可随时二段滑入；
                # 零漏口邻格（未翻暗子或已翻己方作战子）一视同仁计分，修复“翻出己子反而因 lock_hidden 减 1 倒扣”的反激励 bug
                lock_ctrl = 0
                for np in NEIGHBORS[pos]:
                    if is_camp(np):
                        continue
                    h = board_get(np)
                    if h is not None and (
                        (not h.revealed)
                        or (h.color == my and h.rank not in (Rank.LEI, Rank.QI))
                    ):
                        if not any(is_camp(c2) and board_get(c2) is None for c2 in NEIGHBORS[np]):
                            lock_ctrl += 1
                score += w.camp_occ * 0.35 + (w.camp_occ * 0.10) * lock_ctrl
            if pc.rank == Rank.ZHA:
                score += 6.0 if (opp_has_si or opp_has_jun) else 4.0  # 炸弹驻营避险（与明炸弹活性溢价协同，总值仍严控低于军长）
            elif pc.rank == Rank.SI and opp_has_zha:
                score += 16.0 if high_nuke_opp else 10.0  # 司令驻营免遭敌炸弹暗算（高密核残池额外避险）
            elif pc.rank == Rank.JUN and (opp_has_zha or opp_has_si):
                score += 9.0 if high_nuke_opp else 6.0   # 军长驻营规避敌司令/炸弹扑杀
            # 行营辐射拓荒与友军联防协同：营内子邻接暗子享 4% 期权，翻出己方机动子享 10% 联防加分
            if pc.rank not in (Rank.LEI, Rank.QI):
                adjacent_hidden = 0
                adjacent_friendly = 0
                for np in NEIGHBORS[pos]:
                    h = board_get(np)
                    if h is not None:
                        if not h.revealed:
                            adjacent_hidden += 1
                        elif h.color == my and h.rank not in (Rank.LEI, Rank.QI):
                            adjacent_friendly += 1
                score += (w.camp_occ * 0.04) * adjacent_hidden + (w.camp_occ * 0.10) * adjacent_friendly
            # 行营围杀压力（按被围敌子去重：营对营仅计上位强子压制；同一枚敌明子被多营包围仅计 1 次）
            for np in NEIGHBORS[pos]:
                e = board_get(np)
                if e is None or not e.revealed or e.color != opp:
                    continue
                res = battle(pc.rank, e.rank)
                if is_camp(np):
                    if res == ATTACKER_WINS:
                        my_sieged_opp_mask |= 1 << (np[0] * 5 + np[1])
                elif res in (ATTACKER_WINS, BOTH_DIE):
                    my_sieged_opp_mask |= 1 << (np[0] * 5 + np[1])
        if is_hq(pos) and pc.rank != Rank.QI and state.cfg.hq_locks_pieces:
            score += w.hq_locked

    for pos, pc in revealed_opp:
        if is_camp(pos):
            opp_camps += 1
            score -= (w.camp_occ + 2.0)
            in_up = pos[0] < 6
            half_c = opp_half_combat_up if in_up else opp_half_combat_dn
            center_pos = (3, 2) if in_up else (8, 2)
            if pos == center_pos:
                if hidden_total >= 20 and pc.rank not in (Rank.LEI, Rank.QI) and half_c <= 1:
                    empty_corners = sum(
                        1 for np in NEIGHBORS[pos] if is_camp(np) and board_get(np) is None
                    )
                    c_fac = 0.05 if empty_corners >= 4 else (0.25 if empty_corners == 3 else 0.55)
                    score -= w.camp_occ * c_fac
                else:
                    score -= w.camp_occ * 0.55
            elif (hidden_total >= 20 and pc.rank not in (Rank.LEI, Rank.QI)
                  and board_get(center_pos) is None):
                lock_ctrl = 0
                for np in NEIGHBORS[pos]:
                    if is_camp(np):
                        continue
                    h = board_get(np)
                    if h is not None and (
                        (not h.revealed)
                        or (h.color == opp and h.rank not in (Rank.LEI, Rank.QI))
                    ):
                        if not any(is_camp(c2) and board_get(c2) is None for c2 in NEIGHBORS[np]):
                            lock_ctrl += 1
                score -= w.camp_occ * 0.35 + (w.camp_occ * 0.10) * lock_ctrl
            if pc.rank == Rank.ZHA:
                score -= 6.0 if (my_has_si or my_has_jun) else 4.0
            elif pc.rank == Rank.SI and my_has_zha:
                score -= 16.0 if high_nuke_my else 10.0
            elif pc.rank == Rank.JUN and (my_has_zha or my_has_si):
                score -= 9.0 if high_nuke_my else 6.0
            if pc.rank not in (Rank.LEI, Rank.QI):
                adjacent_hidden = 0
                adjacent_friendly = 0
                for np in NEIGHBORS[pos]:
                    h = board_get(np)
                    if h is not None:
                        if not h.revealed:
                            adjacent_hidden += 1
                        elif h.color == opp and h.rank not in (Rank.LEI, Rank.QI):
                            adjacent_friendly += 1
                score -= (w.camp_occ * 0.04) * adjacent_hidden + (w.camp_occ * 0.10) * adjacent_friendly
            for np in NEIGHBORS[pos]:
                e = board_get(np)
                if e is None or not e.revealed or e.color != my:
                    continue
                res = battle(pc.rank, e.rank)
                if is_camp(np):
                    if res == ATTACKER_WINS:
                        opp_sieged_my_mask |= 1 << (np[0] * 5 + np[1])
                elif res in (ATTACKER_WINS, BOTH_DIE):
                    opp_sieged_my_mask |= 1 << (np[0] * 5 + np[1])
        if is_hq(pos) and pc.rank != Rank.QI and state.cfg.hq_locks_pieces:
            score -= w.hq_locked

    score += w.camp_siege * (my_sieged_opp_mask.bit_count() - opp_sieged_my_mask.bit_count())

    # 3.1.1 占营比例非线性矩阵增益 (2026-09-06 实证：5:5 38.2% -> 6:4 52.1% -> 7:3 68.4% -> 8:2 83.3%)
    # 结构性矩阵优势要求净胜至少 2 营（对应 6:4 优势），避免单营出现阶跃失真
    net_camps = my_camps - opp_camps
    if abs(net_camps) >= 2:
        sign = 1.0 if net_camps > 0 else -1.0
        k = min(abs(net_camps), 6)
        camp_factor = {2: 1.0, 3: 1.5, 4: 2.2, 5: 2.6, 6: 3.0}.get(k, 3.0)
        score += sign * camp_factor * getattr(w, "camp_matrix_weight", 12.0)

    # 3.2 空行营控制权与中继推进 (空营势能严格折现为实占行营的 15%~25%，且单一明子最多贡献单营控制)
    empty_camps_score = 0.0
    used_my_pieces: set[tuple[int, int]] = set()
    used_opp_pieces: set[tuple[int, int]] = set()
    camps_sorted = sorted(CAMPS, key=lambda c: 0 if c in ((3, 2), (8, 2)) else 1)
    for cp in camps_sorted:
        if cp in state.board:
            continue
        my_reach = []
        opp_reach = []
        # 1 步直达控制 (营内子已有驻营加分，排除跨营重复计算)
        for np_ in NEIGHBORS[cp]:
            if is_camp(np_):
                continue
            e = board_get(np_)
            if e is not None and e.revealed and e.rank not in (Rank.LEI, Rank.QI):
                if e.color == my and np_ not in used_my_pieces:
                    my_reach.append((np_, e))
                elif e.color == opp and np_ not in used_opp_pieces:
                    opp_reach.append((np_, e))

        # 若无人 1 步直达，检查 2 步通畅中继推进 (如 6,2 -> 7,2 -> 8,2)
        if not my_reach and not opp_reach:
            for np_ in NEIGHBORS[cp]:
                if np_ not in state.board and not is_camp(np_):
                    for n2 in NEIGHBORS[np_]:
                        if is_camp(n2):
                            continue
                        e2 = board_get(n2)
                        if e2 is not None and e2.revealed and e2.rank not in (Rank.LEI, Rank.QI):
                            if e2.color == my and e2.rank >= Rank.SHI and n2 not in used_my_pieces:
                                my_reach.append((n2, e2))
                                break
                            elif e2.color == opp and e2.rank >= Rank.SHI and n2 not in used_opp_pieces:
                                opp_reach.append((n2, e2))
                                break

        if my_reach and not opp_reach:
            used_my_pieces.add(my_reach[0][0])
            has_major = any(p.rank >= Rank.SHI for _, p in my_reach)
            empty_camps_score += w.camp_occ * 0.25 if has_major else w.camp_occ * 0.15
        elif opp_reach and not my_reach:
            used_opp_pieces.add(opp_reach[0][0])
            has_major = any(p.rank >= Rank.SHI for _, p in opp_reach)
            empty_camps_score -= w.camp_occ * 0.25 if has_major else w.camp_occ * 0.15
        elif my_reach and opp_reach:
            used_my_pieces.add(my_reach[0][0])
            used_opp_pieces.add(opp_reach[0][0])
            my_max = max(p.rank for _, p in my_reach)
            opp_max = max(p.rank for _, p in opp_reach)
            if my_max > opp_max:
                empty_camps_score += w.camp_occ * (0.45 if my_max >= Rank.SHI else 0.25)
            elif opp_max > my_max:
                empty_camps_score -= w.camp_occ * (0.45 if opp_max >= Rank.SHI else 0.25)

    score += empty_camps_score

    # 4. 棋子机动力与死子/主力拥堵暴露惩罚 (Mobility & Commander Shelter Analysis)
    my_mobility = 0
    opp_mobility = 0
    for pos, pc in revealed_mine:
        if pc.rank in (Rank.LEI, Rank.QI):
            continue
        moves = 0
        adj_empty_camps = 0
        only_empty_np = None
        for np in NEIGHBORS[pos]:
            t = board_get(np)
            if t is None:
                moves += 1
                only_empty_np = np
                if is_camp(np):
                    adj_empty_camps += 1
            elif t.revealed and t.color == opp and not is_camp(np) and battle(pc.rank, t.rank) != DEFENDER_WINS:
                moves += 1
        if not is_camp(pos):
            if moves == 0:
                # 死子困死惩罚：司令/军长被己方雷或满员行营堵死无法动弹时重罚，驱动小子主动腾营救主
                if pc.rank == Rank.SI:
                    score -= 28.0
                elif pc.rank == Rank.JUN:
                    score -= 20.0
                elif pc.rank >= Rank.SHI:
                    score -= 8.0
                else:
                    score -= 4.0
            elif adj_empty_camps == 0:
                if pc.rank == Rank.SI and opp_has_zha:
                    score -= 5.0
                elif pc.rank == Rank.JUN and (opp_has_zha or opp_has_si):
                    score -= 3.5
                # 双格死棺口袋惩罚（如 (6,0)<->(6,1) 或底线死角 (10,1)<->(11,1)）：驱动邻营友军提前腾笼救主
                if moves == 1 and only_empty_np is not None and pc.rank in (Rank.SI, Rank.JUN):
                    has_nemesis = opp_has_zha if pc.rank == Rank.SI else (opp_has_zha or opp_has_si)
                    if has_nemesis:
                        onward = 0
                        for np2 in NEIGHBORS[only_empty_np]:
                            if np2 == pos:
                                continue
                            t2 = board_get(np2)
                            if t2 is None or (
                                t2.revealed and t2.color == opp and not is_camp(np2)
                                and battle(pc.rank, t2.rank) != DEFENDER_WINS
                            ):
                                onward += 1
                        if onward == 0:
                            score -= 16.0 if pc.rank == Rank.SI else 12.0
                        elif not is_rail(only_empty_np) and onward == 1:
                            score -= 10.0 if pc.rank == Rank.SI else 8.0
            if not getattr(w, "use_dynamic_bomb", False) and opp_rev_zha:
                if pc.rank == Rank.SI:
                    score -= 10.0
                elif pc.rank == Rank.JUN:
                    score -= 7.0
        my_mobility += moves
        if is_rail(pos):
            my_mobility += 1  # 铁路畅通加分

    for pos, pc in revealed_opp:
        if pc.rank in (Rank.LEI, Rank.QI):
            continue
        moves = 0
        adj_empty_camps = 0
        only_empty_np = None
        for np in NEIGHBORS[pos]:
            t = board_get(np)
            if t is None:
                moves += 1
                only_empty_np = np
                if is_camp(np):
                    adj_empty_camps += 1
            elif t.revealed and t.color == my and not is_camp(np) and battle(pc.rank, t.rank) != DEFENDER_WINS:
                moves += 1
        if not is_camp(pos):
            if moves == 0:
                if pc.rank == Rank.SI:
                    score += 28.0
                elif pc.rank == Rank.JUN:
                    score += 20.0
                elif pc.rank >= Rank.SHI:
                    score += 8.0
                else:
                    score += 4.0
            elif adj_empty_camps == 0:
                if pc.rank == Rank.SI and my_has_zha:
                    score += 5.0
                elif pc.rank == Rank.JUN and (my_has_zha or my_has_si):
                    score += 3.5
                if moves == 1 and only_empty_np is not None and pc.rank in (Rank.SI, Rank.JUN):
                    has_nemesis = my_has_zha if pc.rank == Rank.SI else (my_has_zha or my_has_si)
                    if has_nemesis:
                        onward = 0
                        for np2 in NEIGHBORS[only_empty_np]:
                            if np2 == pos:
                                continue
                            t2 = board_get(np2)
                            if t2 is None or (
                                t2.revealed and t2.color == my and not is_camp(np2)
                                and battle(pc.rank, t2.rank) != DEFENDER_WINS
                            ):
                                onward += 1
                        if onward == 0:
                            score += 16.0 if pc.rank == Rank.SI else 12.0
                        elif not is_rail(only_empty_np) and onward == 1:
                            score += 10.0 if pc.rank == Rank.SI else 8.0
            if not getattr(w, "use_dynamic_bomb", False) and my_rev_zha:
                if pc.rank == Rank.SI:
                    score += 10.0
                elif pc.rank == Rank.JUN:
                    score += 7.0
        opp_mobility += moves
        if is_rail(pos):
            opp_mobility += 1

    score += 0.5 * (my_mobility - opp_mobility)

    # 5. 战术攻防网络 (Tactical Threats & Exposure)
    # 5.1 军旗暴露检查
    def can_take_flag(flag_color: str, attacker_rank: Rank) -> bool:
        if attacker_rank == Rank.LEI:
            return False
        if state.cfg.flag_gong_only and attacker_rank != Rank.GONG:
            return False
        if state.cfg.flag_needs_mines_cleared:
            mines_left = COMPOSITION[Rank.LEI] - sum(
                1 for d in state.dead
                if d.color == flag_color and d.rank == Rank.LEI)
            if mines_left > 0:
                return False
        return True

    my_flag = next(((p, pc) for p, pc in revealed_mine if pc.rank == Rank.QI), None)
    opp_flag = next(((p, pc) for p, pc in revealed_opp if pc.rank == Rank.QI), None)

    if my_flag:
        flag_pos = my_flag[0]
        if any(flag_pos in NEIGHBORS[ap] and can_take_flag(my, e.rank) for ap, e in revealed_opp):
            score -= w.flag_exposed * 1.5
    if opp_flag:
        flag_pos = opp_flag[0]
        if any(flag_pos in NEIGHBORS[ap] and can_take_flag(opp, m.rank) for ap, m in revealed_mine):
            score += w.flag_exposed * 1.5

    # 5.1.1 地雷护旗阵地加分 (对齐原版 APK 0x124094 地雷护旗额外 +80 分)
    guard_bonus = getattr(w, "mine_flag_guard_bonus", 0.0)
    if guard_bonus > 0.0:
        if my_flag:
            flag_pos = my_flag[0]
            my_guard_mines = sum(1 for pos, pc in revealed_mine if pc.rank == Rank.LEI and pos in NEIGHBORS[flag_pos])
            score += guard_bonus * my_guard_mines
        if opp_flag:
            flag_pos = opp_flag[0]
            opp_guard_mines = sum(1 for pos, pc in revealed_opp if pc.rank == Rank.LEI and pos in NEIGHBORS[flag_pos])
            score -= guard_bonus * opp_guard_mines

    # 5.2 公路+铁路吃子威胁与后手火力护航 (Battery Support)
    def eval_capture_gain(atk_pos, atk_rank: Rank, atk_v: float,
                          def_pos, def_color: str, def_rank: Rank,
                          def_pv: dict[Rank, float]) -> float:
        res = battle(atk_rank, def_rank)
        v = def_pv[def_rank]
        if res == ATTACKER_WINS:
            has_sup = False
            best_trade_v = -1.0
            for gpos in NEIGHBORS[def_pos]:
                if gpos == atk_pos:
                    continue
                g = board_get(gpos)
                if g is None or not g.revealed or g.color != def_color:
                    continue
                if g.rank in (Rank.LEI, Rank.QI):
                    continue  # 地雷/军旗不可移动反吃（防枚举值 21/22 > SI=13 误判）
                if g.rank != Rank.ZHA and atk_rank != Rank.ZHA and g.rank > atk_rank:
                    has_sup = True
                    break
                if g.rank == Rank.ZHA or g.rank == atk_rank:
                    gv = def_pv[g.rank]
                    if best_trade_v < 0.0 or gv < best_trade_v:
                        best_trade_v = gv
            if has_sup:
                net = v - atk_v
                return net * 0.5 if net > 0.0 else 0.0
            if best_trade_v >= 0.0:
                net = v + best_trade_v - atk_v
                return min(v, net) * 0.7 if net > 0.0 else 0.0
            return v
        if res == BOTH_DIE:
            if v > atk_v:
                return (v - atk_v) + v * 0.25
            if v == atk_v:
                return v * 0.35
            if is_camp(atk_pos):
                return v * 0.40
            return 0.0
        return 0.0

    # 按被攻击目标去重取最大威胁（1 枚敌子只能被吃 1 次，根除多营叠算 attack_camp 导致“养肥敌子不吃”反噬）
    opp_threat_on_my = [0.0] * 60
    for pos, e in revealed_opp:
        if e.rank in (Rank.QI, Rank.LEI):  # 地雷与军旗无法移动主动吃子
            continue
        coef = w.attack_camp if is_camp(pos) else w.threat
        atk_v = opp_piece_values[e.rank]
        for np in iter_direct_attack_targets(state.board, pos):
            if is_camp(np):  # 营内绝对免死
                continue
            m = board_get(np)
            if m is None or not m.revealed or m.color != my or m.rank == Rank.QI:
                continue
            val = coef * eval_capture_gain(pos, e.rank, atk_v, np, my, m.rank, my_piece_values)
            tidx = np[0] * 5 + np[1]
            if val > opp_threat_on_my[tidx]:
                opp_threat_on_my[tidx] = val

    my_attack_on_opp = [0.0] * 60
    for pos, m in revealed_mine:
        if m.rank in (Rank.QI, Rank.LEI):
            continue
        coef = w.attack_camp if is_camp(pos) else w.attack
        atk_v = my_piece_values[m.rank]
        for np in iter_direct_attack_targets(state.board, pos):
            if is_camp(np):
                continue
            e = board_get(np)
            if e is None or not e.revealed or e.color != opp or e.rank == Rank.QI:
                continue
            val = coef * eval_capture_gain(pos, m.rank, atk_v, np, opp, e.rank, opp_piece_values)
            tidx = np[0] * 5 + np[1]
            if val > my_attack_on_opp[tidx]:
                my_attack_on_opp[tidx] = val

    for idx in range(60):
        if opp_threat_on_my[idx] > 0.0:
            score -= opp_threat_on_my[idx]
        if my_attack_on_opp[idx] > 0.0:
            score += my_attack_on_opp[idx]

    # 5.25 驻营炸弹/司令对营外暴露主帅（司令/军长）的两步出营闪击与铁路抽将封门威胁（纯公共态，与 C++ 逐位一致）
    def _scan_camp_ambush(camp_pos: tuple[int, int], atk_rank: Rank, atk_color: str,
                          def_color: str, victim_ambush: list[float]) -> None:
        camp_nb = NEIGHBORS[camp_pos]
        for step_pos in camp_nb:
            if is_camp(step_pos) or board_get(step_pos) is not None:
                continue
            for np in NEIGHBORS[step_pos]:
                if np == camp_pos or is_camp(np) or np in camp_nb:
                    continue
                v = board_get(np)
                if v is None or not v.revealed or v.color != def_color:
                    continue
                if (v.rank == Rank.SI and atk_rank == Rank.ZHA) or (
                    v.rank == Rank.JUN and atk_rank in (Rank.ZHA, Rank.SI)
                ):
                    pen = 12.0 if v.rank == Rank.SI else 6.5
                    tidx = np[0] * 5 + np[1]
                    if pen > victim_ambush[tidx]:
                        victim_ambush[tidx] = pen
            if is_rail(step_pos):
                sr, sc = step_pos
                for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                    cr, cc = sr, sc
                    friendly_blockers = 0
                    while True:
                        nr, nc = cr + dr, cc + dc
                        if not (0 <= nr < 12 and 0 <= nc < 5):
                            break
                        nxt = (nr, nc)
                        if not is_rail(nxt):
                            break
                        if (cr == 5 and nr == 6 and cc in (1, 3)) or (cr == 6 and nr == 5 and cc in (1, 3)):
                            break
                        occ_p = board_get(nxt)
                        if occ_p is not None:
                            if not occ_p.revealed:
                                break
                            if occ_p.color == atk_color:
                                if friendly_blockers == 0 and occ_p.rank not in (Rank.LEI, Rank.QI):
                                    friendly_blockers = 1
                                    cr, cc = nr, nc
                                    continue
                                break
                            if not is_camp(nxt) and nxt not in camp_nb:
                                if (occ_p.rank == Rank.SI and atk_rank == Rank.ZHA) or (
                                    occ_p.rank == Rank.JUN and atk_rank in (Rank.ZHA, Rank.SI)
                                ):
                                    base_pen = 12.0 if occ_p.rank == Rank.SI else 6.5
                                    pen = base_pen if friendly_blockers == 0 else (base_pen * 0.85)
                                    tidx = nr * 5 + nc
                                    if pen > victim_ambush[tidx]:
                                        victim_ambush[tidx] = pen
                            break
                        cr, cc = nr, nc

    opp_ambush_on_my = [0.0] * 60
    my_ambush_on_opp = [0.0] * 60
    for pos, e in revealed_opp:
        if is_camp(pos) and e.rank in (Rank.ZHA, Rank.SI):
            _scan_camp_ambush(pos, e.rank, opp, my, opp_ambush_on_my)
    for pos, m in revealed_mine:
        if is_camp(pos) and m.rank in (Rank.ZHA, Rank.SI):
            _scan_camp_ambush(pos, m.rank, my, opp, my_ambush_on_opp)
    for idx in range(60):
        if opp_ambush_on_my[idx] > 0.0:
            score -= opp_ambush_on_my[idx]
        if my_ambush_on_opp[idx] > 0.0:
            score += my_ambush_on_opp[idx]

    # 6. 死区势能 (Fortress Score，仅当有明军旗暴露时计算死区)
    if w.fortress > 0 and (my_flag or opp_flag):
        fs_my = fortress_score(state, seat) if my_flag else 0.0
        fs_opp = fortress_score(state, 1 - seat) if opp_flag else 0.0
        score += w.fortress * (fs_my - fs_opp)

    # 6.05 纯明残局合围困毙 + 敌旗暴露后中残局提前工兵破阵护航（2v1 围杀 + 3v2 兑子降维 + 工兵排雷护航，与 C++ 逐位一致）
    run_part_a = (hidden_total == 0)
    run_part_b_my = (hidden_total == 0) or (hidden_total <= 24 and opp_flag is not None)
    run_part_b_opp = (hidden_total == 0) or (hidden_total <= 24 and my_flag is not None)
    if run_part_a or run_part_b_my or run_part_b_opp:
        occ_mask = 0
        for (br, bc) in state.board:
            occ_mask |= 1 << (br * 5 + bc)

        def _reachable_ray_mask(src_idx: int, ignore_idx: int) -> int:
            sr, sc = src_idx // 5, src_idx % 5
            mask = 0
            for nr, nc in NEIGHBORS[(sr, sc)]:
                mask |= 1 << (nr * 5 + nc)
            if is_rail((sr, sc)):
                for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                    cr, cc = sr, sc
                    while True:
                        nr, nc = cr + dr, cc + dc
                        if not (0 <= nr < 12 and 0 <= nc < 5):
                            break
                        if not is_rail((nr, nc)):
                            break
                        if (cr == 5 and nr == 6 and cc in (1, 3)) or (cr == 6 and nr == 5 and cc in (1, 3)):
                            break
                        nidx = nr * 5 + nc
                        mask |= 1 << nidx
                        if (occ_mask & (1 << nidx)) and nidx != ignore_idx:
                            break
                        cr, cc = nr, nc
            return mask

        def _eval_side_conversion(atk_rev_list, def_rev_list, def_flag_idx: int,
                                  allow_part_a: bool, part_b_scale: float) -> float:
            atk_combat = sorted(
                ((p[0] * 5 + p[1], int(pc.rank)) for p, pc in atk_rev_list if pc.rank not in (Rank.LEI, Rank.QI)),
                key=lambda t: t[0],
            )
            def_combat = sorted(
                ((p[0] * 5 + p[1], int(pc.rank)) for p, pc in def_rev_list if pc.rank not in (Rank.LEI, Rank.QI)),
                key=lambda t: t[0],
            )
            if not atk_combat:
                return 0.0
            total = 0.0

            # A. 2v1 围杀与 (m+1)v m 兑子降维势能（仅纯明残局激活）
            if allow_part_a and 1 <= len(def_combat) <= 3 and len(atk_combat) >= 2:
                def_max_rk = 0
                for _, drk in def_combat:
                    if drk != 20 and drk > def_max_rk:
                        def_max_rk = drk
                atk_reducible = sum(1 for _, ark in atk_combat if ark == 20 or ark >= def_max_rk)
                if atk_reducible >= len(def_combat) + 1:
                    m_def = len(def_combat)
                    if m_def == 1:
                        total += 30.0
                    elif m_def == 2:
                        total += 12.0
                    else:
                        total += 4.0

                # 选取己方拥有 >=2 枚同等以上/炸弹猎手的最高阶敌方目标子
                best_t_idx = -1
                best_t_rk = -1
                best_hunters: list[int] = []
                for t_idx, t_rk in def_combat:
                    hunters = [h_idx for h_idx, h_rk in atk_combat if h_rk == 20 or t_rk == 20 or h_rk >= t_rk]
                    if len(hunters) >= 2 and t_rk > best_t_rk:
                        best_t_idx = t_idx
                        best_t_rk = t_rk
                        best_hunters = hunters

                if best_t_idx >= 0:
                    tr, tc = best_t_idx // 5, best_t_idx % 5
                    # A1. 双猎手协同收敛（取最近 2 枚猎手曼哈顿距离之和，治“一追一躺”）
                    d1, d2 = 999, 999
                    hub_idx = 17 if tr < 6 else 42
                    has_hub = False
                    threat_mask = 0
                    for h_idx in best_hunters:
                        if h_idx == hub_idx:
                            has_hub = True
                        dist = abs(h_idx // 5 - tr) + abs(h_idx % 5 - tc)
                        if dist < d1:
                            d2 = d1
                            d1 = dist
                        elif dist < d2:
                            d2 = dist
                        threat_mask |= _reachable_ray_mask(h_idx, best_t_idx)

                    conv_pts = max(0, 14 - (d1 + d2)) * 0.85
                    hub_pts = 7.0 if has_hub else 0.0

                    # A2. 剥夺目标子的安全逃生营与安全空地落点
                    esc_mask = _reachable_ray_mask(best_t_idx, -1) & (~occ_mask)
                    safe_esc_w = 0
                    m_tmp = esc_mask
                    while m_tmp:
                        lsb = m_tmp & -m_tmp
                        sq = lsb.bit_length() - 1
                        m_tmp ^= lsb
                        if is_camp((sq // 5, sq % 5)):
                            safe_esc_w += 2
                        elif not (threat_mask & (1 << sq)):
                            safe_esc_w += 1
                    trap_pts = max(0, 12 - safe_esc_w) * 1.4

                    sc_mult = 1.0 if len(def_combat) == 1 else (0.65 if len(def_combat) == 2 else 0.35)
                    total += sc_mult * (conv_pts + hub_pts + trap_pts)

                # A3. 单猎手卡口逼兑与零空位闷杀（无工兵 2v2 / 3v2 孤帅封口强迫同归于尽，与 C++ 逐位一致）
                best_pin_pts = 0.0
                for t_idx, t_rk in def_combat:
                    if t_rk == 20 or is_camp((t_idx // 5, t_idx % 5)):
                        continue
                    hunters_1 = [h_idx for h_idx, h_rk in atk_combat if h_rk == 20 or h_rk >= t_rk]
                    if len(hunters_1) != 1:
                        continue
                    h_idx = hunters_1[0]
                    rem_atk_max = 0
                    rem_atk_has_gong = False
                    for a_idx, ark in atk_combat:
                        if a_idx == h_idx:
                            continue
                        if ark == 5:
                            rem_atk_has_gong = True
                        if ark != 20 and ark > rem_atk_max:
                            rem_atk_max = ark
                    can_convert_after = (
                        (len(atk_combat) >= 3 and len(atk_combat) >= len(def_combat) + 1)
                        or rem_atk_has_gong
                    )
                    if not can_convert_after:
                        continue
                    rem_def_max = 0
                    rem_def_zha = False
                    for d_idx, drk in def_combat:
                        if d_idx == t_idx:
                            continue
                        if drk == 20:
                            rem_def_zha = True
                        elif drk > rem_def_max:
                            rem_def_max = drk
                    if rem_def_zha or (not rem_atk_has_gong and rem_atk_max <= rem_def_max):
                        continue
                    t_esc = _reachable_ray_mask(t_idx, -1) & (~occ_mask)
                    if t_esc == 0:
                        if _reachable_ray_mask(h_idx, t_idx) & (1 << t_idx):
                            if 34.0 > best_pin_pts:
                                best_pin_pts = 34.0
                    elif (t_esc & (t_esc - 1)) == 0:
                        only_sq = t_esc.bit_length() - 1
                        if not is_camp((only_sq // 5, only_sq % 5)):
                            h_reach = _reachable_ray_mask(h_idx, -1)
                            dist_h = abs(h_idx // 5 - only_sq // 5) + abs(h_idx % 5 - only_sq % 5)
                            p_pts = (6.0 if (h_reach & (1 << only_sq)) else 0.0) + max(0, 8 - dist_h) * 0.8
                            if p_pts > best_pin_pts:
                                best_pin_pts = p_pts
                total += best_pin_pts

                # A4. 3v2 双营堡垒枢纽断联与全盘零安全路挤迫 (严守 30.0 > 12.0 + 5.5 + 8.0 = 25.5 兑子降维单调性)
                if len(def_combat) == 2 and len(atk_combat) >= 3 and atk_reducible >= 2:
                    def_in_camps = sum(1 for d_idx, _ in def_combat if is_camp((d_idx // 5, d_idx % 5)))
                    atk_occ_mask = 0
                    for a_idx, _ in atk_combat:
                        atk_occ_mask |= 1 << a_idx
                    locked_camp_mask = 0
                    joint_safe_w = 0
                    for d_idx, d_rk in def_combat:
                        if def_in_camps == 2 and is_camp((d_idx // 5, d_idx % 5)):
                            for nr, nc in NEIGHBORS[(d_idx // 5, d_idx % 5)]:
                                c_nb = nr * 5 + nc
                                if is_camp((nr, nc)) and (atk_occ_mask & (1 << c_nb)):
                                    locked_camp_mask |= 1 << c_nb
                        kill_mask = 0
                        for a_idx, a_rk in atk_combat:
                            if a_rk == 20 or d_rk == 20 or a_rk >= d_rk:
                                kill_mask |= _reachable_ray_mask(a_idx, d_idx)
                        d_esc = _reachable_ray_mask(d_idx, -1) & (~occ_mask)
                        m_d = d_esc
                        while m_d:
                            lsb = m_d & -m_d
                            sq = lsb.bit_length() - 1
                            m_d ^= lsb
                            if is_camp((sq // 5, sq % 5)):
                                joint_safe_w += 2
                            elif not (kill_mask & (1 << sq)):
                                joint_safe_w += 1
                    n_locked = min(2, bin(locked_camp_mask).count("1"))
                    camp_lock_pts = n_locked * 5.5
                    joint_sq_pts = 8.0 if joint_safe_w == 0 else (3.5 if joint_safe_w <= 2 and def_in_camps == 2 else 0.0)
                    total += camp_lock_pts + joint_sq_pts

            # B. 工兵排雷/扛旗护航、护雷守军驱离压迫与直达通道势能（纯明残局满权 1.0；敌旗暴露且暗子<=24 按 0.60 提前引导破阵）
            atk_gongs = [idx for idx, rk in atk_combat if rk == 5]
            if part_b_scale > 0.0 and atk_gongs:
                def_mines_idx = sorted(p[0] * 5 + p[1] for p, pc in def_rev_list if pc.rank == Rank.LEI)
                objs = def_mines_idx if def_mines_idx else ([def_flag_idx] if def_flag_idx >= 0 else [])
                if objs:
                    part_b = 0.0
                    min_g = 999
                    obj_adj_mask = 0
                    for o_idx in objs:
                        or_, oc_ = o_idx // 5, o_idx % 5
                        for nr, nc in NEIGHBORS[(or_, oc_)]:
                            obj_adj_mask |= 1 << (nr * 5 + nc)
                    for g_idx in atk_gongs:
                        gr, gc = g_idx // 5, g_idx % 5
                        for o_idx in objs:
                            d_go = abs(gr - o_idx // 5) + abs(gc - o_idx % 5)
                            if d_go < min_g:
                                min_g = d_go
                    part_b += max(0, 12 - min_g) * 0.65

                    best_e_idx = -1
                    best_e_rk = -1
                    for a_idx, a_rk in atk_combat:
                        if a_rk == 5:
                            continue
                        eff_rk = 14 if a_rk == 20 else a_rk
                        if eff_rk > best_e_rk:
                            best_e_rk = eff_rk
                            best_e_idx = a_idx
                    if best_e_idx >= 0:
                        er, ec = best_e_idx // 5, best_e_idx % 5
                        min_e = 999
                        for o_idx in objs:
                            d_eo = abs(er - o_idx // 5) + abs(ec - o_idx % 5)
                            if d_eo < min_e:
                                min_e = d_eo
                        part_b += max(0, 10 - min_e) * 0.55

                    # B2. 护雷/护旗敌方守军驱离压迫与清障收益
                    guard_cnt = 0
                    top_guard_idx = -1
                    top_guard_rk = -1
                    def_threat_mask = 0
                    for dc_idx, dc_rk in def_combat:
                        def_threat_mask |= _reachable_ray_mask(dc_idx, -1)
                        if obj_adj_mask & (1 << dc_idx):
                            guard_cnt += 1
                            if dc_rk > top_guard_rk:
                                top_guard_rk = dc_rk
                                top_guard_idx = dc_idx
                    part_b += max(0, 3 - guard_cnt) * 2.2
                    if top_guard_idx >= 0:
                        tgr, tgc = top_guard_idx // 5, top_guard_idx % 5
                        min_c = 999
                        for a_idx, a_rk in atk_combat:
                            if a_rk == 5:
                                continue
                            if a_rk == 20 or top_guard_rk == 20 or a_rk >= top_guard_rk:
                                d_cg = abs(a_idx // 5 - tgr) + abs(a_idx % 5 - tgc)
                                if d_cg < min_c:
                                    min_c = d_cg
                        if min_c < 999:
                            part_b += max(0, 8 - min_c) * 0.70

                    # B3. 工兵无阻直达敌雷/敌旗安全通道检测
                    gong_strike = 0.0
                    for g_idx in atk_gongs:
                        g_reach = _reachable_ray_mask(g_idx, -1)
                        for o_idx in objs:
                            if g_reach & (1 << o_idx):
                                pt = 1.5 if (def_threat_mask & (1 << o_idx)) else 5.5
                                if pt > gong_strike:
                                    gong_strike = pt
                    part_b += gong_strike
                    total += part_b_scale * part_b

            return total

        my_flag_idx = (my_flag[0][0] * 5 + my_flag[0][1]) if my_flag else -1
        opp_flag_idx = (opp_flag[0][0] * 5 + opp_flag[0][1]) if opp_flag else -1
        my_b_scale = 1.0 if hidden_total == 0 else (0.60 if run_part_b_my else 0.0)
        opp_b_scale = 1.0 if hidden_total == 0 else (0.60 if run_part_b_opp else 0.0)
        score += (
            _eval_side_conversion(revealed_mine, revealed_opp, opp_flag_idx, run_part_a, my_b_scale)
            - _eval_side_conversion(revealed_opp, revealed_mine, my_flag_idx, run_part_a, opp_b_scale)
        )

    # 6.06 尾盘少暗子（1<=hidden<=4）重兵护航抢点与多子纯明（hidden==0, n_def>=4）前压清剿势能（全二进制定点系数 0.5，与 C++ 0.0 逐位一致）
    if hidden_total <= 4:
        hid_indices = sorted(
            p[0] * 5 + p[1] for p, pc in state.board.items() if not pc.revealed
        )

        def _eval_late_heavy_push(atk_rev_list, def_rev_list, def_clr: str) -> float:
            atk_c = sorted(
                ((p[0] * 5 + p[1], int(pc.rank)) for p, pc in atk_rev_list if pc.rank not in (Rank.LEI, Rank.QI)),
                key=lambda t: t[0],
            )
            def_c = sorted(
                ((p[0] * 5 + p[1], int(pc.rank)) for p, pc in def_rev_list if pc.rank not in (Rank.LEI, Rank.QI)),
                key=lambda t: t[0],
            )
            if len(atk_c) < 2 or (hidden_total == 0 and len(def_c) <= 3):
                return 0.0
            atk_max_rk = max((rk for _, rk in atk_c if rk != 20), default=0)
            def_max_rk = max((rk for _, rk in def_c if rk != 20), default=0)
            if atk_max_rk <= def_max_rk:
                return 0.0
            if hidden_total > 0:
                # 仅当公开残池已确认敌方零暗炸弹（opp_unrev_zha == 0）时驱动重兵前压护航暗格，严禁暗池含敌核弹时诱使司令弃营踏险（RF_28/29）
                def_dead_zha = sum(1 for d in state.dead if d.color == def_clr and d.rank == Rank.ZHA)
                def_rev_zha = sum(1 for _, pc in def_rev_list if pc.rank == Rank.ZHA)
                if (COMPOSITION[Rank.ZHA] - def_dead_zha - def_rev_zha) > 0:
                    return 0.0
                targets = hid_indices
            else:
                targets = [d_idx for d_idx, d_rk in def_c if d_rk == def_max_rk]
                if not targets:
                    targets = [d_idx for d_idx, _ in def_c]
            if not targets:
                return 0.0
            d1, d2, cnt_h = 999, 999, 0
            for a_idx, a_rk in atk_c:
                if a_rk == 20 or a_rk < def_max_rk:
                    continue
                ar, ac = a_idx // 5, a_idx % 5
                md = 999
                for t_idx in targets:
                    dist = abs(ar - t_idx // 5) + abs(ac - t_idx % 5)
                    if dist < md:
                        md = dist
                cnt_h += 1
                if md < d1:
                    d2 = d1
                    d1 = md
                elif md < d2:
                    d2 = md
            if cnt_h == 0:
                return 0.0
            if cnt_h == 1:
                return max(0, 7 - d1) * 0.5
            return max(0, 14 - (d1 + d2)) * 0.5

        score += _eval_late_heavy_push(revealed_mine, revealed_opp, opp) - _eval_late_heavy_push(revealed_opp, revealed_mine, my)

    # 6.1 残局进攻方工兵期权与和棋死锁折现（仅按领先方工兵 vs 落后方明雷单边对称折现：
    # - 领先方工兵全灭 (lead_gong==0)：乘 0.75 强折现；
    # - 领先方仅剩 1 枚暗工兵且盘面零明工兵 (lead_gong==1, lead_rev_gong==0)：扣 min(|score|*0.16, 48.0)，杜绝优势方兑掉唯一活工兵；
    # - 领先方仍握有 1 枚明工兵 (lead_gong==1, lead_rev_gong>=1)：仅轻扣 min(|score|*0.06, 15.0)，杜绝败势方弃营送师换 2 选 1 工兵）
    if state.ply > 60 and score != 0.0:
        lead_gong = my_counts.get((my, Rank.GONG), 0) if score > 0.0 else opp_counts.get((opp, Rank.GONG), 0)
        if lead_gong <= 1:
            trail_clr = opp if score > 0.0 else my
            trail_mines = sum(
                1 for d in state.board.values()
                if d.revealed and d.color == trail_clr and d.rank == Rank.LEI
            )
            if trail_mines > 0:
                if lead_gong == 0:
                    score *= 0.75
                else:
                    lead_rev_gong = my_rev_gong_cnt if score > 0.0 else opp_rev_gong_cnt
                    if lead_rev_gong == 0:
                        damp = min(abs(score) * 0.16, 48.0)
                    else:
                        damp = min(abs(score) * 0.06, 15.0)
                    score = (score - damp) if score > 0.0 else (score + damp)

    # 6.2 无吃子限步时钟连续平滑衰减（起点 C1 连续为 1.0，杜绝 34->35 断崖诱导送子自杀）
    limit_quiet = getattr(state.cfg, "no_capture_draw_plies", 70)
    if limit_quiet > 0:
        start_q = max(10, (limit_quiet * 7) // 10)
        if state.quiet > start_q:
            span = max(1, limit_quiet - start_q)
            u = min(1.0, (state.quiet - start_q) / span)
            score *= max(0.25, 1.0 - 0.75 * u * u)

    # 7. 暗子时差与节奏 (Hidden Tempo)
    my_active = sum(1 for p, pc in revealed_mine if pc.rank not in (Rank.LEI, Rank.QI))
    opp_active = sum(1 for p, pc in revealed_opp if pc.rank not in (Rank.LEI, Rank.QI))
    score += w.hidden_tempo * (my_active - opp_active)

    # 8. Tier 3 嵌入式超轻量 NNUE 残差融合（默认 nnue_weight==0.0 零开销跳过）
    nnue_w = float(getattr(w, "nnue_weight", 0.0))
    if nnue_w != 0.0:
        from .nnue import eval_nnue_python
        nnue_delta = eval_nnue_python(state, seat)
        if limit_quiet > 0:
            start_q = max(10, (limit_quiet * 7) // 10)
            if state.quiet > start_q:
                span = max(1, limit_quiet - start_q)
                u = min(1.0, (state.quiet - start_q) / span)
                nnue_delta *= max(0.25, 1.0 - 0.75 * u * u)
        score += nnue_w * nnue_delta

    return score


def evaluate_expert_dual(state: GameState, w: Optional[EvalWeights] = None,
                         ignore_rule_draw: bool = False
                         ) -> tuple[float, float, float, float]:
    """返回 ``(e0, e1, sym0, sym1)``：原口径估值 + **镜像对称化**估值。

    ``sym_s = [f(st, s) + f(mirror(st), 1-s)] / 2``，等价于
    ``Δ_sym = [Δ(st) - Δ(mirror(st))] / 2``（其中 Δ = e0 - e1）。

    为什么需要（P1 评测口径，2026-09-15 实测）：
    `evaluate_expert` 存在**按座位标签**的微弱加性偏差 ``b_s`` —— 直接测镜像对称性
    ``f(mirror(st),0)`` vs ``f(st,1)``，210 个局面里 83 个违反、最大偏差 9 分。
    裁决式判分用零阈值比较 Δ，会把这个小偏差放大成**系统性符号偏置**：
    镜像自对局（同一模型）的裁决得分率实测 0.600 而非 0.500，
    反而不低于已知更强方的 0.575，导致该口径无法分辨真实强度差。

    设 ``f(st,s) = T(st,s) + b_s``（T 为真实价值），则
        Δ(st)      = T0 - T1 + (b0 - b1)      ← 含偏差
        Δ_sym(st)  = T0 - T1                  ← 偏差严格抵消
    且 ``Δ_sym(mirror(st)) = -Δ_sym(st)`` 恒成立（严格反对称）。
    **无任何可调参数**，不改变规则定义、训练奖励与 `evaluate_expert` 本身。

    成本：4 次 `evaluate_expert` + 1 次 `mirror_state`（约 0.2ms/次估值），
    仅用于评测采样与终局裁决，不进搜索热路径。
    """
    from .state import mirror_state

    e0 = evaluate_expert(state, 0, w=w, ignore_rule_draw=ignore_rule_draw)
    e1 = evaluate_expert(state, 1, w=w, ignore_rule_draw=ignore_rule_draw)
    ms = mirror_state(state)
    m0 = evaluate_expert(ms, 0, w=w, ignore_rule_draw=ignore_rule_draw)
    m1 = evaluate_expert(ms, 1, w=w, ignore_rule_draw=ignore_rule_draw)
    # F(st,0) = [f(st,0) + f(mirror(st),1)] / 2
    # F(st,1) = [f(st,1) + f(mirror(st),0)] / 2
    return e0, e1, (e0 + m1) / 2.0, (e1 + m0) / 2.0
