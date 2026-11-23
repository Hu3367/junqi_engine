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
                    DIRS, HQS, NEIGHBORS, PLAY_POSITIONS, RANK_CN, Rank, battle,
                    in_board, is_camp, is_hq, is_rail, other)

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
    my_rev_zha = False
    my_rev_shi = 0
    opp_rev_jun = False
    opp_rev_zha = False
    opp_rev_shi = 0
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
                    my_rev_zha = True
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
                    opp_rev_zha = True
        else:
            hidden_total += 1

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

    # 敌方工兵全灭时：我方地雷与军旗安全系数飙升（敌方无法挖雷吃旗）
    if not opp_has_gong and my_has_gong:
        my_piece_values[Rank.LEI] += 15.0
        my_piece_values[Rank.QI] += 25.0
    elif not my_has_gong and opp_has_gong:
        opp_piece_values[Rank.LEI] += 15.0
        opp_piece_values[Rank.QI] += 25.0
    elif not my_has_gong and not opp_has_gong:
        # 双无工兵：地雷与军旗无法移动也无法被拔，纯属死棋，不计入机动进攻物质分
        my_piece_values[Rank.LEI] = 10.0
        opp_piece_values[Rank.LEI] = 10.0
        my_piece_values[Rank.QI] = 10.0
        opp_piece_values[Rank.QI] = 10.0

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

    # 3. 明子位置与阵型结构特征


    # 3.1 行营控制与营内围杀
    my_camps = 0
    opp_camps = 0
    for pos, pc in revealed_mine:
        if is_camp(pos):
            my_camps += 1
            # 行营绝对保护分：在营内完全免死，额外+5基础防守分
            score += w.camp_occ + 5.0
            in_up = pos[0] < 6
            half_c = my_half_combat_up if in_up else my_half_combat_dn
            center_pos = (3, 2) if in_up else (8, 2)
            if pos == center_pos:
                # 开局孤子过早钻中营会把四角边营全部晾空且零锁口翻棋格，折算枢纽加成；
                # 一旦半场已有第二枚己方机动子接应（腾笼换鸟）或进入中后盘，解锁完整 85% 枢纽加成
                if hidden_total >= 20 and pc.rank not in (Rank.LEI, Rank.QI) and half_c <= 1:
                    empty_corners = sum(
                        1 for np in NEIGHBORS[pos] if is_camp(np) and board_get(np) is None
                    )
                    score += w.camp_occ * (0.25 if empty_corners >= 3 else 0.85)
                else:
                    score += w.camp_occ * 0.85
            elif (hidden_total >= 20 and pc.rank not in (Rank.LEI, Rank.QI)
                  and board_get(center_pos) is None):
                # 人类正手“占边营做支点 + 锁口翻棋”：中营尚空可随时二段滑入，且统计零漏口暗子格数
                lock_hidden = 0
                for np in NEIGHBORS[pos]:
                    h = board_get(np)
                    if h is not None and not h.revealed:
                        if not any(is_camp(c2) and board_get(c2) is None for c2 in NEIGHBORS[np]):
                            lock_hidden += 1
                score += w.camp_occ * 0.35 + (w.camp_occ * 0.10) * lock_hidden
            if pc.rank == Rank.ZHA:
                score += 12.0  # 己方炸弹在营：绝对免死堡垒与前沿核威慑
            # 行营辐射拓荒与友军联防协同：营内子邻接暗子享 6% 期权，翻出己方机动子享 16% 联防加分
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
                score += (w.camp_occ * 0.06) * adjacent_hidden + (w.camp_occ * 0.16) * adjacent_friendly
            # 行营围杀压力：营内子对能击杀或兑掉的邻接敌明子施加围杀压力 (杜绝小子在营里对大子产生假围杀加分)
            siege = sum(1 for np in NEIGHBORS[pos]
                        if (e := board_get(np)) is not None and e.revealed and e.color == opp
                        and battle(pc.rank, e.rank) in (ATTACKER_WINS, BOTH_DIE))
            score += w.camp_siege * siege
        if is_hq(pos) and pc.rank != Rank.QI and state.cfg.hq_locks_pieces:
            score += w.hq_locked

    for pos, pc in revealed_opp:
        if is_camp(pos):
            opp_camps += 1
            score -= (w.camp_occ + 5.0)
            in_up = pos[0] < 6
            half_c = opp_half_combat_up if in_up else opp_half_combat_dn
            center_pos = (3, 2) if in_up else (8, 2)
            if pos == center_pos:
                if hidden_total >= 20 and pc.rank not in (Rank.LEI, Rank.QI) and half_c <= 1:
                    empty_corners = sum(
                        1 for np in NEIGHBORS[pos] if is_camp(np) and board_get(np) is None
                    )
                    score -= w.camp_occ * (0.25 if empty_corners >= 3 else 0.85)
                else:
                    score -= w.camp_occ * 0.85
            elif (hidden_total >= 20 and pc.rank not in (Rank.LEI, Rank.QI)
                  and board_get(center_pos) is None):
                lock_hidden = 0
                for np in NEIGHBORS[pos]:
                    h = board_get(np)
                    if h is not None and not h.revealed:
                        if not any(is_camp(c2) and board_get(c2) is None for c2 in NEIGHBORS[np]):
                            lock_hidden += 1
                score -= w.camp_occ * 0.35 + (w.camp_occ * 0.10) * lock_hidden
            if pc.rank == Rank.ZHA:
                score -= 12.0  # 敌方炸弹入营：敌核武固若金汤，严重威胁己方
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
                score -= (w.camp_occ * 0.06) * adjacent_hidden + (w.camp_occ * 0.16) * adjacent_friendly
            siege = sum(1 for np in NEIGHBORS[pos]
                        if (e := board_get(np)) is not None and e.revealed and e.color == my
                        and battle(pc.rank, e.rank) in (ATTACKER_WINS, BOTH_DIE))
            score -= w.camp_siege * siege
        if is_hq(pos) and pc.rank != Rank.QI and state.cfg.hq_locks_pieces:
            score -= w.hq_locked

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

    # 4. 棋子机动力与死子/受阻惩罚 (Mobility & Blocked Penalties)
    my_mobility = 0
    opp_mobility = 0
    for pos, pc in revealed_mine:
        if pc.rank in (Rank.LEI, Rank.QI):
            continue
        moves = 0
        for np in NEIGHBORS[pos]:
            t = board_get(np)
            if t is None or (t.revealed and t.color == opp and not is_camp(np)):
                moves += 1
        if moves == 0 and not is_camp(pos):
            # 死子惩罚：大官动弹不得极度危险
            score -= 8.0 if pc.rank >= Rank.SHI else 4.0
        my_mobility += moves
        if is_rail(pos):
            my_mobility += 1  # 铁路畅通加分

    for pos, pc in revealed_opp:
        if pc.rank in (Rank.LEI, Rank.QI):
            continue
        moves = 0
        for np in NEIGHBORS[pos]:
            t = board_get(np)
            if t is None or (t.revealed and t.color == my and not is_camp(np)):
                moves += 1
        if moves == 0 and not is_camp(pos):
            score += 8.0 if pc.rank >= Rank.SHI else 4.0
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

    for pos, e in revealed_opp:
        if e.rank in (Rank.QI, Rank.LEI):  # 地雷与军旗无法移动主动吃子
            continue
        best_gain = 0.0
        atk_v = opp_piece_values[e.rank]
        for np in iter_direct_attack_targets(state.board, pos):
            if is_camp(np):  # 营内绝对免死
                continue
            m = board_get(np)
            if m is None or not m.revealed or m.color != my or m.rank == Rank.QI:
                continue
            gain = eval_capture_gain(pos, e.rank, atk_v, np, my, m.rank, my_piece_values)
            if gain > best_gain:
                best_gain = gain
        score -= (w.attack_camp if is_camp(pos) else w.threat) * best_gain

    for pos, m in revealed_mine:
        if m.rank in (Rank.QI, Rank.LEI):
            continue
        best_gain = 0.0
        atk_v = my_piece_values[m.rank]
        for np in iter_direct_attack_targets(state.board, pos):
            if is_camp(np):
                continue
            e = board_get(np)
            if e is None or not e.revealed or e.color != opp or e.rank == Rank.QI:
                continue
            gain = eval_capture_gain(pos, m.rank, atk_v, np, opp, e.rank, opp_piece_values)
            if gain > best_gain:
                best_gain = gain
        score += (w.attack_camp if is_camp(pos) else w.attack) * best_gain

    # 6. 死区势能 (Fortress Score，仅当有明军旗暴露时计算死区)
    if w.fortress > 0 and (my_flag or opp_flag):
        fs_my = fortress_score(state, seat) if my_flag else 0.0
        fs_opp = fortress_score(state, 1 - seat) if opp_flag else 0.0
        score += w.fortress * (fs_my - fs_opp)

    # 6.1 残局工兵期权与和棋死锁折现 (2026-09-06 实证：65.4% 和棋局工兵残缺<=2颗)
    # 当全盘工兵残缺，且双方军旗均处于地雷保护下时，进攻期权消失，估值向和棋(0.0)折现收敛
    total_gong = my_counts.get((my, Rank.GONG), 0) + opp_counts.get((opp, Rank.GONG), 0)
    if total_gong <= 2 and state.ply > 60:
        my_mines = sum(1 for d in state.board.values() if d.revealed and d.color == my and d.rank == Rank.LEI)
        opp_mines = sum(1 for d in state.board.values() if d.revealed and d.color == opp and d.rank == Rank.LEI)
        if my_mines > 0 and opp_mines > 0:
            damping = 0.75 if total_gong <= 1 else 0.85
            score *= damping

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
