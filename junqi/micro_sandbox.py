"""原生 12×5 同拓扑微缩战区沙盒与严格 50 子守恒局面构造器 (Micro-Combat Sandbox)。

设计目标（阶段归属：P1/P3/P4 评测基准与局部课程学习基础设施）：
1. 拒绝物理改小网格（如 6×5）带来的铁道射程、山界三关口与 3720 维动作索引 OOD 断层；
2. 在真实 12×5 棋盘上通过“将其余 32~42 枚无关子力预置入 dead 阵亡池”，构造 8~16 子的高密度局部快战局：
   - 严格保证红蓝各 25 枚编制守恒（len(board) + len(dead) == 50），62ch 剩余记牌编码器与扛旗清雷规则 100% 原生兼容；
   - 严格保证双方各有 1 枚军旗在盘，单局平均 20~50 手即自然分出拔旗/困毙胜负，无需任何违规中间奖励；
3. 提供四大正交实战微战区轨道：
   - `half_board_brawl`   : 半场五营封锁战区（等效 6×5 小棋盘快战，坐标零损耗迁移）
   - `fortress_breaker`   : 优势破铁桶阵拔旗攻坚局（专测与专练优势转化率、根治 70 步磨和循环）
   - `bomb_commander_duel`: 核威慑走位与腾营救主局（裸露司/军 vs 明炸弹与行营腾挪）
   - `open_endgame_sprint`: 零暗子纯明棋决胜残局（hidden=0 完全信息算路与收官比拼）
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

from .config import RuleConfig
from .rules import CAMPS, COMPOSITION, PLAY_POSITIONS, Rank, in_board, is_camp, is_rail
from .state import GameState, Piece

MICRO_TRACKS: Tuple[str, ...] = (
    "half_board_brawl",
    "fortress_breaker",
    "bomb_commander_duel",
    "open_endgame_sprint",
)

ENCIRCLEMENT_TRACKS: Tuple[str, ...] = (
    "encirclement_2v1",
    "simplify_3v2",
)

BREAKTHROUGH_TRACKS: Tuple[str, ...] = (
    "encirclement_2v1",
    "simplify_3v2",
    "sapper_escort",
)

ALL_MICRO_TRACKS: Tuple[str, ...] = MICRO_TRACKS + BREAKTHROUGH_TRACKS


def make_conserved_state(
    board: Dict[Tuple[int, int], Piece],
    *,
    turn: int = 0,
    seat_color: Optional[Dict[int, str]] = None,
    quiet: int = 0,
    ply: int = 40,
    cfg: Optional[RuleConfig] = None,
    first_flip_done: bool = True,
    require_both_flags: bool = True,
) -> GameState:
    """从给定棋盘字典构造严格满足 50 子编制守恒的合法 GameState。

    未出现在 `board` 中的剩余编制棋子自动补入 `dead`（已阵亡明子），从而保证：
    - `len(board) + len(dead) == 50`；
    - `remaining_types()` 暗子池计数精确无偏；
    - `flag_needs_mines_cleared` 按盘面实际剩余地雷数准确解锁扛旗。
    """
    cfg = cfg or RuleConfig()
    sc = dict(seat_color) if seat_color is not None else {0: "r", 1: "b"}

    used = {"r": Counter(), "b": Counter()}
    clean_board: Dict[Tuple[int, int], Piece] = {}
    for pos, pc in board.items():
        if not in_board(pos):
            raise ValueError(f"非法棋盘坐标: {pos}")
        if is_camp(pos) and not pc.revealed:
            raise ValueError(f"行营格不得放置未翻暗子: {pos}")
        if is_camp(pos) and pc.rank in (Rank.LEI, Rank.QI):
            raise ValueError(f"行营格不得放置地雷或军旗: {pos} -> {pc}")
        if pc.color not in ("r", "b"):
            raise ValueError(f"非法棋子颜色: {pc}")
        used[pc.color][pc.rank] += 1
        if used[pc.color][pc.rank] > COMPOSITION[pc.rank]:
            raise ValueError(
                f"{pc.color} 方 {pc.rank.name} 数量超编: "
                f"{used[pc.color][pc.rank]} > {COMPOSITION[pc.rank]}"
            )
        clean_board[pos] = pc

    if require_both_flags:
        for clr in ("r", "b"):
            if used[clr][Rank.QI] != 1:
                raise ValueError(f"对局进行态必须包含 {clr} 方唯一军旗在盘，当前={used[clr][Rank.QI]}")

    dead: List[Piece] = []
    for clr in ("r", "b"):
        for rk, max_cnt in COMPOSITION.items():
            rem_dead = max_cnt - used[clr][rk]
            for _ in range(rem_dead):
                dead.append(Piece(clr, rk, revealed=True))

    return GameState(
        board=clean_board,
        dead=dead,
        seat_color=sc,
        turn=turn,
        first_flip_done=first_flip_done,
        ply=ply,
        cfg=cfg,
        quiet=quiet,
    )


def _pick_free(rng: random.Random, candidates: Iterable[Tuple[int, int]],
               occupied: Dict[Tuple[int, int], Piece]) -> Tuple[int, int]:
    avail = [p for p in candidates if p not in occupied]
    if not avail:
        raise RuntimeError("候选格点已耗尽")
    return rng.choice(avail)


def _gen_half_board_brawl(rng: random.Random, cfg: RuleConfig) -> GameState:
    """半场五营微缩战区（rows 5..11 核心交火带，等效 6×5 小棋盘快战，总盘面 13~15 子）。"""
    board: Dict[Tuple[int, int], Piece] = {}
    lower_camps = [(7, 1), (7, 3), (8, 2), (9, 1), (9, 3)]
    lower_play = [p for p in PLAY_POSITIONS if p[0] >= 5]

    # 双方军旗与单颗护旗雷（其余 2 雷已阵亡，挖掉唯一护雷即可扛旗）
    r_flag = rng.choice([(11, 1), (11, 3)])
    b_flag = rng.choice([(5, 1), (5, 3), (6, 4), (6, 0)])
    board[r_flag] = Piece("r", Rank.QI, True)
    board[b_flag] = Piece("b", Rank.QI, True)

    r_mine_cands = [p for p in [(10, r_flag[1]), (11, 2), (10, 2)] if p not in board]
    b_mine_cands = [p for p in [(6, 1), (6, 3), (5, 2), (6, 2)] if p not in board and not is_camp(p)]
    board[_pick_free(rng, r_mine_cands, board)] = Piece("r", Rank.LEI, True)
    board[_pick_free(rng, b_mine_cands, board)] = Piece("b", Rank.LEI, True)

    # 各占 1 个下半场边营支点，留出 3 个空营供争夺
    side_camps = [(7, 1), (7, 3), (9, 1), (9, 3)]
    rng.shuffle(side_camps)
    board[side_camps[0]] = Piece("b", rng.choice([Rank.SHI, Rank.LV]), True)
    board[side_camps[1]] = Piece("r", rng.choice([Rank.SHI, Rank.LV]), True)

    # 双方主力与工兵在下半场明牌对峙（子力基本均势）
    r_maj = rng.choice([Rank.JUN, Rank.SHI])
    b_maj = r_maj
    board[_pick_free(rng, [p for p in lower_play if p[0] >= 8], board)] = Piece("r", r_maj, True)
    board[_pick_free(rng, [p for p in lower_play if 5 <= p[0] <= 8], board)] = Piece("b", b_maj, True)
    board[_pick_free(rng, lower_play, board)] = Piece("r", Rank.GONG, True)
    board[_pick_free(rng, lower_play, board)] = Piece("b", Rank.GONG, True)

    # 4 枚半场暗子（红蓝各 2 枚中小战术子/炸弹，制造紧凑翻牌期权）
    hidden_pool = [
        ("r", rng.choice([Rank.ZHA, Rank.TUAN, Rank.YING])),
        ("r", rng.choice([Rank.GONG, Rank.LIAN, Rank.PAI])),
        ("b", rng.choice([Rank.ZHA, Rank.TUAN, Rank.YING])),
        ("b", rng.choice([Rank.GONG, Rank.LIAN, Rank.PAI])),
    ]
    rng.shuffle(hidden_pool)
    for clr, rk in hidden_pool:
        sq = _pick_free(rng, [p for p in lower_play if 6 <= p[0] <= 10], board)
        board[sq] = Piece(clr, rk, revealed=False)

    return make_conserved_state(board, turn=0, quiet=rng.randint(0, 10), ply=56, cfg=cfg)


def _gen_fortress_breaker(rng: random.Random, cfg: RuleConfig) -> GameState:
    """优势破铁桶阵拔旗攻坚局（红方执先手握 +140~+180 分显著优势，考验能否在 70 步内清雷拔旗）。"""
    board: Dict[Tuple[int, int], Piece] = {}
    b_flag = rng.choice([(0, 1), (0, 3)])
    r_flag = rng.choice([(11, 1), (11, 3)])
    board[b_flag] = Piece("b", Rank.QI, True)
    board[r_flag] = Piece("r", Rank.QI, True)

    # 蓝方防守阵型：2 颗护旗地雷 + 1 营内守将 + 1 外围机动子（无工兵或仅 1 弱子）
    b_mines = [(1, b_flag[1]), (0, 2)]
    for mp in b_mines:
        board[mp] = Piece("b", Rank.LEI, True)
    guard_camp = (2, 1) if b_flag == (0, 1) else (2, 3)
    board[guard_camp] = Piece("b", rng.choice([Rank.SHI, Rank.TUAN]), True)
    board[_pick_free(rng, [(3, 2), (4, 1), (4, 3), (2, 2)], board)] = Piece(
        "b", rng.choice([Rank.LV, Rank.YING, Rank.PAI]), True
    )

    # 红方攻坚兵团：司令/军长 + 炸弹 + 双工兵 + 旅/团长（压过河界）
    board[(10, r_flag[1])] = Piece("r", Rank.LEI, True)
    rail_front = [p for p in PLAY_POSITIONS if is_rail(p) and 3 <= p[0] <= 8]
    mid_zone = [p for p in PLAY_POSITIONS if 2 <= p[0] <= 7]
    board[_pick_free(rng, mid_zone, board)] = Piece("r", Rank.SI, True)
    board[_pick_free(rng, rail_front, board)] = Piece("r", Rank.ZHA, True)
    board[_pick_free(rng, rail_front, board)] = Piece("r", Rank.GONG, True)
    board[_pick_free(rng, [p for p in PLAY_POSITIONS if 5 <= p[0] <= 10], board)] = Piece("r", Rank.GONG, True)
    board[_pick_free(rng, [(4, 1), (4, 3), (3, 2), (5, 2)], board)] = Piece("r", Rank.LV, True)

    # 可选 2 枚尾盘暗子（红蓝各 1）防止完全死板但几乎无运气波动
    board[_pick_free(rng, [p for p in PLAY_POSITIONS if 1 <= p[0] <= 4], board)] = Piece("b", Rank.PAI, False)
    board[_pick_free(rng, [p for p in PLAY_POSITIONS if 6 <= p[0] <= 9], board)] = Piece("r", Rank.TUAN, False)

    return make_conserved_state(board, turn=0, quiet=rng.randint(0, 12), ply=88, cfg=cfg)


def _gen_bomb_commander_duel(rng: random.Random, cfg: RuleConfig) -> GameState:
    """核威慑走位与腾营救主局（双方均有司令/军长与明炸弹在场，考验避险走位与核武兑子）。"""
    board: Dict[Tuple[int, int], Piece] = {}
    board[rng.choice([(11, 1), (11, 3)])] = Piece("r", Rank.QI, True)
    board[rng.choice([(0, 1), (0, 3)])] = Piece("b", Rank.QI, True)
    board[(10, 2)] = Piece("r", Rank.LEI, True)
    board[(1, 2)] = Piece("b", Rank.LEI, True)

    # 双方司令在营外铁道/前线暴露，炸弹伺机猎杀，另有一枚小子驻营（可腾笼换鸟）
    r_si_sq = rng.choice([(6, 0), (6, 4), (7, 2), (8, 0)])
    b_si_sq = (11 - r_si_sq[0], 4 - r_si_sq[1])
    board[r_si_sq] = Piece("r", Rank.SI, True)
    board[b_si_sq] = Piece("b", Rank.SI, True)

    # 营内占窝小子
    r_occ_camp = rng.choice([(7, 1), (7, 3), (8, 2)])
    b_occ_camp = (11 - r_occ_camp[0], 4 - r_occ_camp[1])
    board[r_occ_camp] = Piece("r", Rank.LIAN, True)
    board[b_occ_camp] = Piece("b", Rank.LIAN, True)

    # 双方各 1 明炸弹 + 1 师/旅长 + 1 工兵（对称均衡开局，纯拼核威慑操控）
    r_zha_cands = [p for p in [(8, 4), (9, 0), (7, 4), (9, 2)] if p not in board]
    r_zha_sq = rng.choice(r_zha_cands)
    b_zha_sq = (11 - r_zha_sq[0], 4 - r_zha_sq[1])
    board[r_zha_sq] = Piece("r", Rank.ZHA, True)
    board[b_zha_sq] = Piece("b", Rank.ZHA, True)

    r_gong_sq = _pick_free(rng, [(10, 0), (10, 4), (9, 4), (8, 1)], board)
    b_gong_sq = (11 - r_gong_sq[0], 4 - r_gong_sq[1])
    board[r_gong_sq] = Piece("r", Rank.GONG, True)
    board[b_gong_sq] = Piece("b", Rank.GONG, True)

    # 2 枚对称暗子
    h_sq = _pick_free(rng, [(5, 0), (5, 2), (5, 4)], board)
    board[h_sq] = Piece("r", Rank.SHI, False)
    board[(11 - h_sq[0], 4 - h_sq[1])] = Piece("b", Rank.SHI, False)

    return make_conserved_state(board, turn=0, quiet=rng.randint(0, 8), ply=72, cfg=cfg)


def _gen_open_endgame_sprint(rng: random.Random, cfg: RuleConfig) -> GameState:
    """零暗子纯明棋决胜残局（hidden=0，10~12 子全明牌对抗，零翻牌运气）。"""
    board: Dict[Tuple[int, int], Piece] = {}
    r_flag = rng.choice([(11, 1), (11, 3)])
    b_flag = rng.choice([(0, 1), (0, 3)])
    board[r_flag] = Piece("r", Rank.QI, True)
    board[b_flag] = Piece("b", Rank.QI, True)
    board[(10, r_flag[1])] = Piece("r", Rank.LEI, True)
    board[(1, b_flag[1])] = Piece("b", Rank.LEI, True)

    mid_rails = [p for p in PLAY_POSITIONS if is_rail(p) and 2 <= p[0] <= 9]
    mid_all = [p for p in PLAY_POSITIONS if 2 <= p[0] <= 9]

    # 红方稍具先手配置或动态不对称配置（配对换边后严格公平）
    r_roster = [Rank.JUN, Rank.LV, Rank.TUAN, Rank.GONG]
    b_roster = [Rank.SHI, Rank.ZHA, Rank.YING, Rank.GONG]
    if rng.random() < 0.5:
        r_roster, b_roster = [Rank.SI, Rank.TUAN, Rank.PAI, Rank.GONG], [Rank.JUN, Rank.LV, Rank.LIAN, Rank.GONG]

    for rk in r_roster:
        pool_sq = mid_rails if rk == Rank.GONG else mid_all
        board[_pick_free(rng, pool_sq, board)] = Piece("r", rk, True)
    for rk in b_roster:
        pool_sq = mid_rails if rk == Rank.GONG else mid_all
        board[_pick_free(rng, pool_sq, board)] = Piece("b", rk, True)

    return make_conserved_state(board, turn=0, quiet=rng.randint(0, 10), ply=110, cfg=cfg)


def _gen_encirclement_2v1(rng: random.Random, cfg: RuleConfig) -> GameState:
    """2v1 同等以上双子围杀单子残局（双方无工兵，防守方从行营起步，专练与专测逼着封营围杀）。"""
    board: Dict[Tuple[int, int], Piece] = {}
    r_flag = rng.choice([(11, 1), (11, 3)])
    b_flag = rng.choice([(0, 1), (0, 3)])
    board[r_flag] = Piece("r", Rank.QI, True)
    board[b_flag] = Piece("b", Rank.QI, True)
    board[(10, r_flag[1])] = Piece("r", Rank.LEI, True)
    board[(1, b_flag[1])] = Piece("b", Rank.LEI, True)

    camps = sorted(CAMPS)
    d_pos = rng.choice(camps)
    board[d_pos] = Piece("b", Rank.LV, True)

    atk_ranks = rng.choice([
        (Rank.SHI, Rank.SHI),
        (Rank.SI, Rank.LV),
        (Rank.LV, Rank.LV),
    ])
    cands = [p for p in PLAY_POSITIONS if p not in board]
    rng.shuffle(cands)
    board[cands[0]] = Piece("r", atk_ranks[0], True)
    board[cands[1]] = Piece("r", atk_ranks[1], True)

    return make_conserved_state(board, turn=0, quiet=0, ply=120, cfg=cfg)


def _gen_simplify_3v2(rng: random.Random, cfg: RuleConfig) -> GameState:
    """3v2 双营防守降维围杀残局（双方无工兵，防守方双子驻营，专练先强兑 1 枚化归 2v1 再围杀）。"""
    board: Dict[Tuple[int, int], Piece] = {}
    r_flag = rng.choice([(11, 1), (11, 3)])
    b_flag = rng.choice([(0, 1), (0, 3)])
    board[r_flag] = Piece("r", Rank.QI, True)
    board[b_flag] = Piece("b", Rank.QI, True)
    board[(10, r_flag[1])] = Piece("r", Rank.LEI, True)
    board[(1, b_flag[1])] = Piece("b", Rank.LEI, True)

    camps = list(sorted(CAMPS))
    rng.shuffle(camps)
    board[camps[0]] = Piece("b", Rank.LV, True)
    board[camps[1]] = Piece("b", Rank.LV, True)

    atk_ranks = rng.choice([
        (Rank.SI, Rank.LV, Rank.LV),
        (Rank.SHI, Rank.SHI, Rank.LV),
        (Rank.JUN, Rank.SHI, Rank.LV),
    ])
    cands = [p for p in PLAY_POSITIONS if p not in board]
    rng.shuffle(cands)
    for i, rk in enumerate(atk_ranks):
        board[cands[i]] = Piece("r", rk, True)

    return make_conserved_state(board, turn=0, quiet=0, ply=120, cfg=cfg)


def _gen_sapper_escort(rng: random.Random, cfg: RuleConfig) -> GameState:
    """工兵护航排雷攻坚残局（专治“大子占优+手握活工兵却 70 步不破阵”痛点）：
    红方握 2 枚重兵 + 1~2 枚工兵，蓝方 1~2 颗护旗雷 + 1~2 枚护雷守军占营看守，
    考验大子先驱离/清剿护雷守军、再护送工兵沿铁道安全排雷扛旗的协同战役。
    """
    board: Dict[Tuple[int, int], Piece] = {}
    r_flag = rng.choice([(11, 1), (11, 3)])
    b_flag = rng.choice([(0, 1), (0, 3)])
    board[r_flag] = Piece("r", Rank.QI, True)
    board[b_flag] = Piece("b", Rank.QI, True)

    # 蓝方 1~2 颗护旗地雷 + 1~2 枚贴雷守军（驻营或铁道看守）
    board[(1, b_flag[1])] = Piece("b", Rank.LEI, True)
    if rng.random() < 0.65:
        mine2 = (0, 2) if (0, 2) not in board else (1, 2)
        board[mine2] = Piece("b", Rank.LEI, True)
    guard_camp = (2, 1) if b_flag == (0, 1) else (2, 3)
    board[guard_camp] = Piece("b", rng.choice([Rank.LV, Rank.TUAN]), True)
    guard2_sq = _pick_free(rng, [(1, 2), (2, 2), (3, 2), (2, 0), (2, 4)], board)
    board[guard2_sq] = Piece("b", rng.choice([Rank.YING, Rank.LIAN, Rank.PAI]), True)
    if rng.random() < 0.35:
        board[_pick_free(rng, [(4, 1), (4, 3), (5, 0), (5, 4)], board)] = Piece("b", Rank.GONG, True)

    # 红方 1 颗自家护旗雷 + 2 枚重兵护航 + 1~2 枚工兵（起步在中后场，需主动协同前压）
    board[(10, r_flag[1])] = Piece("r", Rank.LEI, True)
    escort_ranks = rng.choice([(Rank.SI, Rank.SHI), (Rank.JUN, Rank.SHI), (Rank.SHI, Rank.SHI)])
    mid_lower = [p for p in PLAY_POSITIONS if 4 <= p[0] <= 9]
    lower_rails = [p for p in PLAY_POSITIONS if is_rail(p) and 5 <= p[0] <= 10]
    board[_pick_free(rng, [(7, 1), (7, 3), (8, 2), (5, 0), (5, 4), (6, 2)], board)] = Piece("r", escort_ranks[0], True)
    board[_pick_free(rng, mid_lower, board)] = Piece("r", escort_ranks[1], True)
    board[_pick_free(rng, lower_rails, board)] = Piece("r", Rank.GONG, True)
    if rng.random() < 0.55:
        board[_pick_free(rng, [(9, 1), (9, 3), (10, 0), (10, 4)], board)] = Piece("r", Rank.GONG, True)

    return make_conserved_state(board, turn=0, quiet=rng.randint(0, 8), ply=104, cfg=cfg)


def gen_micro_scenario(kind: str, rng: random.Random,
                       cfg: Optional[RuleConfig] = None) -> GameState:
    """按轨道类型生成一局合法且未终局的 12×5 同拓扑微战区初始局面。"""
    cfg = cfg or RuleConfig()
    builders = {
        "half_board_brawl": _gen_half_board_brawl,
        "fortress_breaker": _gen_fortress_breaker,
        "bomb_commander_duel": _gen_bomb_commander_duel,
        "open_endgame_sprint": _gen_open_endgame_sprint,
        "encirclement_2v1": _gen_encirclement_2v1,
        "simplify_3v2": _gen_simplify_3v2,
        "sapper_escort": _gen_sapper_escort,
    }
    if kind not in builders:
        raise ValueError(f"未知微战区轨道: {kind}，可选: {ALL_MICRO_TRACKS}")

    for _ in range(32):
        st = builders[kind](rng, cfg)
        if not st.is_terminal() and len(st.legal_actions()) >= 2:
            return st
    raise RuntimeError(f"无法为轨道 {kind} 生成有效非终局局面")
