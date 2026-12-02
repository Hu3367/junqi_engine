"""临床回归测试：对局 games/game_20261202_211537.json 根因修复防回归护栏（Stage: P1 / P4）。

覆盖四项经实战审计确认的机理根因：
1. `eval_expert` §2.3：`_combat_order` 纳入炸弹且 `cmat_diff >= 65` 改用连续斜坡，根除 +92 分垂直断崖诱发 Ply 37 弃营入死棺；
2. `eval_expert` §6.1：仅按领先方工兵 vs 落后方明雷单边折现，根除落败方自杀己方工兵获假红利，同时保留优势方保护唯一活工兵（Game 2 Ply 143）；
3. `HybridDecisionEngine`：V7 0-ply Policy 先验按阶段严格限幅（恒小于排长 18.0，纯明残局压至 <= 3.15），根除低熵尖峰先验压翻 C++ d=4/5 救子（Ply 87/93）与残局守营（Ply 197/205）；
4. `HybridDecisionEngine`：1-ply 后继态严格 SEE 反吃/反炸静态拦截，根除撞炸弹（Ply 123）与漏悬子（Ply 93）释放虚假正向 `macro_cliff`。
"""
from __future__ import annotations

import json
import os
import random

import pytest

from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import eval_expert_auto, make_cpp_weights
from junqi.eval_expert import evaluate_expert
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.nnue import ensure_default_nnue_loaded
from junqi.rules import Rank
from junqi.search import compute_root_urgency_adjustment
from junqi.state import Action, GameState, Piece, deal, position_key

GAME_PATH = os.path.join("games", "game_20261202_211537.json")


def _replay_positions(indices: set[int]):
    if not os.path.exists(GAME_PATH):
        pytest.skip(f"对局样本 {GAME_PATH} 不存在")
    with open(GAME_PATH, encoding="utf-8") as f:
        rec = json.load(f)
    st = deal(random.Random(int(rec["seed"])), RuleConfig())
    seen: dict = {}
    out = {}
    all_states = []
    for idx, m in enumerate(rec["moves"]):
        pk = position_key(st)
        seen[pk] = seen.get(pk, 0) + 1
        all_states.append(st.copy())
        if idx in indices:
            out[idx] = (st.copy(), dict(seen))
        act = Action(m["kind"], tuple(m["frm"]), tuple(m["to"]) if m.get("to") else None)
        st = st.apply(act)
    return out, all_states


def test_eval_expert_parity_and_no_vertical_cliff_on_game20261202():
    """206 手全盘 Python/C++ 估值逐位一致（<1e-11），且 Ply 37 不再因 cmat_diff=65 断崖虚涨 +50 分。"""
    ensure_default_nnue_loaded()
    pos_map, all_states = _replay_positions({37})
    w0 = EvalWeights(nnue_weight=0.0)
    cw0 = make_cpp_weights(w0)
    wn = EvalWeights(nnue_weight=0.25)
    cwn = make_cpp_weights(wn)

    max_diff = 0.0
    for st in all_states:
        for seat in (0, 1):
            max_diff = max(max_diff, abs(evaluate_expert(st, seat, w0) - eval_expert_auto(st, seat, w0, cw0)))
            max_diff = max(max_diff, abs(evaluate_expert(st, seat, wn) - eval_expert_auto(st, seat, wn, cwn)))
    assert max_diff < 1e-11, f"Python/C++ eval_expert parity violated: max_diff={max_diff:.3e}"

    # Ply 37: R军(9,1)* x B连(8,0) -> B军(9,0)->(9,1)* 必须显著净亏（绝不再接近 0 持平）
    s37, _ = pos_map[37]
    s38 = s37.apply(Action("move", (9, 1), (8, 0)))
    s39 = s38.apply(Action("move", (9, 0), (9, 1)))
    ev37 = evaluate_expert(s37, 1, w0)
    ev39 = evaluate_expert(s39, 1, w0)
    assert ev39 < ev37 - 15.0, (
        f"Ply 37 abandoning camp (9,1)* to B军 should clearly lose eval: ev37={ev37:.1f}, ev39={ev39:.1f}"
    )


def test_trailing_side_losing_own_sapper_never_gets_damping_reward():
    """§6.1 残局折现严守单边语义：败势方失去己方工兵而领先方仍有 2 枚明工兵时，败势方估值绝不能反而上升。"""
    cfg = RuleConfig()
    # 构造 ply=120：蓝方大优且有 2 枚明工兵，红方大劣且有 1 枚明工兵与 2 枚明雷
    base_board = {
        (0, 1): Piece("r", Rank.LEI, True),
        (1, 4): Piece("r", Rank.LEI, True),
        (8, 4): Piece("r", Rank.QI, True),
        (4, 1): Piece("r", Rank.JUN, True),
        (0, 2): Piece("r", Rank.GONG, True),
        (10, 0): Piece("b", Rank.QI, True),
        (5, 3): Piece("b", Rank.LEI, True),
        (1, 3): Piece("b", Rank.SI, True),
        (6, 4): Piece("b", Rank.SHI, True),
        (9, 1): Piece("b", Rank.SHI, True),
        (7, 3): Piece("b", Rank.GONG, True),
        (0, 0): Piece("b", Rank.GONG, True),
    }
    # 补全已阵亡清单使活子计数与盘面一致
    from junqi.rules import COMPOSITION
    alive = {}
    for pc in base_board.values():
        alive[(pc.color, pc.rank)] = alive.get((pc.color, pc.rank), 0) + 1
    dead_before = []
    for clr in ("r", "b"):
        for rk, total in COMPOSITION.items():
            for _ in range(total - alive.get((clr, rk), 0)):
                dead_before.append(Piece(clr, rk, True))
    st_before = GameState(
        board=dict(base_board), dead=tuple(dead_before),
        seat_color={0: "b", 1: "r"}, turn=1, first_flip_done=True, ply=120, cfg=cfg,
    )
    board_after = dict(base_board)
    lost_gong = board_after.pop((0, 2))
    st_after = GameState(
        board=board_after, dead=tuple(dead_before + [lost_gong]),
        seat_color={0: "b", 1: "r"}, turn=1, first_flip_done=True, ply=122, cfg=cfg,
    )
    w0 = EvalWeights(nnue_weight=0.0)
    ev_before = evaluate_expert(st_before, 1, w0)
    ev_after = evaluate_expert(st_after, 1, w0)
    assert ev_after < ev_before - 25.0, (
        f"Losing own sapper while opponent still holds 2 live sappers must hurt trailing side: "
        f"before={ev_before:.1f}, after={ev_after:.1f}"
    )


def test_unquiesced_recapture_and_see_guard():
    """1-ply 未静态结算反吃/反炸守卫：准确识别 Ply 123 撞炸弹与 Ply 93 同级司令无法挽回白吃工兵。"""
    pos_map, _ = _replay_positions({93, 123})
    s123, _ = pos_map[123]
    a123 = Action("move", (8, 0), (8, 1))  # R司令(8,0) x B军长(8,1)，紧邻 B炸弹(8,2)*
    assert HybridDecisionEngine._has_unquiesced_enemy_recapture(s123, a123, s123.apply(a123))

    s93, _ = pos_map[93]
    a93 = Action("move", (2, 1), (2, 2))   # R师长(2,1)* x B旅长(2,2)，留 R工兵(3,0) 给 B司令(6,0) 白吃
    assert HybridDecisionEngine._has_unquiesced_enemy_recapture(s93, a93, s93.apply(a93))


def test_outgunned_camp_steal_urgency_penalty():
    """纯明残局劣势防守方驻营子邻格有敌明子可一步抢营时，弃营空走必须触发 -12.0 守营惩罚。"""
    pos_map, _ = _replay_positions({191, 197, 205})
    s191, _ = pos_map[191]
    assert compute_root_urgency_adjustment(s191, Action("move", (2, 1), (1, 0))) <= -12.0
    s197, _ = pos_map[197]
    assert compute_root_urgency_adjustment(s197, Action("move", (4, 1), (5, 2))) <= -12.0
    s205, _ = pos_map[205]
    assert compute_root_urgency_adjustment(s205, Action("move", (4, 1), (5, 2))) <= -12.0


def test_game20261202_clinical_decisions_fixed():
    """生产配置 V7.4_Soup 混合引擎在标准钟下全面消除本局 5 处关键实战昏招（Ply 37/87/93/197/205）。"""
    ensure_default_nnue_loaded()
    model_p = "models/v7_4_soup_74ch_wdl_rl.pt"
    if not os.path.exists(model_p):
        model_p = "models/v7_2_74ch_wdl_rl.pt"
    if not os.path.exists(model_p):
        pytest.skip("V7 模型不存在")

    pos_map, _ = _replay_positions({37, 87, 93, 197, 205})
    hyb = HybridDecisionEngine(
        model_path=model_p, tactical_depth=3, time_limit_ms=1400, seed=42
    )

    # Ply 37: 不再弃 (9,1)* 营吃连长把 (9,1)* 让给受困 B军长
    s37, hc37 = pos_map[37]
    av37 = {k for k, v in hc37.items() if v >= 2}
    hyb.reset()
    a37 = hyb.choose_actions(s37, topn=2, avoid=av37, history_counts=hc37)[0][0]
    assert a37 != Action("move", (9, 1), (8, 0)), f"Ply 37 still abandoned camp (9,1)*: {a37}"

    # Ply 87: 立即撤离被 B司令(8,0) 直瞄的 R营长(6,0)
    s87, hc87 = pos_map[87]
    av87 = {k for k, v in hc87.items() if v >= 2}
    hyb.reset()
    a87 = hyb.choose_actions(s87, topn=2, avoid=av87, history_counts=hc87)[0][0]
    assert a87.kind == "move" and a87.frm == (6, 0), f"Ply 87 failed to save R营长(6,0): {a87}"

    # Ply 93: 挡轨或撤离救 R工兵(3,0)，绝不因 1-ply 假暴涨贪吃 B旅长白送工兵
    s93, hc93 = pos_map[93]
    av93 = {k for k, v in hc93.items() if v >= 2}
    hyb.reset()
    a93 = hyb.choose_actions(s93, topn=2, avoid=av93, history_counts=hc93)[0][0]
    assert a93 != Action("move", (2, 1), (2, 2)), f"Ply 93 hung R工兵(3,0) for B旅长: {a93}"

    # Ply 197 & Ply 205: 纯明大劣残局死守铁营 (4,1)*，绝不把 R军长赶出营外
    for ply_i in (197, 205):
        si, hci = pos_map[ply_i]
        avi = {k for k, v in hci.items() if v >= 2}
        hyb.reset()
        ai = hyb.choose_actions(si, topn=2, avoid=avi, history_counts=hci)[0][0]
        assert not (ai.kind == "move" and ai.frm == (4, 1)), (
            f"Ply {ply_i} dragged outgunned R军长 out of camp (4,1)*: {ai}"
        )
