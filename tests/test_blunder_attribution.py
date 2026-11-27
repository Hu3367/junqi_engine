"""实战对局分差断崖自动捕获与反事实归因管线单元测试（阶段：P2 / P4）。

覆盖契约不变量：
1. 纯公共态物理隔离：改变未翻暗子真实底牌排列不得影响深搜后悔值、归因分类及导出张量（ch35 == 0.0）；
2. 真恶手 vs 纯翻牌坏运气剥离：弃营白送必被捕获并归因为弃营反杀，期望最优翻棋遇坏结果必归为 bad_flip_luck 而非引擎恶手；
3. 对局级（Game-Level）切分零血缘泄漏与 p2_dual_distill .npz / 锚定混合器完全兼容。
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np

from junqi.config import RuleConfig
from junqi.rules import COMPOSITION, PLAY_POSITIONS, Rank
from junqi.state import Action, GameState, Piece


def _make_full_50_state(
    revealed_map: dict[tuple[int, int], tuple[str, Rank]],
    *,
    turn: int = 0,
    seat_color: dict[int, str] | None = None,
    ply: int = 24,
    hidden_seed: int = 1,
) -> GameState:
    """构造满足 50 子完整编制守恒的测试局面（其余非行营空位填未翻暗子或计入 dead）。"""
    import random

    sc = seat_color or {0: "r", 1: "b"}
    rem_pool: list[tuple[str, Rank]] = []
    used_counts: dict[tuple[str, Rank], int] = {}
    for (_, (clr, rk)) in revealed_map.items():
        used_counts[(clr, rk)] = used_counts.get((clr, rk), 0) + 1

    for clr in ("r", "b"):
        for rk, cnt in COMPOSITION.items():
            left = cnt - used_counts.get((clr, rk), 0)
            assert left >= 0, f"超出编制: {clr} {rk}"
            for _ in range(left):
                rem_pool.append((clr, rk))

    board: dict[tuple[int, int], Piece] = {}
    for pos, (clr, rk) in revealed_map.items():
        board[pos] = Piece(clr, rk, True)

    # 先确定性固定公开阵亡列表 dead 与暗子池构成，仅用 hidden_seed 打乱暗子在暗格间的底牌分配
    candidate_hidden = [
        p for p in PLAY_POSITIONS
        if p not in board and p[0] in (0, 10, 11) and p not in ((0, 1), (0, 3), (11, 1), (11, 3))
    ]
    hidden_slots = candidate_hidden[: min(6, len(rem_pool))]
    hidden_cards = list(rem_pool[: len(hidden_slots)])
    dead: list[Piece] = [Piece(clr, rk, True) for clr, rk in rem_pool[len(hidden_slots) :]]

    rng = random.Random(hidden_seed)
    rng.shuffle(hidden_cards)
    for pos, (clr, rk) in zip(hidden_slots, hidden_cards):
        board[pos] = Piece(clr, rk, False)

    return GameState(
        board=board,
        dead=dead,
        seat_color=sc,
        turn=turn,
        first_flip_done=True,
        ply=ply,
        cfg=RuleConfig(),
        quiet=2,
    )


class TestBlunderAttribution(unittest.TestCase):
    def test_public_state_invariance_and_camp_abandon_attribution(self):
        from junqi.blunder_attribution import audit_single_position

        # 红旅长驻守行营 (2,1)，旁有蓝师长 (2,0) 虎视眈眈，(1,1) 为空铁路格；
        # 若红旅长愚蠢出营走 (2,1)->(1,1)，次手即被蓝师长 (2,0)->(1,1) 白吃且丢营！
        # 正解应为红军长 (3,1)->(2,0) 直接吃掉暴露的蓝师长。
        rev = {
            (0, 1): ("r", Rank.QI),
            (11, 1): ("b", Rank.QI),
            (2, 1): ("r", Rank.LV),    # 行营内红旅长
            (3, 1): ("r", Rank.JUN),   # 红军长可一步吃 (2,0) 蓝师长
            (2, 0): ("b", Rank.SHI),   # 暴露的蓝师长
            (8, 2): ("b", Rank.TUAN),
        }
        st_world_a = _make_full_50_state(rev, turn=0, hidden_seed=11)
        st_world_b = _make_full_50_state(rev, turn=0, hidden_seed=999)

        bad_act = Action("move", (2, 1), (1, 1))
        res_a = audit_single_position(
            st_world_a,
            played_act=bad_act,
            depth=2,
            endgame_max_depth=4,
            time_limit_ms=0,
            net=None,
        )
        res_b = audit_single_position(
            st_world_b,
            played_act=bad_act,
            depth=2,
            endgame_max_depth=4,
            time_limit_ms=0,
            net=None,
        )

        # 1. 严格公共态不变量：不同真实暗子排列下，深搜最优动作、后悔值与归因完全一致
        self.assertEqual(res_a["best_action"], res_b["best_action"])
        self.assertAlmostEqual(res_a["engine_regret"], res_b["engine_regret"], places=6)
        self.assertEqual(res_a["root_cause"], res_b["root_cause"])

        # 2. 弃营白送且漏吃师长：后悔值巨大，且归因为弃营遭反杀或漏算吃子
        self.assertGreater(res_a["engine_regret"], 60.0)
        self.assertIn(
            res_a["root_cause"],
            ("camp_abandon_counter", "missed_tactical_kill_or_capture", "material_hang_or_bad_trade"),
        )
        self.assertTrue(res_a["refutation_pv"], "必须生成对手反驳主变 PV")
        self.assertTrue(res_a["reason_cn"], "必须生成可读中文错因解释")

    def test_distinguishes_bad_flip_luck_from_decision_blunder(self):
        from junqi.blunder_attribution import classify_outcome_vs_regret

        # 当引擎翻棋在翻前深搜 regret 接近 0（期望最优），但翻开敌方大子导致 2-ply 评估暴跌 -48 分
        tag = classify_outcome_vs_regret(
            played_kind="flip",
            engine_regret=1.2,
            nn_regret=0.0,
            eval_swing_2ply=-48.5,
            regret_threshold=18.0,
        )
        self.assertEqual(tag, "bad_flip_luck")

        # 当引擎翻棋或走棋在翻前深搜就比最优解低 32 分 -> 真正的决策恶手
        tag_real = classify_outcome_vs_regret(
            played_kind="flip",
            engine_regret=32.0,
            nn_regret=32.0,
            eval_swing_2ply=-40.0,
            regret_threshold=18.0,
        )
        self.assertEqual(tag_real, "decision_blunder")

    def test_end_to_end_mining_game_split_and_npz_export(self):
        from junqi.blunder_attribution import build_anchored_blunder_dataset, run_games_blunder_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            games_dir = os.path.join(tmp, "games")
            os.makedirs(games_dir, exist_ok=True)

            # 造 3 局迷你对局 JSON，确保按对局级切分 train/val 不发生跨局同源泄漏
            for g_idx, seed in enumerate((101, 202, 303)):
                import random
                from junqi.state import deal

                rng = random.Random(seed)
                st = deal(rng, RuleConfig())
                moves = []
                for ply in range(16):
                    acts = st.legal_actions()
                    if not acts or st.is_terminal():
                        break
                    # 故意挑选靠后动作制造一些失误样本
                    act = acts[-1] if ply >= 6 else acts[0]
                    moves.append({
                        "ply": st.ply,
                        "seat": st.turn,
                        "kind": act.kind,
                        "frm": list(act.frm),
                        "to": list(act.to) if act.to else None,
                        "engine": "p4_hybrid" if st.turn == 1 else None,
                    })
                    st = st.apply(act)
                rec = {
                    "seed": seed,
                    "human_seat": 0,
                    "engine_type": "p4_hybrid",
                    "winner": -1,
                    "reason": "no_capture",
                    "plies": st.ply,
                    "moves": moves,
                }
                with open(os.path.join(games_dir, f"game_{g_idx}.json"), "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False)

            out_json = os.path.join(tmp, "bank.json")
            out_md = os.path.join(tmp, "report.md")
            out_ds = os.path.join(tmp, "blunder_ds")

            summary = run_games_blunder_pipeline(
                games_dir=games_dir,
                out_json_path=out_json,
                out_md_path=out_md,
                out_dataset_dir=out_ds,
                model_path="__none__",  # 单测免加载 41MB 权重，加速验证全链路
                min_plies=10,
                max_candidates=24,
                regret_threshold=5.0,
                depth=2,
                endgame_max_depth=3,
                time_limit_ms=120,
                workers=1,
                in_channels=62,
                seed=2026,
            )

            self.assertTrue(os.path.isfile(out_json))
            self.assertTrue(os.path.isfile(out_md))
            self.assertGreaterEqual(summary["valid_games"], 3)

            if summary["exported_train_samples"] > 0:
                tr_path = os.path.join(out_ds, "train.npz")
                self.assertTrue(os.path.isfile(tr_path))
                with np.load(tr_path) as d:
                    self.assertEqual(d["states"].shape[1], 62)
                    # 第 35 通道必须恒为 0.0（零暗子底牌泄漏）
                    self.assertEqual(float(np.abs(d["states"][:, 35]).max()), 0.0)
                    self.assertIn("teacher_act_indices", d)
                    self.assertIn("teacher_act_scores", d)

                meta_path = os.path.join(out_ds, "meta.json")
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                # 严禁同一文件同时出现在 train_games 与 val_games
                overlap = set(meta["train_games"]) & set(meta["val_games"])
                self.assertEqual(overlap, set())

                # 验证锚定混合数据集构建器
                anchor_dir = os.path.join(tmp, "fake_anchor")
                os.makedirs(anchor_dir, exist_ok=True)
                import shutil
                shutil.copyfile(tr_path, os.path.join(anchor_dir, "train.npz"))
                if os.path.isfile(os.path.join(out_ds, "val.npz")):
                    shutil.copyfile(os.path.join(out_ds, "val.npz"), os.path.join(anchor_dir, "val.npz"))
                else:
                    shutil.copyfile(tr_path, os.path.join(anchor_dir, "val.npz"))

                merged_dir = os.path.join(tmp, "merged_ds")
                m_res = build_anchored_blunder_dataset(
                    blunder_dir=out_ds,
                    anchor_dir=anchor_dir,
                    out_dir=merged_dir,
                    blunder_ratio=0.25,
                    max_anchor_samples=32,
                    seed=42,
                )
                self.assertGreater(m_res["merged_train_samples"], 0)
                with np.load(os.path.join(merged_dir, "train.npz")) as md:
                    self.assertEqual(float(np.abs(md["states"][:, 35]).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
