"""回归测试：Value 标签必须按**棋子颜色**定参考系，不能按引擎座位号。

背景（2026-09-18 根因）：`list.cfg` 的 winner 是文件名前后顺序的 P1/P2 索引
（1=P1、2=P2），而 `st.turn` 是引擎座位号；引擎恒从 seat 0 起走，且"首翻定色"
让 **seat 0 ≡ 该文件先手方**。旧实现写的是

    val_class = 0 if final_winner == st.turn else 2

于是当"先手方不是 P1"时（实测约占一半对局）标签整体写反；而 `material_diff`
（通道 25）用的是同一个 `st.turn`，所以探针上出现"子力领先反而判负"的反转。
正确桥接是颜色：码段 1-12（'r'）≡ P1、码段 13-24（'b'）≡ P2
（实证：scratch/p3_label_frame_decision.py —— 按颜色时 test/val/train 子力方向
AUC 0.7602/0.8501/0.7820，与引擎独立终局判定 63/63 一致；按座位号只有 34/63）。
"""
from __future__ import annotations

import os
import sys
import unittest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from junqi.config import RuleConfig  # noqa: E402
from junqi.dataset import WINNER_CODE_TO_COLOR, process_single_game  # noqa: E402
from junqi.replay import SAV_RANK, SavGame  # noqa: E402
from junqi.rules import CAMPS, COMPOSITION, COLS, PLAY_POSITIONS  # noqa: E402

RANK_TO_CODE = {v: k for k, v in SAV_RANK.items()}


def _table() -> list:
    """构造一张合法身份表：50 子放在非行营格，行营留 0。

    前 25 个 PLAY_POSITIONS 放 'r'（码段 1-12），后 25 个放 'b'（码段 13-24）。
    """
    cells = list(PLAY_POSITIONS)
    codes = []
    for color in ("r", "b"):
        base = 0 if color == "r" else 12
        for rank, n in COMPOSITION.items():
            codes.extend([base + RANK_TO_CODE[rank]] * n)
    assert len(cells) == len(codes) == 50
    table = [0] * 60
    for (r, c), code in zip(cells, codes):
        table[r * COLS + c] = code
    return table, cells


class TestLabelColorFrame(unittest.TestCase):
    def setUp(self):
        self.cfg = RuleConfig()
        self.table, self.cells = _table()

    def _run(self, first_flip_color: str, winner_code: int, reason_code: int = 1):
        """第一手翻 first_flip_color 的子（决定 seat 0 的颜色），随后交替翻子。"""
        first = self.cells[0] if first_flip_color == "r" else self.cells[25]
        order = [first] + [c for c in self.cells[:6] if c != first]
        moves = tuple((c[0] * COLS + c[1], c[0] * COLS + c[1], 1) for c in order)
        game = SavGame(path="synthetic.sav", table=tuple(self.table), moves=moves)
        meta = {"reason_code": reason_code, "winner": winner_code,
                "moves_count": len(moves)}
        return process_single_game(game, self.cfg, meta_record=meta)

    def test_winner_code_to_color_convention(self):
        """P1(winner=1) ≡ 身份表码段 1-12（'r'），P2 ≡ 13-24（'b'）。"""
        self.assertEqual(WINNER_CODE_TO_COLOR, {1: "r", 2: "b"})

    def test_labels_follow_color_not_seat_index(self):
        """先手方是 'b'(=P2) 而 P1('r') 获胜时，seat0 的手必须判 Loss。

        旧实现在此会给出 [0,2,0,2,...]（把 seat0 当成 P1）⇒ 本测试即为回归守卫。
        """
        samples = self._run(first_flip_color="b", winner_code=1)
        self.assertGreaterEqual(len(samples), 4)
        labels = [s["val_class"] for s in samples]
        values = [s["value"] for s in samples]
        self.assertEqual(labels[:4], [2, 0, 2, 0], f"实际 {labels}")
        self.assertEqual(values[:4], [-1.0, 1.0, -1.0, 1.0])
        self.assertTrue(all(s["has_value"] for s in samples))

    def test_labels_when_first_mover_is_p1(self):
        """先手方是 'r'(=P1) 且 P1 获胜时，seat0 的手判 Win。"""
        samples = self._run(first_flip_color="r", winner_code=1)
        labels = [s["val_class"] for s in samples]
        self.assertEqual(labels[:4], [0, 2, 0, 2], f"实际 {labels}")

    def test_p1_flip_when_p2_wins(self):
        """先手方是 'r'(=P1) 而 P2('b') 获胜 ⇒ seat0 的手判 Loss。"""
        samples = self._run(first_flip_color="r", winner_code=2)
        labels = [s["val_class"] for s in samples]
        self.assertEqual(labels[:4], [2, 0, 2, 0], f"实际 {labels}")

    def test_draw_and_no_value_branches_unchanged(self):
        """和棋仍为 class1/value0；code 20/24 仍不赋 Value。"""
        draw = self._run(first_flip_color="b", winner_code=3, reason_code=40)
        self.assertTrue(all(s["has_value"] and s["val_class"] == 1
                            and s["value"] == 0.0 for s in draw))
        none_ = self._run(first_flip_color="b", winner_code=3, reason_code=20)
        self.assertTrue(all(not s["has_value"] and s["val_class"] == -1
                            for s in none_))


if __name__ == "__main__":
    unittest.main()
