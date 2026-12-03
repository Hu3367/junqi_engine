"""Tkinter 人机对战界面（参照手机 App 截图风格，棋子贴图取自 APK 原版资源）。

  python -m junqi gui

操作：点选己方明子 → 红框选中并高亮合法落点 → 点落点走子/吃子；
点暗子两次确认翻开。右侧可设 AI 棋力、发牌种子（同种子同布局，便于复现检验）、
查看剩余暗子构成和对局记录。提示按钮用 AI 给你推荐一步（金框标注）。
棋子贴图由 gen_assets.py 从 APK 精灵表切片生成（assets_app/cells/），
缺文件时自动回退到矢量绘制。
"""
from __future__ import annotations

import json
import math
import os
import queue
import random
import threading
import time
import tkinter as tk
from collections import Counter
from tkinter import messagebox

from .ai import Agent
from .config import EvalWeights, RuleConfig, SearchConfig
from .rules import (ALL_POSITIONS, CAMPS, COLOR_CN, HQS, NEIGHBORS, RANK_CN,
                    Rank, is_rail, rail_neighbors)
from .state import Action, GameState, Piece, deal, position_key

# ---------------------------------------------------------------- 配色（对照截图）
BG = "#BFE0F0"        # 天蓝背景
WOOD = "#D8AC6F"      # 木纹棋盘
WOOD_DARK = "#B98D52"
BACK_FILL = "#5E8C3C"   # 暗子背面绿
BACK_EDGE = "#3C6425"
R_FACE = "#DE812B"      # 红方(橙)棋面
B_FACE = "#4472A8"      # 蓝方棋面
FACE_TEXT = "white"
RAIL_FILL = "#222222"
ROAD_FILL = "#8B5E34"
SEL = "#EE1111"         # 选中红框（同截图）
TARGET = "#FF5050"
CONFIRM = "#FFD400"     # 翻子二次确认
HINT = "#FFC800"        # 提示金框

# KataGo / Lizzie 风格实时选点与胜率配色
KG_CYAN = "#00E5FF"      # #1 主选点亮青
KG_CYAN_BG = "#082F49"
KG_CYAN_TXT = "#A5F3FC"
KG_GREEN = "#22C55E"     # #2 次选点翠绿
KG_GREEN_BG = "#052E16"
KG_GREEN_TXT = "#BBF7D0"
KG_AMBER = "#F59E0B"     # #3~#5 接近候选琥珀金
KG_AMBER_BG = "#451A03"
KG_AMBER_TXT = "#FDE68A"
KG_WARN = "#F97316"      # 明显掉点候选橙红
KG_WARN_BG = "#431407"
KG_WARN_TXT = "#FED7AA"

CELL_W, CELL_H = 88, 52
COLS, ROWS = 5, 12
MX, MY = 40, 26         # 棋盘边距
TITLE_H = 46
CENTER_GAP = 34         # 两军前线间隙

BOARD_W = MX * 2 + COLS * CELL_W
BOARD_H = TITLE_H + MY * 2 + ROWS * CELL_H + CENTER_GAP
PANEL_W = 300
WIN_W, WIN_H = BOARD_W + PANEL_W + 20, BOARD_H + 4

FONT = ("Microsoft YaHei", 11)
FONT_S = ("Microsoft YaHei", 9)
FONT_KG_B = ("Microsoft YaHei", 8, "bold")
FONT_KG_S = ("Microsoft YaHei", 7)
FONT_KG_PANEL = ("Consolas", 9)
FONT_PIECE = ("Microsoft YaHei", 14, "bold")
FONT_TITLE = ("Microsoft YaHei", 22, "bold")

# APK 原版棋子贴图（gen_assets.py 生成；缺失时回退矢量绘制）
CELLS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "assets_app", "cells")

REASON_CN = {
    "flag": "军旗被扛",
    "immobilized": "无棋可走",
    "no_capture": "连续70步未吃子，判和",
    "max_plies": "总步数用尽，判和",
    "repetition": "相同局面循环出现，判和",
    "perpetual_chase": "长捉判负",
    "draw_agreement": "双方协议和棋",
    "draw": "判定和棋",
    "resign": "认输",
}

# P4 人机对弈算力档位预设（按时间预算自适应迭代加深，最高支持 20s 大师长考；纯神经 MCTS 同步映射 Gumbel 模拟数）
DIFFICULTY_PRESETS = {
    1: {"label": "快",   "max_depth": 6,  "time_ms": 400,   "qdepth": 12, "k_worlds": 4,  "samples": 4, "nn_sims": 64,   "apk_level": "beginner"},
    2: {"label": "标准", "max_depth": 10, "time_ms": 1800,  "qdepth": 16, "k_worlds": 4,  "samples": 6, "nn_sims": 256,  "apk_level": "intermediate"},
    3: {"label": "深算", "max_depth": 14, "time_ms": 5000,  "qdepth": 18, "k_worlds": 8,  "samples": 8, "nn_sims": 640,  "apk_level": "advanced"},
    4: {"label": "大师", "max_depth": 20, "time_ms": 20000, "qdepth": 20, "k_worlds": 12, "samples": 8, "nn_sims": 1600, "apk_level": "advanced"},
}

# GUI 主面板展示的有效对战引擎（旧版 hybrid / apk 仅保留后端兼容，不再展示）
VISIBLE_ENGINES = (
    ("p4_hybrid", "P4混合智能"),
    ("expert", "专家搜索"),
    ("nn", "纯神经MCTS"),
)

ENGINE_LABELS = {
    "p4_hybrid": "P4混合智能",
    "expert": "专家搜索",
    "nn": "纯神经MCTS",
    "hybrid": "混合智能",
    "apk": "原生APK",
}


def rc_to_xy(r, c):
    """格子中心像素。"""
    x = MX + c * CELL_W + CELL_W / 2
    y = TITLE_H + MY + r * CELL_H + CELL_H / 2 + (CENTER_GAP if r >= 6 else 0)
    return x, y


def xy_to_rc(x, y):
    for r in range(ROWS):
        for c in range(COLS):
            cx, cy = rc_to_xy(r, c)
            if abs(x - cx) <= CELL_W / 2 and abs(y - cy) <= CELL_H / 2:
                return (r, c)
    return None


def face_color(piece: Piece) -> str:
    return R_FACE if piece.color == "r" else B_FACE


def piece_label(piece: Piece) -> str:
    return f"{COLOR_CN[piece.color]}{RANK_CN[piece.rank]}"


def decide_draw_offer(ai_win_pct: float, draw_pct: float, ai_loss_pct: float,
                      ai_expert_score: float = 0.0) -> tuple[bool, str]:
    """P4.3 智能求和仲裁纯函数：综合校准胜率分布与客观子力态势裁定是否接受玩家求和。

    - 若 AI 处于明显优势（AI 胜率 > 56% 或客观专家分 > +90 且胜率 > 42%），礼貌拒绝；
    - 若和棋概率 >= 48%、AI 劣势（负率 >= 50% 或专家分 <= -45）或局势均势，欣然接受和棋。
    """
    if ai_win_pct > 56.0 or (ai_expert_score > 90.0 and ai_win_pct > 42.0):
        return False, f"AI 评估自身占据优势（胜率 {ai_win_pct:.1f}%，态势 {ai_expert_score:+.0f}），拒绝和棋"
    if draw_pct >= 48.0 or ai_loss_pct >= 50.0 or ai_win_pct <= 48.0 or ai_expert_score <= -45.0:
        return True, f"AI 评估局势均衡或趋和（AI胜率 {ai_win_pct:.1f}%，和率 {draw_pct:.1f}%），同意和棋"
    return False, f"AI 认为仍有争胜空间（胜率 {ai_win_pct:.1f}%），暂不接受和棋"


def evaluate_ai_proactive_endgame(ply: int, quiet: int,
                                  ai_win_pct: float, draw_pct: float, ai_loss_pct: float,
                                  ai_expert_score: float,
                                  lost_streak: int,
                                  draw_already_offered: bool) -> tuple[str, int]:
    """P4.3 AI 主动认输与僵持提和纯判定函数。
    返回 `(action, new_lost_streak)`，其中 `action` ∈ `("none", "resign", "offer_draw")`。
    """
    is_hopeless = (
        ply >= 40
        and ai_loss_pct >= 84.0
        and ai_win_pct <= 4.5
        and ai_expert_score <= -300.0
    )
    new_streak = (lost_streak + 1) if is_hopeless else 0
    if new_streak >= 3:
        return "resign", new_streak

    if (not draw_already_offered
            and quiet >= 40
            and draw_pct >= 60.0
            and abs(ai_expert_score) <= 65.0):
        return "offer_draw", new_streak

    return "none", new_streak


def resolve_gui_expert_weights(
    base_weights: EvalWeights | None = None,
    nnue_path: str | None = None,
    default_nnue_weight: float = 0.40,
) -> EvalWeights:
    """为 GUI 专家搜索/P4混合引擎注入最优嵌入式 .jnnue 权重；若权重文件缺失则优雅降级为 0.0。"""
    from .nnue import ensure_default_nnue_loaded, load_global_nnue_dual

    eff_w = EvalWeights.from_dict(base_weights.to_dict()) if base_weights is not None else EvalWeights()
    if nnue_path is not None:
        ok = bool(os.path.isfile(nnue_path) and load_global_nnue_dual(nnue_path))
    else:
        ok = bool(ensure_default_nnue_loaded())
    eff_w.nnue_weight = float(default_nnue_weight) if ok else 0.0
    return eff_w


class GuiApp:
    def __init__(self, root: tk.Tk, interactive_prompts: bool = True):
        self.root = root
        self.interactive_prompts = interactive_prompts
        root.title("军棋翻棋 · 人机对战")
        root.configure(bg=BG)
        # 初始窗口尺寸与屏幕居中
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        x = max(0, (screen_w - WIN_W) // 2)
        y = max(0, (screen_h - WIN_H) // 2)
        root.geometry(f"{WIN_W}x{WIN_H}+{x}+{y}")
        root.resizable(False, False)
        self.cfg = RuleConfig()
        self.weights = EvalWeights()
        self.depth = tk.IntVar(value=2)
        self.samples = tk.IntVar(value=6)
        self.human_seat = 0
        self.busy = False
        self.pending_flip = None
        self.selected = None
        self.targets = []
        self.hint_action = None
        self.last_action: Action | None = None
        self.last_action_seat: int | None = None
        self.last_action_desc: str = ""
        self.katago_enabled = tk.BooleanVar(value=True)
        self.katago_candidates: list[dict] = []
        self.katago_meta: dict = {}
        self.ai_last_analysis: list[dict] = []
        self._ponder_stop = threading.Event()
        self._ponder_after_id = None
        self._katago_analyzer = None
        self.history = []
        self.log_lines = []
        self.result_q = queue.Queue()

        self.canvas = tk.Canvas(root, width=BOARD_W, height=BOARD_H,
                                bg=BG, highlightthickness=0)
        self.canvas.pack(side="left")
        self.canvas.bind("<Button-1>", self.on_click)
        self._load_sprites()
        self._build_panel()
        self.new_game()

    def _load_sprites(self):
        """加载 APK 原版棋子贴图 {(color, Rank): PhotoImage} + 暗子背面。"""
        self.sprites = {}
        self.sprite_back = None
        try:
            files = sorted(os.listdir(CELLS_DIR))
        except OSError:
            return
        for f in files:
            if not f.endswith(".png") or f.startswith("_"):
                continue
            try:
                img = tk.PhotoImage(file=os.path.join(CELLS_DIR, f))
            except tk.TclError:
                continue
            stem = f[:-4]
            if stem == "back":
                self.sprite_back = img
            elif "_" in stem:
                color, rank = stem.split("_", 1)
                try:
                    self.sprites[(color, Rank[rank])] = img
                except KeyError:
                    continue

    # ------------------------------------------------------------- 右侧面板

    def _build_panel(self):
        p = tk.Frame(self.root, bg=BG, width=PANEL_W)
        p.pack(side="left", fill="both", expand=True, padx=(4, 10), pady=8)

        tk.Label(p, text="军 棋 对 战", font=FONT_TITLE, bg=BG,
                 fg="#2F5D1E").pack(pady=(0, 4))
        # 固定高度状态容器：杜绝 1~3 行提示切换引起下方全部控件上下跳动与重绘残影
        status_box = tk.Frame(p, bg=BG, width=PANEL_W - 16, height=64)
        status_box.pack(fill="x", pady=2)
        status_box.pack_propagate(False)
        self.status = tk.Label(status_box, text="", font=FONT_S, bg=BG, fg="#333",
                               wraplength=PANEL_W - 20, justify="left", anchor="nw")
        self.status.pack(fill="both", expand=True)

        row = tk.Frame(p, bg=BG)
        row.pack(pady=4)
        tk.Button(row, text="新局", font=FONT, width=4,
                  command=self.new_game).pack(side="left", padx=2)
        tk.Button(row, text="悔棋", font=FONT, width=4,
                  command=self.undo).pack(side="left", padx=2)
        tk.Button(row, text="提示", font=FONT, width=4,
                  command=self.ask_hint).pack(side="left", padx=2)
        tk.Button(row, text="求和", font=FONT, width=4,
                  command=self.offer_draw).pack(side="left", padx=2)
        tk.Button(row, text="认输", font=FONT, width=4, fg="#A61C1C",
                  command=self.resign_game).pack(side="left", padx=2)

        row2 = tk.Frame(p, bg=BG)
        row2.pack(pady=2)
        tk.Button(row2, text="执先手", font=FONT_S,
                  command=lambda: self.new_game(human_seat=0)).pack(side="left", padx=3)
        tk.Button(row2, text="执后手", font=FONT_S,
                  command=lambda: self.new_game(human_seat=1)).pack(side="left", padx=3)
        tk.Button(row2, text="复盘点评", font=FONT_S, bg="#E8F8F5",
                  command=self.open_replay_window).pack(side="left", padx=3)

        self.ai_engine = tk.StringVar(value="p4_hybrid")
        self._agent_cache: dict = {}
        self.engine_radiobuttons: dict[str, tk.Radiobutton] = {}
        adv_engine = tk.Frame(p, bg=BG)
        adv_engine.pack(pady=2, fill="x", padx=6)
        tk.Label(adv_engine, text="AI引擎:", font=FONT_S, bg=BG).grid(row=0, column=0, rowspan=2, sticky="w", padx=(0, 4))
        for idx, (eng_val, eng_txt) in enumerate(VISIBLE_ENGINES):
            r_idx, c_idx = divmod(idx, 2)
            rb = tk.Radiobutton(
                adv_engine, text=eng_txt, variable=self.ai_engine, value=eng_val,
                font=FONT_S, bg=BG, command=self._on_setting_changed,
            )
            rb.grid(row=r_idx, column=c_idx + 1, sticky="w", padx=(4 if c_idx else 0, 0))
            self.engine_radiobuttons[eng_val] = rb

        adv = tk.Frame(p, bg=BG)
        adv.pack(pady=2)
        tk.Label(adv, text="算力:", font=FONT_S, bg=BG).pack(side="left")
        for d_lvl, spec in DIFFICULTY_PRESETS.items():
            tk.Radiobutton(
                adv, text=spec["label"], variable=self.depth, value=d_lvl,
                font=FONT_S, bg=BG,
                command=lambda k=spec["samples"]: (self.samples.set(k), self._on_setting_changed()),
            ).pack(side="left", padx=1)

        seed_row = tk.Frame(p, bg=BG)
        seed_row.pack(pady=2)
        tk.Label(seed_row, text="发牌种子:", font=FONT_S, bg=BG).pack(side="left")
        self.seed_var = tk.StringVar(value="")
        tk.Entry(seed_row, textvariable=self.seed_var, width=10,
                 font=FONT_S).pack(side="left", padx=4)
        tk.Label(seed_row, text="(空=随机)", font=FONT_S, bg=BG).pack(side="left")

        # 胜率预测组件 + KataGo 实时选点开关
        wr_frame = tk.Frame(p, bg=BG)
        wr_frame.pack(fill="x", pady=(4, 2))
        wr_top = tk.Frame(wr_frame, bg=BG)
        wr_top.pack(fill="x")
        self.winrate_label = tk.Label(wr_top, text="胜率: 红 50.0% | 和 0.0% | 蓝 50.0%",
                                      font=FONT_S, bg=BG, fg="#222")
        self.winrate_label.pack(side="left", anchor="w")
        self.winrate_bar = tk.Canvas(wr_frame, width=PANEL_W - 24, height=11,
                                     bg="#CCC", highlightthickness=1, highlightbackground="#999")
        self.winrate_bar.pack(pady=2)

        # KataGo 实时候选走法与胜率面板
        kg_hdr_row = tk.Frame(p, bg=BG)
        kg_hdr_row.pack(fill="x", pady=(2, 0))
        self.katago_header = tk.Label(
            kg_hdr_row, text="AI 预测选点 (实时分析)", font=FONT_S, bg=BG, fg="#1D4E89"
        )
        self.katago_header.pack(side="left", anchor="w")
        tk.Checkbutton(
            kg_hdr_row, text="棋盘图层", variable=self.katago_enabled,
            font=FONT_S, bg=BG, activebackground=BG, command=self._on_katago_toggle,
        ).pack(side="right", anchor="e")

        self.katago_text = tk.Text(
            p, height=4, width=38, font=FONT_KG_PANEL,
            bg="#0F172A", fg="#E2E8F0", relief="flat", padx=4, pady=3,
            wrap="none", state="disabled",
        )
        self.katago_text.tag_config("r1", foreground="#38BDF8")
        self.katago_text.tag_config("r2", foreground="#4ADE80")
        self.katago_text.tag_config("r3", foreground="#FBBF24")
        self.katago_text.tag_config("warn", foreground="#FB923C")
        self.katago_text.tag_config("muted", foreground="#94A3B8")
        self.katago_text.pack(fill="x", pady=2)

        tk.Label(p, text="暗子剩余构成（公开信息推断）", font=FONT_S,
                 bg=BG, fg="#555").pack(anchor="w", pady=(3, 0))
        self.pool_text = tk.Text(p, height=4, width=36, font=FONT_S,
                                 bg="#EAF4FB", relief="flat")
        self.pool_text.pack(pady=2)

        tk.Label(p, text="对局记录", font=FONT_S, bg=BG, fg="#555").pack(anchor="w")
        log_frame = tk.Frame(p, bg=BG)
        log_frame.pack(fill="both", expand=True, pady=2)
        log_scroll = tk.Scrollbar(log_frame)
        log_scroll.pack(side="right", fill="y")
        self.logbox = tk.Listbox(log_frame, font=FONT_S, bg="#F7F7F0",
                                 yscrollcommand=log_scroll.set)
        self.logbox.pack(side="left", fill="both", expand=True)
        log_scroll.config(command=self.logbox.yview)

    # ------------------------------------------------------------- 对局控制

    def new_game(self, human_seat: int | None = None):
        was_busy = getattr(self, "busy", False)
        if human_seat is not None:
            self.human_seat = human_seat
        seed_text = self.seed_var.get().strip()
        seed = int(seed_text) if seed_text.isdigit() else random.randrange(10 ** 9)
        self.state = deal(random.Random(seed), self.cfg)
        self.history = []
        self.log_lines = []
        self.logbox.delete(0, "end")
        eng = self.ai_engine.get()
        eng_name = ENGINE_LABELS.get(eng, eng)
        self.log("new", f"新局 种子={seed} 你执座位{self.human_seat}"
                        f"（{'先手' if self.human_seat == 0 else '后手'}） [{eng_name}]")
        # 对战记录（用于人类战法分析与审计回放，结束自动存 games/）
        self.record = {
            "seed": seed,
            "human_seat": self.human_seat,
            "engine_type": self.ai_engine.get(),
            "depth": self.depth.get(),
            "samples": self.samples.get(),
            "moves": [],
            "winner": None,
            "reason": None,
            "plies": 0,
        }
        self.busy = False
        self.pending_flip = None
        self.selected = None
        self.hint_action = None
        self.last_action = None
        self.last_action_seat = None
        self.last_action_desc = ""
        self.katago_candidates = []
        self.katago_meta = {}
        self.ai_last_analysis = []
        self._ai_lost_streak = 0
        self._ai_draw_offered = False
        self.pos_seen = Counter([position_key(self.state)])   # 可观察局面计数（循环判和）
        # 新局清理跨局启发式与重置信念跟踪器；若旧后台线程仍在搜索则安全通知停止并换新缓存（防并发数据竞争）
        self._stop_background_ponder()
        bank = getattr(self, "_shared_mcts_bank", None)
        if bank is not None:
            bank.clear()
        if self._katago_analyzer is not None:
            try:
                self._katago_analyzer.reset()
                self._katago_analyzer.engine.clear_heuristics()
            except Exception:
                pass
        cache = getattr(self, "_agent_cache", {})
        if was_busy:
            for ag in cache.values():
                eng_inner = getattr(ag, "engine", None)
                if eng_inner is not None:
                    eng_inner.stopped = True
                    cs = getattr(eng_inner, "_cpp_search", None)
                    if cs is not None:
                        cs.stopped = True
            cache.clear()
        else:
            for ag in cache.values():
                if hasattr(ag, "reset"):
                    ag.reset()
                eng_inner = getattr(ag, "engine", None)
                if eng_inner is not None and hasattr(eng_inner, "clear_heuristics"):
                    eng_inner.clear_heuristics()
        self.gen = getattr(self, "gen", 0) + 1
        self.refresh()
        if self.state.turn != self.human_seat:
            self.root.after(400, self.ai_move)
        else:
            self._schedule_katago_ponder(delay_ms=80)

    def _rebuild_seen(self):
        self.pos_seen = Counter(position_key(s) for s, _ in self.history)
        self.pos_seen[position_key(self.state)] += 1

    def _avoid_set(self) -> set:
        """再走一步就会触发循环判和的局面键集合（传给 AI 规避）。"""
        thr = self.cfg.repetition_draw_count - 1
        return {k for k, n in self.pos_seen.items() if n >= thr} if thr >= 1 else set()

    def undo(self):
        if self.busy or not self.history:
            return
        self._stop_background_ponder()
        bank = getattr(self, "_shared_mcts_bank", None)
        if bank is not None:
            bank.clear()
        self.gen = getattr(self, "gen", 0) + 1
        while self.history:
            st, log_len = self.history.pop()
            self.state = st
            del self.log_lines[log_len:]
            if self.state.turn == self.human_seat:
                break
        self.logbox.delete(0, "end")
        for _, text in self.log_lines:
            self.logbox.insert("end", text)
        del self.record["moves"][len(self.history):]
        self.selected = self.pending_flip = self.hint_action = None
        self.last_action = None
        self.last_action_seat = None
        self.last_action_desc = ""
        self.katago_candidates = []
        self.katago_meta = {}
        self._ai_lost_streak = 0
        self._ai_draw_offered = False
        self._rebuild_seen()
        self._save_live_snapshot()
        self.refresh()
        self._schedule_katago_ponder(delay_ms=60)

    def log(self, tag: str, text: str):
        self.log_lines.append((tag, text))
        self.logbox.insert("end", text)
        self.logbox.see("end")

    def open_replay_window(self):
        """调起对局复盘与点评工作台。"""
        import glob
        import subprocess
        import sys
        recent = sorted(glob.glob("games/game_*.json"), key=os.path.getmtime, reverse=True)
        init_file = recent[0] if recent else None
        cmd = [sys.executable, "-m", "junqi", "replay_gui"]
        if init_file:
            cmd.extend(["--file", init_file])
        subprocess.Popen(cmd)

    # ------------------------------------------------------------- 事件

    def on_click(self, event):
        if self.busy or self.state.is_terminal():
            return
        if self.state.turn != self.human_seat:
            return
        rc = xy_to_rc(event.x, event.y)
        if rc is None:
            return
        self.handle_cell(rc)

    def handle_cell(self, rc):
        st = self.state
        pc = st.board.get(rc)
        my = st.my_color()

        # 二次确认翻子
        if self.pending_flip is not None:
            if rc == self.pending_flip:
                self.do_action(Action("flip", rc))
            else:
                self.pending_flip = None
                self.selected = None
            self.refresh()
            return

        # 已选中己方明子：点落点执行
        if self.selected is not None:
            act = next((a for a in self.targets
                        if a.kind == "move" and a.to == rc), None)
            if act is not None:
                self.do_action(act)
                return
            if rc == self.selected:
                self.selected = None
                self.refresh()
                return

        # 点暗子：第一次选中待确认，第二次翻开
        if pc is not None and not pc.revealed:
            self.selected = None
            self.pending_flip = rc
            self.refresh()
            return

        # 点己方明子：选中并显示合法落点
        if pc is not None and pc.revealed and my and pc.color == my:
            acts = [a for a in st.legal_actions()
                    if a.kind == "move" and a.frm == rc]
            if acts:
                self.selected = rc
                self.targets = acts
                self.hint_action = None
                self.refresh()
            return
        self.selected = None
        self.refresh()

    def do_action(self, act: Action, ai_meta: dict | None = None):
        st = self.state
        desc = self.describe(act)
        self.history.append((st.copy(), len(self.log_lines)))
        move_rec = {
            "ply": st.ply, "seat": st.turn, "kind": act.kind,
            "frm": list(act.frm), "to": list(act.to) if act.to else None
        }
        if ai_meta:
            move_rec.update(ai_meta)
        self.record["moves"].append(move_rec)
        self.state = st.apply(act)
        # 同步推进活跃信念跟踪器（P4.1 闭环）
        for ag in getattr(self, "_agent_cache", {}).values():
            tracker = getattr(ag, "tracker", None)
            if tracker is not None and hasattr(tracker, "on_action"):
                tracker.on_action(act, st, self.state)
        self.pos_seen[position_key(self.state)] += 1
        if (
            not self.state.is_terminal()
            and self.cfg.repetition_draw_count > 0
            and self.pos_seen[position_key(self.state)] >= self.cfg.repetition_draw_count
        ):
            from .state import adjudicate_repetition
            q_steps = []
            n_hist = len(self.history)
            for h_idx in range(n_hist - 1, -1, -1):
                sb, _ = self.history[h_idx]
                mv_d = self.record["moves"][h_idx]
                if mv_d["kind"] != "move" or mv_d["to"] is None:
                    break
                ac = Action("move", tuple(mv_d["frm"]), tuple(mv_d["to"]))
                if ac.to in sb.board:
                    break
                sa = self.state if h_idx == n_hist - 1 else self.history[h_idx + 1][0]
                q_steps.append((sb, ac, sa))
            q_steps.reverse()
            rep_w, rep_reason = adjudicate_repetition(q_steps, self.state)
            self.state.winner = rep_w
            self.state.win_reason = rep_reason
        self.last_action = act
        self.last_action_seat = st.turn
        self.last_action_desc = desc
        self.selected = self.pending_flip = self.hint_action = None
        self.katago_candidates = []
        self.katago_meta = {}
        if ai_meta and ai_meta.get("katago_top"):
            self.ai_last_analysis = list(ai_meta["katago_top"])
        extra_tag = ""
        if ai_meta and ai_meta.get("reached_depth"):
            extra_tag = f" [d={ai_meta['reached_depth']}, {ai_meta.get('elapsed_s', 0.0):.1f}s]"
        elif ai_meta and ai_meta.get("nn_sims"):
            extra_tag = f" [Gumbel {ai_meta['nn_sims']}sims, {ai_meta.get('elapsed_s', 0.0):.1f}s]"
        self.log("move", f"{'你' if st.turn == self.human_seat else 'AI'}{extra_tag}: {desc}")
        self._save_live_snapshot()
        self.refresh()
        if self.state.is_terminal():
            self.save_record()
            return
        if self._check_ai_proactive_endgame():
            return
        if self.state.turn != self.human_seat:
            self.root.after(300, self.ai_move)
        else:
            self._schedule_katago_ponder(delay_ms=40)

    def _active_model_path(self) -> str:
        from .ai import default_play_model_path, default_v3_model_path
        if self.ai_engine.get() in ("p4_hybrid", "nn"):
            return default_v3_model_path()
        return default_play_model_path()

    def _save_live_snapshot(self):
        """实时落盘未完局快照（games/latest_live.json），便于对局中途复盘诊断。"""
        if not getattr(self, "interactive_prompts", True):
            return
        if not self.record.get("moves"):
            return
        try:
            os.makedirs("games", exist_ok=True)
            snap = dict(self.record)
            snap["plies"] = self.state.ply
            snap["engine_type"] = self.ai_engine.get()
            snap["depth"] = self.depth.get()
            snap["model_path"] = self._active_model_path()
            with open("games/latest_live.json", "w", encoding="utf-8") as f:
                json.dump(snap, f, ensure_ascii=False, indent=1)
        except OSError:
            pass

    def save_record(self):
        import hashlib
        model_p = self._active_model_path()
        model_sha = None
        if model_p and os.path.exists(model_p):
            try:
                with open(model_p, "rb") as f:
                    model_sha = hashlib.sha256(f.read()).hexdigest()[:16]
            except Exception:
                pass

        self.record.update(
            winner=self.state.winner,
            reason=self.state.win_reason,
            plies=self.state.ply,
            engine_type=self.ai_engine.get(),
            depth=self.depth.get(),
            samples=self.samples.get(),
            model_path=model_p if (model_p and os.path.exists(model_p)) else None,
            model_sha256=model_sha,
        )
        try:
            os.makedirs("games", exist_ok=True)
            name = time.strftime("games/game_%Y%m%d_%H%M%S") + ".json"
            with open(name, "w", encoding="utf-8") as f:
                json.dump(self.record, f, ensure_ascii=False, indent=1)
            self.log("save", f"对局已存 {name}（可点击【复盘点评】推演与批注）")
        except OSError as e:
            self.log("save", f"记录保存失败: {e}")

    def describe(self, act: Action, state: GameState | None = None) -> str:
        st = state if state is not None else self.state
        if act.kind == "flip":
            pc = st.board.get(act.frm)
            if pc is not None:
                return f"翻({act.frm[0]},{act.frm[1]}) -> {piece_label(pc)}"
            return f"翻({act.frm[0]},{act.frm[1]})"
        mover = st.board.get(act.frm)
        target = st.board.get(act.to)
        base = f"({act.frm[0]},{act.frm[1]})->({act.to[0]},{act.to[1]})"
        if mover is None:
            if target is not None:
                return f"{base} {piece_label(target)}"
            return base
        if target is None:
            return f"{base} {RANK_CN[mover.rank]}"
        from .rules import battle
        res = battle(mover.rank, target.rank)
        if res == "attacker_wins":
            if target.rank == Rank.QI:
                return f"{base} 扛旗！吃掉{piece_label(target)}"
            return f"{base} {RANK_CN[mover.rank]}吃{piece_label(target)}"
        if res == "both_die":
            return f"{base} 同归于尽({RANK_CN[mover.rank]}×{piece_label(target)})"
        return f"{base} {RANK_CN[mover.rank]}撞{piece_label(target)}阵亡"

    # ------------------------------------------------------------- AI

    def _get_configured_agent(self, engine_type: str, diff_level: int, seed: int):
        """获取或跨步复用搜索引擎实例，并按当前算力档位动态注入深度与毫秒时间预算。"""
        from .ai import ExpertAgent, HybridAgent, NNAgent, default_play_model_path, default_v3_model_path
        from .apk_agent import ApkNativeAgent
        from .hybrid_engine import HybridDecisionEngine

        spec = DIFFICULTY_PRESETS.get(diff_level, DIFFICULTY_PRESETS[2])
        max_d = spec["max_depth"]
        budget_ms = spec["time_ms"]
        qdepth = spec["qdepth"]
        k_worlds = spec["k_worlds"]
        mp = default_play_model_path()

        cache = getattr(self, "_agent_cache", None)
        if cache is None:
            cache = {}
            self._agent_cache = cache

        agent = cache.get(engine_type)
        if engine_type == "expert":
            exp_w = resolve_gui_expert_weights(self.weights)
            if agent is None:
                agent = ExpertAgent(
                    SearchConfig(depth=max_d, time_limit_ms=budget_ms, qsearch_depth=qdepth),
                    weights=exp_w, seed=seed
                )
                cache[engine_type] = agent
            else:
                agent.cfg = SearchConfig(depth=max_d, time_limit_ms=budget_ms, qsearch_depth=qdepth)
                agent.weights = exp_w
                agent.engine.w = exp_w
                agent.engine.qsearch_depth = qdepth
        elif engine_type == "hybrid":
            # 混合引擎每个候选分别深搜，顶层深度映射为 3 / 5 / 7 / 10 + 共享时间预算
            h_depth = {1: 3, 2: 5, 3: 7, 4: 10}.get(diff_level, 5)
            if agent is None:
                agent = HybridAgent(
                    model_path=mp, search_depth=h_depth, top_k=10,
                    time_limit_ms=budget_ms, weights=self.weights, seed=seed
                )
                cache[engine_type] = agent
            else:
                agent.search_depth = h_depth
                agent.time_limit_ms = budget_ms
                agent.engine.qsearch_depth = qdepth
        elif engine_type == "p4_hybrid":
            p4_depth = {1: 3, 2: 6, 3: 9, 4: 12}.get(diff_level, 6)
            p4_mp = default_v3_model_path()
            p4_w = resolve_gui_expert_weights(self.weights, default_nnue_weight=0.25)
            if agent is None:
                agent = HybridDecisionEngine(
                    model_path=p4_mp, k_worlds=k_worlds, candidate_k=12,
                    tactical_depth=p4_depth, time_limit_ms=budget_ms,
                    weights=p4_w, seed=seed
                )
                agent.set_shared_tree_bank(self._get_shared_mcts_bank())
                cache[engine_type] = agent
            else:
                agent.k_worlds = k_worlds
                agent.tactical_depth = p4_depth
                agent.time_limit_ms = budget_ms
                agent.weights = p4_w
                agent.engine.w = p4_w
                agent.engine.qsearch_depth = qdepth
                agent.set_shared_tree_bank(self._get_shared_mcts_bank())
        elif engine_type == "apk":
            apk_lvl = spec["apk_level"]
            apk_d = {1: 3, 2: 5, 3: 7, 4: 10}.get(diff_level, 5)
            if agent is None:
                agent = ApkNativeAgent(
                    level=apk_lvl, depth=apk_d, time_limit_ms=budget_ms,
                    qsearch_depth=qdepth, seed=seed
                )
                cache[engine_type] = agent
            else:
                agent.level = apk_lvl
                agent.depth = apk_d
                agent.time_limit_ms = budget_ms
                agent.qsearch_depth = qdepth
        elif engine_type == "nn":
            sims = int(spec.get("nn_sims", 256))
            nn_mp = default_v3_model_path()
            if agent is None or getattr(agent, "_model_path", None) != nn_mp:
                agent = NNAgent(
                    model_path=nn_mp,
                    simulations=sims,
                    use_gumbel=True,
                    tactical_leaf_qsearch=False,
                    seed=seed,
                )
                agent._model_path = nn_mp
                cache[engine_type] = agent
            else:
                agent.simulations = sims
                agent.mcts.simulations = sims
                agent.rng = random.Random(seed)
        else:
            agent = Agent(SearchConfig(depth=min(4, diff_level + 1), samples=spec["samples"]),
                          weights=self.weights, seed=seed)
        return agent, spec

    def _run_agent_decision(self, engine_type: str, st: GameState, diff_level: int,
                            seed: int, avoid: set, topn: int):
        t0 = time.perf_counter()
        agent, spec = self._get_configured_agent(engine_type, diff_level, seed)
        reached_depth = None
        if engine_type == "p4_hybrid":
            scored = agent.choose_actions(st, topn=topn, avoid=avoid, history_counts=self.pos_seen)
            reached_depth = getattr(agent, "last_completed_depth", 0) or agent.tactical_depth
        elif engine_type == "expert":
            scored, stats = agent.choose_actions(st, topn=topn, avoid=avoid, return_stats=True)
            reached_depth = stats.max_depth
        elif engine_type == "nn":
            scored = agent.choose_actions(st, topn=topn, avoid=avoid, history_counts=self.pos_seen)
            reached_depth = None
        else:
            scored = agent.choose_actions(st, topn=topn, avoid=avoid)
            if hasattr(agent, "search_depth"):
                reached_depth = agent.search_depth
            elif hasattr(agent, "depth"):
                reached_depth = agent.depth
        elapsed_s = time.perf_counter() - t0
        return scored, reached_depth, elapsed_s

    @staticmethod
    def format_public_action_short(st: GameState, act: Action) -> str:
        """严格仅用公开信息格式化紧凑走法标签（严禁读取未翻暗子真实军衔）。"""
        if act.kind == "flip":
            return f"翻({act.frm[0]},{act.frm[1]})"
        mover = st.board.get(act.frm)
        rk_s = RANK_CN[mover.rank][0] if (mover is not None and mover.revealed) else "走"
        dst = st.board.get(act.to) if act.to is not None else None
        sep = "x" if (dst is not None and dst.revealed) else "->"
        return f"{rk_s}({act.frm[0]},{act.frm[1]}){sep}({act.to[0]},{act.to[1]})"

    def _on_katago_toggle(self):
        if self.katago_enabled.get():
            if not self.busy and not self.state.is_terminal() and self.state.turn == self.human_seat:
                if self.katago_meta.get("ply") != self.state.ply:
                    self._schedule_katago_ponder(delay_ms=20)
        else:
            self._stop_background_ponder()
        self.refresh()

    def _on_setting_changed(self):
        if self.katago_enabled.get() and not self.busy and not self.state.is_terminal() and self.state.turn == self.human_seat:
            self._schedule_katago_ponder(delay_ms=40)
        else:
            self.update_winrate()
            self.update_katago_panel()

    def _schedule_katago_ponder(self, delay_ms: int = 50):
        aid = getattr(self, "_ponder_after_id", None)
        if aid is not None:
            try:
                self.root.after_cancel(aid)
            except Exception:
                pass
            self._ponder_after_id = None
        if not self.root.winfo_exists():
            return
        self._ponder_after_id = self.root.after(delay_ms, self._start_background_ponder)

    def _get_shared_mcts_bank(self):
        from .hybrid_engine import MCTSTreeBank
        bank = getattr(self, "_shared_mcts_bank", None)
        if bank is None:
            bank = MCTSTreeBank(max_entries=160)
            self._shared_mcts_bank = bank
        return bank

    def _get_katago_analyzer(self):
        """获取独立的后台 KataGo 实时推演实例（与前台 _agent_cache 物理隔离 C++ 搜索核，但通过线程安全 MCTSTreeBank 共享后台 Pondering 子树）。"""
        from .hybrid_engine import HybridDecisionEngine
        mp = self._active_model_path()
        analyzer = getattr(self, "_katago_analyzer", None)
        if analyzer is None or getattr(self, "_katago_analyzer_mp", None) != mp:
            kg_w = resolve_gui_expert_weights(self.weights, default_nnue_weight=0.25)
            analyzer = HybridDecisionEngine(
                model_path=mp, k_worlds=4, candidate_k=10,
                tactical_depth=4, time_limit_ms=600,
                weights=kg_w, seed=2026,
            )
            analyzer.set_shared_tree_bank(self._get_shared_mcts_bank())
            self._katago_analyzer = analyzer
            self._katago_analyzer_mp = mp
        else:
            analyzer.set_shared_tree_bank(self._get_shared_mcts_bank())
        return analyzer

    def compute_katago_analysis(
        self,
        st: GameState,
        pos_seen: Counter | None = None,
        avoid: set | None = None,
        fast: bool = False,
        max_cands: int = 5,
    ) -> dict:
        """纯公共态（world=None）计算当前盘面 Top-K 候选走法及校准胜/和/负率。"""
        if st.is_terminal():
            return {"ply": st.ply, "turn": st.turn, "stage": "done", "depth": 0, "sims": 0, "candidates": []}
        acts = st.legal_actions()
        if not acts:
            return {"ply": st.ply, "turn": st.turn, "stage": "done", "depth": 0, "sims": 0, "candidates": []}

        analyzer = self._get_katago_analyzer()
        diff_level = self.depth.get()
        spec = DIFFICULTY_PRESETS.get(diff_level, DIFFICULTY_PRESETS[2])
        if fast:
            analyzer.candidate_k = 8
            analyzer.tactical_depth = 2
            analyzer.time_limit_ms = 180
            analyzer.strategic_sims = 0
        else:
            analyzer.candidate_k = 10
            analyzer.tactical_depth = {1: 3, 2: 6, 3: 8, 4: 10}.get(diff_level, 6)
            analyzer.time_limit_ms = {1: 420, 2: 1200, 3: 2200, 4: 3200}.get(diff_level, 1200)
            analyzer.strategic_sims = 0

        seen = pos_seen if pos_seen is not None else self.pos_seen
        av = avoid if avoid is not None else self._avoid_set()
        policy_probs, (_, _, _, scalar_val) = analyzer._infer_public(st, acts, history_counts=seen)
        analyzer._price_actions(
            st, policy_probs, history_counts=seen, avoid=av,
            exact_scores=True, root_scalar_val=scalar_val,
        )
        cands = []
        for item in analyzer.last_analysis[:max_cands]:
            entry = dict(item)
            entry["label"] = self.format_public_action_short(st, entry["action"])
            cands.append(entry)
        return {
            "ply": st.ply,
            "turn": st.turn,
            "stage": "fast" if fast else "deep",
            "depth": int(getattr(analyzer, "last_completed_depth", 0) or analyzer.tactical_depth),
            "sims": int(getattr(analyzer, "last_mcts_sims", 0)),
            "candidates": cands,
        }

    def apply_katago_payload(self, payload: dict):
        """校验盘面手数一致后更新 KataGo 图层与右侧候选栏。"""
        if not payload or payload.get("ply") != self.state.ply or payload.get("turn") != self.state.turn:
            return
        self.katago_meta = {
            "ply": payload["ply"],
            "turn": payload["turn"],
            "stage": payload.get("stage", "fast"),
            "depth": payload.get("depth", 0),
            "sims": payload.get("sims", 0),
        }
        self.katago_candidates = list(payload.get("candidates", []))
        self.draw_board()
        self.draw_pieces()
        self.draw_markers()
        self.update_katago_panel()

    def _stop_background_ponder(self):
        """停止玩家回合正在进行的后台 KataGo 分析与置换表预热线程，确保前台搜索独占。"""
        aid = getattr(self, "_ponder_after_id", None)
        if aid is not None:
            try:
                self.root.after_cancel(aid)
            except Exception:
                pass
            self._ponder_after_id = None
        stop_ev = getattr(self, "_ponder_stop", None)
        if stop_ev is not None:
            stop_ev.set()
        th = getattr(self, "_ponder_thread", None)
        for eng in (getattr(self, "_ponder_engine", None),
                    getattr(getattr(self, "_katago_analyzer", None), "engine", None)):
            if eng is not None:
                eng.stopped = True
                cs = getattr(eng, "_cpp_search", None)
                if cs is not None:
                    cs.stopped = True
        if th is not None and th.is_alive():
            th.join(timeout=1.5)
        self._ponder_thread = None
        self._ponder_engine = None

    def _start_background_ponder(self):
        """两段式非阻塞后台分析：Wave 1 (~30ms) 秒出 KataGo 初步选点，Wave 2 (~0.9s) 深度精算刷新。"""
        self._ponder_after_id = None
        if self.busy or self.state.is_terminal() or self.state.turn != self.human_seat:
            return
        self._stop_background_ponder()
        st_snap = self.state.copy()
        seen_snap = Counter(self.pos_seen)
        avoid_snap = set(self._avoid_set())
        gen_snap = getattr(self, "gen", 0)
        katago_on = bool(self.katago_enabled.get())
        engine_type = self.ai_engine.get()
        diff_level = self.depth.get()

        stop_ev = threading.Event()
        self._ponder_stop = stop_ev

        fg_eng = None
        if not katago_on and engine_type in ("expert", "hybrid", "p4_hybrid"):
            try:
                ag, spec = self._get_configured_agent(engine_type, diff_level, 2026)
                fg_eng = getattr(ag, "engine", None)
            except Exception:
                fg_eng = None
        self._ponder_engine = fg_eng

        def _ponder_work():
            try:
                if katago_on:
                    fast_res = self.compute_katago_analysis(
                        st_snap, pos_seen=seen_snap, avoid=avoid_snap, fast=True, max_cands=5
                    )
                    if not stop_ev.is_set():
                        self.result_q.put(("katago", fast_res, gen_snap))
                    if stop_ev.is_set():
                        return
                    deep_res = self.compute_katago_analysis(
                        st_snap, pos_seen=seen_snap, avoid=avoid_snap, fast=False, max_cands=5
                    )
                    if not stop_ev.is_set():
                        self.result_q.put(("katago", deep_res, gen_snap))
                    # Wave 3：利用玩家思考时间持续增量扩展 MCTS 机会树（每片 160 sims ~30ms，点击瞬间即停），
                    # 既实时刷新选点访问量，又将玩家落子/翻牌后的各分支子树预先存入 _shared_mcts_bank 供 AI 瞬间继承
                    analyzer = self._get_katago_analyzer()
                    max_slices = {1: 3, 2: 6, 3: 10, 4: 14}.get(diff_level, 6)
                    for sl_idx in range(max_slices):
                        if stop_ev.is_set():
                            return
                        updated = analyzer.ponder_mcts_slice(
                            st_snap, sims_slice=160, history_counts=seen_snap, avoid=avoid_snap
                        )
                        if stop_ev.is_set() or not updated:
                            return
                        if (sl_idx + 1) % 2 == 0 or sl_idx == max_slices - 1:
                            cands_p = []
                            for item in updated[:5]:
                                entry = dict(item)
                                entry["label"] = self.format_public_action_short(st_snap, entry["action"])
                                cands_p.append(entry)
                            self.result_q.put(("katago", {
                                "ply": st_snap.ply,
                                "turn": st_snap.turn,
                                "stage": "deep",
                                "depth": int(getattr(analyzer, "last_completed_depth", 0) or analyzer.tactical_depth),
                                "sims": int(getattr(analyzer, "last_mcts_sims", 0)),
                                "candidates": cands_p,
                            }, gen_snap))
                elif engine_type == "p4_hybrid":
                    # 即使玩家关闭视觉图层，P4 混合引擎仍静默利用玩家思考时间预热前台 C++ 置换表与共享 MCTS 子树
                    if fg_eng is not None and not stop_ev.is_set():
                        spec = DIFFICULTY_PRESETS.get(diff_level, DIFFICULTY_PRESETS[2])
                        p_ms = min(650, max(250, int(spec.get("time_ms", 1000) * 0.35)))
                        p_d = min(5, max(3, int(spec.get("max_depth", 5))))
                        fg_eng.search(st_snap, max_depth=p_d, time_limit_ms=p_ms)
                    if stop_ev.is_set():
                        return
                    analyzer = self._get_katago_analyzer()
                    self.compute_katago_analysis(
                        st_snap, pos_seen=seen_snap, avoid=avoid_snap, fast=False, max_cands=3
                    )
                    max_slices = {1: 3, 2: 6, 3: 10, 4: 14}.get(diff_level, 6)
                    for _ in range(max_slices):
                        if stop_ev.is_set():
                            return
                        if not analyzer.ponder_mcts_slice(
                            st_snap, sims_slice=160, history_counts=seen_snap, avoid=avoid_snap
                        ):
                            break
                elif fg_eng is not None:
                    spec = DIFFICULTY_PRESETS.get(diff_level, DIFFICULTY_PRESETS[2])
                    ponder_ms = min(1200, max(400, int(spec.get("time_ms", 1000))))
                    ponder_d = min(6, max(3, int(spec.get("max_depth", 5))))
                    fg_eng.search(st_snap, max_depth=ponder_d, time_limit_ms=ponder_ms)
            except Exception:
                pass

        th = threading.Thread(target=_ponder_work, name="JunqiKataGoPonder", daemon=True)
        self._ponder_thread = th
        th.start()
        self.root.after(70, self._poll)

    def ai_move(self):
        if self.busy or self.state.is_terminal():
            return
        if not self.state.legal_actions():
            self.state.winner = 1 - self.state.turn
            self.state.win_reason = "immobilized"
            self.refresh()
            self.save_record()
            return
        self._stop_background_ponder()
        self.busy = True
        self.gen = getattr(self, "gen", 0)
        engine_type = self.ai_engine.get()
        diff_level = self.depth.get()
        spec = DIFFICULTY_PRESETS.get(diff_level, DIFFICULTY_PRESETS[2])
        engine_name = ENGINE_LABELS.get(engine_type, engine_type)
        rule_line = (f"第 {self.state.ply}/{self.cfg.max_plies} 手 · "
                     f"无吃子 {self.state.quiet}/{self.cfg.no_capture_draw_plies}"
                     f" · 循环线 {self.cfg.repetition_draw_count} 次")
        self.status.config(text=f"AI ({engine_name} · {spec['label']}) 深度思考中…\n{rule_line}")
        self.root.update_idletasks()
        st, seed = self.state.copy(), random.randrange(2 ** 30)
        gen = self.gen
        avoid = self._avoid_set()

        def work():
            try:
                # 走棋时用 topn=1 启用完整 PVS 零窗口加速，不浪费算力在次优动作全窗口上
                scored, reached_d, elapsed_s = self._run_agent_decision(
                    engine_type, st, diff_level, seed, avoid, topn=1
                )

                if not scored:
                    acts = st.legal_actions()
                    if acts:
                        scored = [(acts[0], 0.0)]

                best_act = scored[0][0] if scored else None
                ag = getattr(self, "_agent_cache", {}).get(engine_type)
                kg_top = []
                if ag is not None and getattr(ag, "last_analysis", None):
                    for c in ag.last_analysis[:5]:
                        kg_top.append({
                            "rank": c["rank"],
                            "label": self.format_public_action_short(st, c["action"]),
                            "win_pct": c["win_pct"],
                            "draw_pct": c["draw_pct"],
                            "score": c["score"],
                            "visits": c["visits"],
                        })
                ai_meta = {
                    "engine": engine_type,
                    "ai_seed": seed,
                    "reached_depth": reached_d,
                    "elapsed_s": round(elapsed_s, 3),
                    "top_scored": [
                        (str(a), round(float(s), 4 if engine_type == "nn" else 2))
                        for a, s in scored[:5]
                    ],
                    "katago_top": kg_top,
                }
                if engine_type == "nn":
                    ai_meta["nn_sims"] = int(spec.get("nn_sims", 256))
                self.result_q.put(("move", (best_act, ai_meta), gen))
            except Exception as e:
                import traceback
                traceback.print_exc()
                acts = st.legal_actions()
                emergency_act = acts[0] if acts else None
                ai_meta = {"engine": engine_type, "ai_seed": seed, "top_scored": [], "error": str(e)}
                self.result_q.put(("move", (emergency_act, ai_meta), gen))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(120, self._poll)

    def ask_hint(self):
        if self.busy or self.state.is_terminal() \
                or self.state.turn != self.human_seat:
            return
        self._stop_background_ponder()
        self.busy = True
        self.gen = getattr(self, "gen", 0)
        engine_type = self.ai_engine.get()
        diff_level = self.depth.get()
        engine_name = ENGINE_LABELS.get(engine_type, engine_type)
        self.status.config(text=f"计算提示 ({engine_name}) 中…")
        self.root.update_idletasks()
        st, seed = self.state.copy(), random.randrange(2 ** 30)
        gen = self.gen
        avoid = self._avoid_set()

        def work():
            try:
                scored, _, _ = self._run_agent_decision(
                    engine_type, st, diff_level, seed, avoid, topn=3
                )
                self.result_q.put(("hint", scored, gen))
            except Exception:
                import traceback
                traceback.print_exc()
                acts = st.legal_actions()
                self.result_q.put(("hint", [(acts[0], 0.0)] if acts else [], gen))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(120, self._poll)

    def _poll(self):
        if not self.root.winfo_exists():
            return
        handled_fg = False
        while True:
            try:
                kind, payload, gen = self.result_q.get_nowait()
            except queue.Empty:
                break
            if gen != getattr(self, "gen", 0):
                continue
            if kind == "katago":
                if not self.busy and self.katago_enabled.get():
                    self.apply_katago_payload(payload)
                continue
            self.busy = False
            handled_fg = True
            if kind == "move" and payload is not None:
                act, ai_meta = payload
                if act is not None:
                    self.do_action(act, ai_meta=ai_meta)
                else:
                    if not self.state.is_terminal() and not self.state.legal_actions():
                        self.state.winner = 1 - self.state.turn
                        self.state.win_reason = "immobilized"
                        self.save_record()
                    self.refresh()
            elif kind == "hint":
                if payload:
                    self.hint_action = payload[0][0]
                    is_nn = self.ai_engine.get() == "nn"
                    tips = "  |  ".join(
                        f"{i}.{a} ({v * 100:.1f}%)" if is_nn else f"{i}.{a} ({v:+.0f})"
                        for i, (a, v) in enumerate(payload, 1)
                    )
                    self.log("hint", f"提示: {tips}")
                self.refresh()
            break

        ponder_th = getattr(self, "_ponder_thread", None)
        if self.busy or (not handled_fg and ponder_th is not None and ponder_th.is_alive()):
            self.root.after(90, self._poll)

    # ------------------------------------------------------------- 绘制与胜率

    def refresh(self):
        self.draw_board()
        self.draw_pieces()
        self.draw_markers()
        self.update_status()
        self.update_pool()
        self.update_winrate()
        self.update_katago_panel()

    def get_winrate(self) -> tuple[float, float, float]:
        """计算当前局面 (红方胜率%, 和棋率%, 蓝方胜率%)。
        P4.3 升级：全引擎模式统一优先调用缓存的公共态校准价值网络（CPU 轻量毫秒级推理，零主线程阻塞），
        并与结构性死锁断言、无吃子时钟平滑衔接；模型缺失时无缝回退至专家估值映射。
        """
        st = self.state
        if st.is_terminal():
            if st.winner == -1:
                return 0.0, 100.0, 0.0
            r_seat = 0 if st.seat_color.get(0) == "r" else (1 if st.seat_color.get(1) == "r" else None)
            if r_seat is not None:
                return (100.0, 0.0, 0.0) if st.winner == r_seat else (0.0, 0.0, 100.0)
            return (100.0, 0.0, 0.0) if st.winner == 0 else (0.0, 0.0, 100.0)

        from .analysis import is_dead_draw
        is_draw, _ = is_dead_draw(st)
        if is_draw:
            return 0.0, 100.0, 0.0

        from .ai import evaluate_expert, load_net_cached
        model_p = self._active_model_path()
        if model_p and os.path.exists(model_p):
            try:
                # GUI 态势条固定走缓存 CPU 轻量单次前向 (~1.5ms)，杜绝与后台搜索抢锁或触发显存抖动
                net = load_net_cached(model_p, "cpu")
                _, v_dict = net.predict_probabilities(
                    st, seat=st.turn, history_counts=self.pos_seen, device="cpu"
                )
                p_win = float(v_dict["win"])
                p_draw = float(v_dict["draw"])
                p_loss = float(v_dict["loss"])
                turn_color = st.my_color()
                if turn_color == "r":
                    p_red, p_blue = p_win, p_loss
                elif turn_color == "b":
                    p_red, p_blue = p_loss, p_win
                else:
                    rem = max(0.0, 1.0 - p_draw)
                    p_red = p_blue = 0.5 * rem
                return p_red * 100.0, p_draw * 100.0, p_blue * 100.0
            except Exception:
                pass

        # 回退路径：专家搜索引擎估值映射
        seat0_color = st.seat_color.get(0)
        score0 = evaluate_expert(st, seat=0, w=self.weights)
        if seat0_color == "r":
            red_score = score0
        elif seat0_color == "b":
            red_score = -score0
        else:
            red_score = 0.0

        quiet = getattr(st, "quiet", 0)
        max_q = getattr(st.cfg, "no_capture_draw_plies", 70)
        progress = min(1.0, quiet / max_q) if max_q > 0 else 0.0
        p_draw_base = 0.20 + 0.60 * (progress ** 1.5)
        abs_score = abs(red_score)
        score_draw_factor = math.exp(-abs_score / 60.0)
        p_draw = min(0.99, p_draw_base + (1.0 - p_draw_base) * score_draw_factor)

        p_red_raw = 1.0 / (1.0 + math.exp(-max(-600.0, min(600.0, red_score)) / 100.0))
        p_rem = max(0.01, 1.0 - p_draw)
        p_red = p_red_raw * p_rem
        p_blue = (1.0 - p_red_raw) * p_rem
        return p_red * 100.0, p_draw * 100.0, p_blue * 100.0

    def _ai_situation_metrics(self) -> tuple[float, float, float, float]:
        """返回 AI 视角的 `(ai_win_pct, draw_pct, ai_loss_pct, ai_expert_score)`。"""
        from .ai import evaluate_expert
        red_pct, draw_pct, blue_pct = self.get_winrate()
        ai_seat = 1 - self.human_seat
        ai_color = self.state.seat_color.get(ai_seat)
        if ai_color == "r":
            ai_win_pct, ai_loss_pct = red_pct, blue_pct
        elif ai_color == "b":
            ai_win_pct, ai_loss_pct = blue_pct, red_pct
        else:
            rem = max(0.0, 100.0 - draw_pct)
            ai_win_pct = ai_loss_pct = 0.5 * rem
        ai_exp = float(evaluate_expert(self.state, seat=ai_seat, w=self.weights)) if ai_color else 0.0
        return ai_win_pct, draw_pct, ai_loss_pct, ai_exp

    def update_winrate(self):
        red_pct, draw_pct, blue_pct = self.get_winrate()
        self.winrate_label.config(text=f"胜率预测: 红胜 {red_pct:.1f}% | 和 {draw_pct:.1f}% | 蓝胜 {blue_pct:.1f}%")
        cv = self.winrate_bar
        cv.delete("all")
        w = PANEL_W - 24
        h = 12
        w_red = max(0, min(w, int(round(w * red_pct / 100.0))))
        w_draw = max(0, min(w - w_red, int(round(w * draw_pct / 100.0))))

        if w_red > 0:
            cv.create_rectangle(0, 0, w_red, h, fill=R_FACE, outline="")
        if w_draw > 0:
            cv.create_rectangle(w_red, 0, w_red + w_draw, h, fill="#9E9E9E", outline="")
        if w_red + w_draw < w:
            cv.create_rectangle(w_red + w_draw, 0, w, h, fill=B_FACE, outline="")
        cv.create_line(w / 2, 0, w / 2, h, fill="#FFFFFF", width=2, dash=(2, 2))

    def update_katago_panel(self):
        """刷新右侧 KataGo 风格实时候选走法与胜率面板。"""
        tx = getattr(self, "katago_text", None)
        hdr = getattr(self, "katago_header", None)
        if tx is None or hdr is None:
            return
        tx.config(state="normal")
        tx.delete("1.0", "end")

        if not self.katago_enabled.get():
            hdr.config(text="AI 预测选点 (已隐藏)")
            tx.insert("end", "已关闭实时选点图层\n勾选右上【棋盘图层】可随时开启", "muted")
            tx.config(state="disabled")
            return

        if self.state.is_terminal():
            hdr.config(text="AI 预测选点 (对局结束)")
            tx.insert("end", "本局已结束，点【新局】开始下一盘", "muted")
            tx.config(state="disabled")
            return

        if self.state.turn == self.human_seat and self.katago_meta.get("ply") == self.state.ply and self.katago_candidates:
            st_tag = "精算" if self.katago_meta.get("stage") == "deep" else "快扫"
            d_val = self.katago_meta.get("depth", 0)
            sims = self.katago_meta.get("sims", 0)
            sim_str = f"·{sims}v" if sims > 0 else ""
            hdr.config(text=f"AI 预测选点 [{st_tag} d={d_val}{sim_str}]")
            best_sc = float(self.katago_candidates[0]["score"])
            for c in self.katago_candidates[:4]:
                rk = c["rank"]
                delta = float(c["score"]) - best_sc
                if rk == 1:
                    tag = "r1"
                elif delta >= -10.0:
                    tag = "r2"
                elif delta >= -20.0:
                    tag = "r3"
                else:
                    tag = "warn"
                v_tail = f"·{c['visits']}v" if c.get("visits", 0) > 0 else ""
                line = (f"#{rk} {c['label']:<12} "
                        f"胜{c['win_pct']:4.1f}% 和{c['draw_pct']:2.0f}% {c['score']:+.0f}{v_tail}\n")
                tx.insert("end", line, tag)
        elif self.state.turn != self.human_seat:
            hdr.config(text="AI 预测选点 [AI 思考中…]")
            if self.ai_last_analysis:
                tx.insert("end", "AI 上步候选回顾:\n", "muted")
                for c in self.ai_last_analysis[:3]:
                    rk = c["rank"]
                    tag = "r1" if rk == 1 else ("r2" if rk == 2 else "r3")
                    tx.insert("end", f"#{rk} {c['label']:<13} 胜{c['win_pct']:4.1f}% ({c['score']:+.0f})\n", tag)
            else:
                tx.insert("end", "AI 正在深度搜索当前局面…", "muted")
        else:
            hdr.config(text="AI 预测选点 [推演中…]")
            if self.ai_last_analysis:
                for c in self.ai_last_analysis[:3]:
                    tx.insert("end", f"AI上步#{c['rank']} {c['label']} 胜{c['win_pct']:.1f}% ({c['score']:+.0f})\n", "muted")
            else:
                tx.insert("end", "正在实时计算当前局面最佳选点…", "muted")

        tx.config(state="disabled")

    def _check_ai_proactive_endgame(self) -> bool:
        """检查是否触发 AI 主动认输或连续僵持主动提和；若终局已结算则返回 True。"""
        if not getattr(self, "interactive_prompts", True) or self.state.is_terminal():
            return False
        if self.state.turn != self.human_seat:
            return False
        ai_win, draw_pct, ai_loss, ai_exp = self._ai_situation_metrics()
        from .analysis import describe_dead_draw_reason, is_dead_draw
        is_struct_dead, struct_reason = (
            is_dead_draw(self.state, ignore_quiet_limit=True)
            if self.state.remaining_hidden_count() == 0 else (False, "")
        )
        act_kind, self._ai_lost_streak = evaluate_ai_proactive_endgame(
            self.state.ply, self.state.quiet,
            ai_win, draw_pct, ai_loss, ai_exp,
            getattr(self, "_ai_lost_streak", 0),
            getattr(self, "_ai_draw_offered", False),
        )
        if act_kind == "none" and is_struct_dead and not getattr(self, "_ai_draw_offered", False) and self.state.quiet >= 12:
            act_kind = "offer_draw"
        if act_kind == "resign":
            self.state.winner = self.human_seat
            self.state.win_reason = "resign"
            self.log("resign", f"AI 评估大势已去（负率 {ai_loss:.1f}%，态势 {ai_exp:+.0f}），主动向你认输！")
            messagebox.showinfo("AI 认输", f"AI 评估已无力回天（预估负率 {ai_loss:.1f}%），主动投子认输。\n恭喜获胜！")
            self.save_record()
            self.refresh()
            return True
        if act_kind == "offer_draw":
            self._ai_draw_offered = True
            if is_struct_dead:
                reason_cn = describe_dead_draw_reason(struct_reason)
                prompt_msg = f"局面已进入理论死和（{reason_cn}）。\n继续对局无法分出胜负，是否同意握手言和？"
            else:
                prompt_msg = f"连续 {self.state.quiet} 手无吃子，AI 评估局势已入僵持死区（和棋率 {draw_pct:.1f}%）。\n是否同意握手言和？"
            agree = messagebox.askyesno("AI 提议和棋", prompt_msg)
            if agree:
                self.state.winner = -1
                self.state.win_reason = "draw_agreement"
                self.log("draw", f"AI 提议和棋（{describe_dead_draw_reason(struct_reason) if is_struct_dead else f'和率 {draw_pct:.1f}%'}），你同意握手言和。")
                self.save_record()
                self.refresh()
                return True
            self.log("draw", "AI 提议和棋，你选择继续战斗。")
        return False

    def offer_draw(self, interactive: bool = True) -> bool:
        if self.busy:
            return False
        if self.state.is_terminal():
            if interactive:
                messagebox.showinfo("提示", "当前对局已经结束！")
            return False
        if self.state.turn != self.human_seat:
            if interactive:
                messagebox.showinfo("提示", "请在你的行动回合提出求和！")
            return False

        from .analysis import describe_dead_draw_reason, is_dead_draw
        is_struct_dead, struct_reason = (
            is_dead_draw(self.state, ignore_quiet_limit=True)
            if self.state.remaining_hidden_count() == 0 else (False, "")
        )
        if is_struct_dead:
            accepted, msg = True, f"局面已满足理论死和条件（{describe_dead_draw_reason(struct_reason)}），AI 同意和棋"
        else:
            ai_win_pct, draw_pct, ai_loss_pct, ai_exp = self._ai_situation_metrics()
            accepted, msg = decide_draw_offer(ai_win_pct, draw_pct, ai_loss_pct, ai_exp)
        if accepted:
            self.state.winner = -1
            self.state.win_reason = "draw_agreement"
            self.log("draw", f"你提出求和：{msg}！")
            if interactive:
                messagebox.showinfo("求和成功", f"{msg}！\n双方握手言和。")
            self.save_record()
            self.refresh()
            return True
        self.log("draw", f"你提出求和：{msg}。")
        if interactive:
            messagebox.showinfo("求和被拒", f"{msg}，请继续对局！")
        return False

    def resign_game(self, confirm: bool = True) -> bool:
        """P4.3 玩家主动认输（对齐官方 code 21 终局语义）。"""
        if self.busy:
            return False
        if self.state.is_terminal():
            if confirm:
                messagebox.showinfo("提示", "当前对局已经结束！")
            return False
        if confirm and not messagebox.askyesno("确认认输", "确定要投子认输结束本局吗？"):
            return False
        self.gen = getattr(self, "gen", 0) + 1
        self.state.winner = 1 - self.human_seat
        self.state.win_reason = "resign"
        self.log("resign", "你选择了投子认输，AI 获胜。")
        self.save_record()
        self.refresh()
        return True

    def draw_board(self):
        cv = self.canvas
        cv.delete("all")
        cv.create_rectangle(6, TITLE_H, BOARD_W - 6, BOARD_H - 6,
                            fill=WOOD, outline=WOOD_DARK, width=4)
        cv.create_text(BOARD_W / 2, TITLE_H / 2 + 4, text="军  棋",
                       font=FONT_TITLE, fill="#3A5F2A")

        # 公路（含行营斜道、前线三通道）
        for p, ns in NEIGHBORS.items():
            for q in ns:
                if p < q:
                    x0, y0 = rc_to_xy(*p)
                    x1, y1 = rc_to_xy(*q)
                    cv.create_line(x0, y0, x1, y1, fill=ROAD_FILL, width=3)
        # 铁路（黑白虚线感：黑粗虚线）
        for p in ALL_POSITIONS:
            if not is_rail(p):
                continue
            for q in rail_neighbors(p):
                if p < q:
                    x0, y0 = rc_to_xy(*p)
                    x1, y1 = rc_to_xy(*q)
                    cv.create_line(x0, y0, x1, y1, fill=RAIL_FILL,
                                   width=5, dash=(10, 6))

        for (r, c) in CAMPS:
            x, y = rc_to_xy(r, c)
            cv.create_oval(x - 24, y - 16, x + 24, y + 16, outline="#4C7A2E",
                           width=4)
        for (r, c) in HQS:                      # 大本营橙色括号（同截图）
            x, y = rc_to_xy(r, c)
            y_top = y - CELL_H / 2 + 2
            y_bot = y + CELL_H / 2 - 2
            cv.create_line(x - 26, y_top, x + 26, y_top, fill="#DE812B", width=3)
            cv.create_line(x - 26, y_bot, x + 26, y_bot, fill="#DE812B", width=3)

    def draw_pieces(self):
        cv = self.canvas
        use_img = bool(self.sprites)
        for pos, pc in self.state.board.items():
            x, y = rc_to_xy(*pos)
            img = (self.sprites.get((pc.color, pc.rank)) if pc.revealed
                   else self.sprite_back) if use_img else None
            if img is not None:
                cv.create_image(x, y, image=img)
            elif pc.revealed:
                x0, y0 = x - CELL_W / 2 + 4, y - CELL_H / 2 + 3
                x1, y1 = x + CELL_W / 2 - 4, y + CELL_H / 2 - 3
                cv.create_rectangle(x0, y0, x1, y1, fill=face_color(pc),
                                    outline="#222", width=1)
                cv.create_text(x, y, text=RANK_CN[pc.rank], font=FONT_PIECE,
                               fill=FACE_TEXT)
            else:
                x0, y0 = x - CELL_W / 2 + 4, y - CELL_H / 2 + 3
                x1, y1 = x + CELL_W / 2 - 4, y + CELL_H / 2 - 3
                cv.create_rectangle(x0, y0, x1, y1, fill=BACK_FILL,
                                    outline=BACK_EDGE, width=2)
                cv.create_rectangle(x0 + 5, y0 + 4, x1 - 5, y1 - 4,
                                    outline="#79A855", width=1)

    def draw_markers(self):
        cv = self.canvas
        # 0. 高亮显示最后一步棋（醒目红色框与轨迹箭头，便于瞬间锁定 AI 走法）
        if getattr(self, "last_action", None) is not None:
            act = self.last_action
            is_ai = (getattr(self, "last_action_seat", None) != self.human_seat)
            trace_color = "#E60000" if is_ai else "#D90429"
            if act.kind == "flip":
                fx, fy = rc_to_xy(*act.frm)
                cv.create_rectangle(fx - CELL_W / 2 + 2, fy - CELL_H / 2 + 1,
                                    fx + CELL_W / 2 - 2, fy + CELL_H / 2 - 1,
                                    outline=trace_color, width=3)
            elif act.kind == "move":
                fx, fy = rc_to_xy(*act.frm)
                tx, ty = rc_to_xy(*act.to)
                # 起始位置：红色虚线框
                cv.create_rectangle(fx - CELL_W / 2 + 2, fy - CELL_H / 2 + 1,
                                    fx + CELL_W / 2 - 2, fy + CELL_H / 2 - 1,
                                    outline=trace_color, width=2, dash=(4, 3))
                # 目标位置：加粗红色实线框
                cv.create_rectangle(tx - CELL_W / 2 + 2, ty - CELL_H / 2 + 1,
                                    tx + CELL_W / 2 - 2, ty + CELL_H / 2 - 1,
                                    outline=trace_color, width=3)
                # 轨迹连线：带箭头的红色方向线
                cv.create_line(fx, fy, tx, ty, fill=trace_color, width=3,
                               arrow="last", arrowshape=(10, 12, 5))

        # 1. KataGo 风格实时候选走法与胜率叠加图层
        self.draw_katago_overlay()

        if self.selected is not None:
            x, y = rc_to_xy(*self.selected)
            cv.create_rectangle(x - CELL_W / 2 + 2, y - CELL_H / 2 + 1,
                                x + CELL_W / 2 - 2, y + CELL_H / 2 - 1,
                                outline=SEL, width=3)
            for a in self.targets:
                x, y = rc_to_xy(*a.to)
                capture = self.state.board.get(a.to) is not None
                cv.create_rectangle(x - CELL_W / 2 + 2, y - CELL_H / 2 + 1,
                                    x + CELL_W / 2 - 2, y + CELL_H / 2 - 1,
                                    outline=TARGET, width=3 if capture else 2,
                                    dash=None if capture else (5, 3))
        if self.pending_flip is not None:
            x, y = rc_to_xy(*self.pending_flip)
            cv.create_rectangle(x - CELL_W / 2 + 2, y - CELL_H / 2 + 1,
                                x + CELL_W / 2 - 2, y + CELL_H / 2 - 1,
                                outline=CONFIRM, width=3)
            cv.create_text(x, y + CELL_H, text="再点确认翻开", font=FONT_S,
                           fill="#A06000")
        if self.hint_action is not None:
            for pos in [self.hint_action.frm] + (
                    [self.hint_action.to] if self.hint_action.to else []):
                x, y = rc_to_xy(*pos)
                cv.create_rectangle(x - CELL_W / 2 + 2, y - CELL_H / 2 + 1,
                                    x + CELL_W / 2 - 2, y + CELL_H / 2 - 1,
                                    outline=HINT, width=3)

    def draw_katago_overlay(self):
        """在棋盘上绘制类似 KataGo / Lizzie 的实时候选选点、胜率与分值徽章。

        视觉避让设计：
          - 暗子格（flip）：背面无文字，直接在格中心绘制深色高对比胶囊徽章（#排名 + 胜率% + 分值/访问量）；
          - 明子移动（move）：绘制缩短起止端的方向箭头，并将胜率胶囊贴在目标格上下边缘，
            100% 避让格子正中央的中文军衔字样（如“司令”“军长”）。
        """
        if not self.katago_enabled.get() or self.state.is_terminal():
            return
        if self.pending_flip is not None:
            return
        if self.katago_meta.get("ply") != self.state.ply or not self.katago_candidates:
            return

        cv = self.canvas
        raw_cands = self.katago_candidates[:5]
        best_sc = float(raw_cands[0]["score"]) if raw_cands else 0.0
        # 当 #1 为唯一正解（次选已落后 >=25 分，相当于白丢一子以上）时，棋盘仅保留 #1 与 #2 对照，免除劣着箭头视觉干扰
        cands = [
            c for c in raw_cands
            if int(c["rank"]) <= 2 or (float(c["score"]) - best_sc) >= -25.0
        ]
        move_slot_used: dict[tuple[int, int], int] = {}
        cand_slots: dict[int, int] = {}
        for c in cands:
            a_c: Action = c["action"]
            if a_c.kind == "move" and a_c.to is not None:
                s_idx = move_slot_used.get(a_c.to, 0)
                cand_slots[int(c["rank"])] = s_idx
                move_slot_used[a_c.to] = s_idx + 1

        # 逆序绘制（#5 -> #1），保证 #1 主选点始终位于最顶层不被遮挡
        for c in reversed(cands):
            rk = int(c["rank"])
            act: Action = c["action"]
            sc = float(c["score"])
            delta = sc - best_sc
            w_pct = float(c["win_pct"])
            d_pct = float(c["draw_pct"])
            vis = int(c.get("visits", 0))

            if rk == 1:
                ring_c, bg_c, txt_c = KG_CYAN, KG_CYAN_BG, KG_CYAN_TXT
            elif rk == 2 and delta >= -10.0:
                ring_c, bg_c, txt_c = KG_GREEN, KG_GREEN_BG, KG_GREEN_TXT
            elif delta >= -12.0:
                ring_c, bg_c, txt_c = KG_AMBER, KG_AMBER_BG, KG_AMBER_TXT
            else:
                ring_c, bg_c, txt_c = KG_WARN, KG_WARN_BG, KG_WARN_TXT

            lw = 3 if rk == 1 else 2
            dash_pat = None if rk <= 2 else (5, 3)

            if act.kind == "flip":
                fx, fy = rc_to_xy(*act.frm)
                cv.create_rectangle(
                    fx - CELL_W / 2 + 3, fy - CELL_H / 2 + 2,
                    fx + CELL_W / 2 - 3, fy + CELL_H / 2 - 2,
                    outline=ring_c, width=lw, dash=dash_pat,
                )
                bw, bh = 35, 14
                cv.create_rectangle(
                    fx - bw, fy - bh, fx + bw, fy + bh,
                    fill=bg_c, outline=ring_c, width=1.5 if rk == 1 else 1,
                )
                cv.create_text(
                    fx, fy - 6, text=f"#{rk}  {w_pct:.1f}%",
                    font=FONT_KG_B, fill=txt_c,
                )
                sub_txt = f"{sc:+.0f}·{vis}v" if vis > 0 else f"和{d_pct:.0f}%·{sc:+.0f}"
                cv.create_text(
                    fx, fy + 6, text=sub_txt,
                    font=FONT_KG_S, fill="#CBD5E1",
                )
            elif act.kind == "move" and act.to is not None:
                fx, fy = rc_to_xy(*act.frm)
                tx, ty = rc_to_xy(*act.to)
                dx, dy = tx - fx, ty - fy
                dist = math.hypot(dx, dy)
                if dist > 28.0:
                    ux, uy = dx / dist, dy / dist
                    sx, sy = fx + ux * 16.0, fy + uy * 12.0
                    ex, ey = tx - ux * 16.0, ty - uy * 12.0
                    cv.create_line(
                        sx, sy, ex, ey, fill=ring_c, width=lw,
                        arrow="last", arrowshape=(9, 11, 4),
                        dash=None if rk == 1 else (6, 3),
                    )
                cv.create_rectangle(
                    tx - CELL_W / 2 + 3, ty - CELL_H / 2 + 2,
                    tx + CELL_W / 2 - 3, ty + CELL_H / 2 - 2,
                    outline=ring_c, width=lw, dash=dash_pat,
                )
                slot = cand_slots.get(rk, 0)
                by = (ty - CELL_H / 2 + 8) if (slot % 2 == 0) else (ty + CELL_H / 2 - 8)
                bw, bh = 37, 7
                cv.create_rectangle(
                    tx - bw, by - bh, tx + bw, by + bh,
                    fill=bg_c, outline=ring_c, width=1,
                )
                cv.create_text(
                    tx, by, text=f"#{rk} {w_pct:.0f}% ({sc:+.0f})",
                    font=FONT_KG_S if rk > 1 else FONT_KG_B, fill=txt_c,
                )

    def update_status(self):
        st = self.state
        rule_line = (f"第 {st.ply}/{self.cfg.max_plies} 手 · "
                     f"无吃子 {st.quiet}/{self.cfg.no_capture_draw_plies}"
                     f" · 循环线 {self.cfg.repetition_draw_count} 次")
        if st.is_terminal():
            if st.winner == -1:
                outcome = f"和棋（{REASON_CN.get(st.win_reason, st.win_reason)}）"
            else:
                who = "你赢了！" if st.winner == self.human_seat else "AI 获胜"
                outcome = f"{who}（{REASON_CN.get(st.win_reason, st.win_reason)}）"
            text = f"{outcome} — 点【新局】再来\n{rule_line}"
        elif st.turn == self.human_seat:
            my = st.my_color()
            who = f"你执{COLOR_CN[my]}" if my else "你（首翻定色）"
            last_hint = ""
            desc = getattr(self, "last_action_desc", "")
            if desc and getattr(self, "last_action_seat", None) != self.human_seat:
                last_hint = f"\n[AI刚走]: {desc}"
            text = f"轮到你（{who}）：点己方明子走子，或点暗子翻开{last_hint}\n{rule_line}"
        else:
            text = f"轮到 AI…\n{rule_line}"
        self.status.config(text=text)

    def update_pool(self):
        rem = self.state.remaining_types()
        self.pool_text.config(state="normal")
        self.pool_text.delete("1.0", "end")
        for color in ("r", "b"):
            items = [f"{RANK_CN[r]}×{rem.get((color, r), 0)}"
                     for r in Rank if rem.get((color, r))]
            self.pool_text.insert("end",
                                  f"{COLOR_CN[color]}方暗子: " + " ".join(items) + "\n")
        self.pool_text.config(state="disabled")


def main():
    root = tk.Tk()
    GuiApp(root)
    root.mainloop()


launch_gui = main


if __name__ == "__main__":
    main()
