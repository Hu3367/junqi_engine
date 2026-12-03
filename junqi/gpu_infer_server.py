"""P3/P4 单卡集中动态微批推理服务（Centralized Single-GPU Dynamic Batch Inference Server）。

设计动机：
- Windows `spawn` 模式下，若让 16 个自博弈子进程各自初始化 CUDA 上下文，仅驱动上下文就会耗尽
  16GB 显存并引发严重内核排队争抢；若把子进程全部退回 CPU，则 RTX 4080 SUPER 在占总时长 98%
  的自博弈阶段处于完全闲置状态。
- 本模块采用「多进程 CPU 棋盘推演（16 个独立 GIL 并发跑规则/MCTS/C++ 陪练）+ 主进程单卡集中推理线程」架构：
  1. 子进程零 CUDA 上下文（0 MB 子进程显存），同时自动设置 `torch.set_num_threads(1)` 消除 OpenMP 抢锁；
  2. 子进程使用紧凑 `float16` 状态张量 `(B, 38, 12, 5)`（每局面仅 4.56 KB）与合法动作下标数组发起请求；
  3. 主进程后台线程通过微秒级动态攒批（Coalescing）将多个 Worker 的并发波合并为单次大批量 GPU 前向，
     并仅回传合法动作对应的紧凑概率向量与标量价值（每局面 < 200 B）。
  4. `RemoteJunqiNet` 完整实现 `JunqiNet.predict_state` 与 `predict_batch` 接口，对 `MCTS` 与 `NNAgent` 零侵入透明替换。
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import ACTION_SPACE_SIZE, action_to_index, encode_state_np
from .net import JunqiNet
from .state import Action, GameState

# 子进程级全局连接上下文（由 Pool initializer 注入）
_WORKER_ID: int = -1
_REQ_QUEUE = None
_RECV_CONN = None
_SLOT_IN_CHANNELS: Dict[int, int] = {}
_SLOT_MACRO_WDL: Dict[int, bool] = {}


def init_gpu_worker(
    worker_id_queue,
    req_queue,
    recv_conns,
    slot_in_channels: Optional[Dict[int, int]] = None,
    slot_macro_wdl: Optional[Dict[int, bool]] = None,
) -> None:
    """多进程 Pool 初始化钩子：绑定专属私有返回管道并锁死单进程 CPU 线程数为 1。"""
    global _WORKER_ID, _REQ_QUEUE, _RECV_CONN, _SLOT_IN_CHANNELS, _SLOT_MACRO_WDL
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    wid = int(worker_id_queue.get())
    _WORKER_ID = wid
    _REQ_QUEUE = req_queue
    _RECV_CONN = recv_conns[wid]
    _SLOT_IN_CHANNELS = dict(slot_in_channels or {})
    _SLOT_MACRO_WDL = dict(slot_macro_wdl or {})


def is_gpu_worker_initialized() -> bool:
    return _WORKER_ID >= 0 and _REQ_QUEUE is not None and _RECV_CONN is not None


class RemoteJunqiNet:
    """子进程侧轻量网络代理：外观与 `JunqiNet` 推理接口完全一致，底层走主进程 GPU 集中攒批队列。"""

    def __init__(self, slot_id: int = 0, in_channels: Optional[int] = None, use_macro_wdl: Optional[bool] = None):
        self.slot_id = int(slot_id)
        self._explicit_in_channels = in_channels
        self._explicit_macro_wdl = use_macro_wdl

    @property
    def in_channels(self) -> int:
        if self._explicit_in_channels is not None:
            return int(self._explicit_in_channels)
        return int(_SLOT_IN_CHANNELS.get(self.slot_id, 38))

    @property
    def use_macro_wdl(self) -> bool:
        if self._explicit_macro_wdl is not None:
            return bool(self._explicit_macro_wdl)
        return bool(_SLOT_MACRO_WDL.get(self.slot_id, False))

    def eval(self):
        return self

    def to(self, _device):
        return self

    def predict_state(
        self,
        state: GameState,
        seat: int | None = None,
        world: Optional[dict] = None,
        history_counts: Optional[dict] = None,
        device: torch.device | str = "cpu",
        acts: Optional[list] = None,
        draw_offset: float = 0.0,
    ) -> Tuple[Dict[Action, float], float]:
        st_seat = state.turn if seat is None else seat
        return self.predict_batch([(state, st_seat, world, history_counts, acts, draw_offset)], device=device)[0]

    def predict_root_wdl(
        self,
        state: GameState,
        seat: int | None = None,
        history_counts: Optional[dict] = None,
        device: torch.device | str = "cpu",
        acts: Optional[list] = None,
    ) -> Tuple[Dict[Action, float], Tuple[float, float, float]]:
        """远端单次根节点三分类 WDL 精确还原（基于服务端已回传的 `val = W - L` 与 `draw = D` 代数恒等解算）。"""
        if not is_gpu_worker_initialized():
            raise RuntimeError("RemoteJunqiNet 仅可在经 init_gpu_worker 初始化的子进程中调用")
        st_seat = state.turn if seat is None else int(seat)
        acts_use = acts if acts is not None else state.legal_actions()
        if not acts_use:
            return {}, (0.0, 1.0, 0.0)
        idxs = np.fromiter((action_to_index(a) for a in acts_use), dtype=np.int16, count=len(acts_use))
        x_np = encode_state_np(
            state, seat=st_seat, world=None, history_counts=history_counts, in_channels=self.in_channels
        ).astype(np.float16, copy=False)
        _REQ_QUEUE.put((_WORKER_ID, self.slot_id, x_np[np.newaxis, ...], [idxs]))
        status, payload = _RECV_CONN.recv()
        if status != "OK":
            raise RuntimeError(f"GPUInferenceServer 远端推理异常: {payload}")
        item_out = payload[0]
        probs_1d = item_out[0]
        v = float(item_out[1])
        d = max(0.0, min(1.0, float(item_out[2]))) if len(item_out) > 2 else max(0.0, 1.0 - abs(v))
        w = max(0.0, 0.5 * ((1.0 - d) + v))
        l = max(0.0, 0.5 * ((1.0 - d) - v))
        z = max(1e-9, w + d + l)
        pol = dict(zip(acts_use, probs_1d.tolist()))
        return pol, (w / z, d / z, l / z)

    def predict_batch(
        self,
        items: Sequence[tuple],
        device: torch.device | str = "cpu",
    ) -> List[Tuple[Dict[Action, float], float]]:
        if not items:
            return []
        if not is_gpu_worker_initialized():
            raise RuntimeError("RemoteJunqiNet 仅可在经 init_gpu_worker 初始化的子进程中调用")

        n = len(items)
        results: List[Optional[Tuple[Dict[Action, float], float]]] = [None] * n
        valid_pos: List[int] = []
        valid_acts: List[List[Action]] = []
        valid_draw_offs: List[float] = []
        act_idx_list: List[np.ndarray] = []
        xs_list: List[np.ndarray] = []

        for k, it in enumerate(items):
            st: GameState = it[0]
            seat = st.turn if it[1] is None else int(it[1])
            # P0 硬约束：推理与树搜索一律使用纯公共状态（world=None）
            hist = it[3] if len(it) > 3 else None
            acts = it[4] if (len(it) > 4 and it[4] is not None) else st.legal_actions()
            d_off = float(it[5]) if (len(it) > 5 and it[5] is not None) else 0.0
            if not acts:
                results[k] = ({}, 0.0)
                continue
            valid_pos.append(k)
            valid_acts.append(acts)
            valid_draw_offs.append(d_off)
            idxs = np.fromiter((action_to_index(a) for a in acts), dtype=np.int16, count=len(acts))
            act_idx_list.append(idxs)
            x_np = encode_state_np(st, seat=seat, world=None, history_counts=hist,
                                   in_channels=self.in_channels)
            xs_list.append(x_np.astype(np.float16, copy=False))

        if valid_pos:
            xs_pack = np.stack(xs_list, axis=0)
            _REQ_QUEUE.put((_WORKER_ID, self.slot_id, xs_pack, act_idx_list))
            status, payload = _RECV_CONN.recv()
            if status != "OK":
                raise RuntimeError(f"GPUInferenceServer 远端推理异常: {payload}")
            for pos_idx, acts, d_off, item_out in zip(valid_pos, valid_acts, valid_draw_offs, payload):
                probs_1d = item_out[0]
                val = float(item_out[1])
                if d_off != 0.0 and len(item_out) > 2:
                    val += d_off * float(item_out[2])
                pol = dict(zip(acts, probs_1d.tolist()))
                results[pos_idx] = (pol, val)

        return results  # type: ignore[return-value]


class GPUInferenceServer:
    """主进程单卡集中推理服务器（支持多槽位模型驻留与跨进程动态微批合并）。"""

    def __init__(
        self,
        models: Dict[int, JunqiNet],
        num_workers: int,
        device: str = "cuda",
        max_batch_states: int = 256,
        coalesce_sec: float = 0.0012,
    ):
        if not models:
            raise ValueError("GPUInferenceServer 至少需要注册 1 个模型")
        self.device = torch.device(device)
        self.num_workers = max(1, int(num_workers))
        self.max_batch_states = max(8, int(max_batch_states))
        self.coalesce_sec = max(0.0, float(coalesce_sec))

        self.models: Dict[int, JunqiNet] = {}
        for slot, m in models.items():
            m_dev = m.to(self.device)
            nn.Module.train(m_dev, False)
            self.models[int(slot)] = m_dev

        ctx = mp.get_context("spawn")
        self._worker_id_queue = ctx.Queue()
        for wid in range(self.num_workers):
            self._worker_id_queue.put(wid)

        self._req_queue = ctx.Queue()
        pipes = [ctx.Pipe(duplex=False) for _ in range(self.num_workers)]
        self._recv_conns = [p[0] for p in pipes]
        self._send_conns = [p[1] for p in pipes]

        self._thread: Optional[threading.Thread] = None
        self._running = False

        # 吞吐遥测统计
        self.total_batches: int = 0
        self.total_requests: int = 0
        self.total_states: int = 0
        self.gpu_forward_sec: float = 0.0
        self._start_wall: float = 0.0

    def worker_initargs(self) -> tuple:
        """返回供 `multiprocessing.Pool(..., initializer=init_gpu_worker, initargs=...)` 使用的参数元组。"""
        slot_ch = {int(slot): int(getattr(m, "in_channels", 38)) for slot, m in self.models.items()}
        slot_macro = {int(slot): bool(getattr(m, "use_macro_wdl", False)) for slot, m in self.models.items()}
        return (self._worker_id_queue, self._req_queue, self._recv_conns, slot_ch, slot_macro)

    def start(self) -> "GPUInferenceServer":
        if self._running:
            return self
        self._running = True
        self._start_wall = time.perf_counter()
        self._thread = threading.Thread(
            target=self._serve_loop, name="JunqiGPUInferServer", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        try:
            self._req_queue.put(None)
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        for c in self._send_conns:
            try:
                c.close()
            except Exception:
                pass
        for c in self._recv_conns:
            try:
                c.close()
            except Exception:
                pass

    def __enter__(self) -> "GPUInferenceServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def stats_summary(self) -> dict:
        wall = max(time.perf_counter() - self._start_wall, 1e-6) if self._start_wall else 1e-6
        avg_bs = self.total_states / max(1, self.total_batches)
        return {
            "batches": self.total_batches,
            "requests": self.total_requests,
            "states": self.total_states,
            "avg_batch_states": round(avg_bs, 1),
            "gpu_forward_sec": round(self.gpu_forward_sec, 3),
            "states_per_wall_sec": round(self.total_states / wall, 1),
            "states_per_gpu_sec": round(self.total_states / max(self.gpu_forward_sec, 1e-6), 1),
        }

    def _serve_loop(self) -> None:
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        stop_seen = False
        while not stop_seen:
            try:
                first = self._req_queue.get(timeout=0.5)
            except queue.Empty:
                if not self._running:
                    break
                continue

            if first is None:
                break

            reqs = [first]
            n_states = int(first[2].shape[0])

            # 动态微批合并：立刻排空队列中已到达的并发请求，必要时做亚毫秒级等待凑满大 Batch
            # 在 RTX 4080 等现代显卡上 bs=64..128 与 bs=8 前向耗时几乎相同（~7ms 核启动受限），
            # 适当凑齐 >= num_workers//2 个并发请求可使吞吐成倍放大。
            target_reqs = min(self.num_workers, max(4, (self.num_workers * 3) // 4))
            deadline = time.perf_counter() + self.coalesce_sec
            while n_states < self.max_batch_states:
                try:
                    nxt = self._req_queue.get_nowait()
                    if nxt is None:
                        stop_seen = True
                        break
                    reqs.append(nxt)
                    n_states += int(nxt[2].shape[0])
                except queue.Empty:
                    if self.num_workers > 1 and len(reqs) < target_reqs and time.perf_counter() < deadline:
                        time.sleep(0.0001)
                        continue
                    break

            # 按模型槽位分组批量前向
            by_slot: Dict[int, list] = {}
            for r in reqs:
                by_slot.setdefault(int(r[1]), []).append(r)

            for slot_id, slot_reqs in by_slot.items():
                model = self.models.get(slot_id)
                if model is None:
                    err = f"未注册的模型槽位 slot_id={slot_id}"
                    for wid, _s, _x, _il in slot_reqs:
                        self._send_conns[wid].send(("ERR", err))
                    continue

                try:
                    t_gpu0 = time.perf_counter()
                    xs_cat = np.concatenate([r[2] for r in slot_reqs], axis=0)
                    tot_rows = int(xs_cat.shape[0])
                    masks_np = np.zeros((tot_rows, ACTION_SPACE_SIZE), dtype=bool)
                    row = 0
                    for _wid, _sid, _x, idx_list in slot_reqs:
                        for idxs in idx_list:
                            masks_np[row, idxs] = True
                            row += 1

                    with torch.inference_mode():
                        x_t = torch.from_numpy(xs_cat).to(device=self.device, dtype=torch.float32)
                        m_t = torch.from_numpy(masks_np).to(device=self.device)
                        logits, v_out = model(x_t, legal_mask=m_t)
                        probs_gpu = F.softmax(logits, dim=-1)
                        if v_out.shape[-1] == 3:
                            vp = F.softmax(v_out, dim=-1)
                            vals_gpu = vp[:, 0] - vp[:, 2]
                            draws_gpu = vp[:, 1]
                        else:
                            vals_gpu = v_out.squeeze(-1)
                            draws_gpu = torch.zeros_like(vals_gpu)
                        probs_cpu = probs_gpu.cpu().numpy()
                        vals_cpu = vals_gpu.cpu().numpy()
                        draws_cpu = draws_gpu.cpu().numpy()

                    self.gpu_forward_sec += (time.perf_counter() - t_gpu0)
                    self.total_batches += 1
                    self.total_requests += len(slot_reqs)
                    self.total_states += tot_rows

                    row = 0
                    for wid, _sid, _x, idx_list in slot_reqs:
                        reply = []
                        for idxs in idx_list:
                            reply.append((probs_cpu[row, idxs], float(vals_cpu[row]), float(draws_cpu[row])))
                            row += 1
                        self._send_conns[wid].send(("OK", reply))
                except Exception as exc:  # noqa: BLE001
                    msg = f"{type(exc).__name__}: {exc}"
                    for wid, _sid, _x, _il in slot_reqs:
                        try:
                            self._send_conns[wid].send(("ERR", msg))
                        except Exception:
                            pass
