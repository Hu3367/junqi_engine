"""P2 阶段：复盘数据行为克隆（Behavior Cloning）训练管线。

严格遵守 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md 规范：
1. 训练公共视角 Policy，只在合法动作上做归一化，学习人类翻棋节奏与走子习惯；
2. Value 严格仅在 has_value=True（明确胜负/规则和棋）上反向传播，不污染未终局数据；
3. 输出带元数据签名的标准权重文件 models/bc_best.pt。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import DEFAULT_P1_DIR, NpzReplayDataset
from .encoder import NUM_CHANNELS
from .net import JunqiNet


def evaluate_model(model: JunqiNet, val_loader: DataLoader,
                   device: torch.device, value_weight: float = 0.5) -> dict:
    """在验证集上全面评估 Policy 和 Value 指标。"""
    model.eval()
    total_loss = 0.0
    total_policy_loss = 0.0
    total_value_loss = 0.0
    correct_top1 = 0
    correct_top3 = 0
    total_samples = 0
    value_samples = 0

    phase_counts = {0: 0, 1: 0, 2: 0}
    phase_top1 = {0: 0, 1: 0, 2: 0}
    v_pred_all: list = []
    v_true_all: list = []
    v_scalar_all: list = []
    v_target_all: list = []

    with torch.no_grad():
        for batch_data in val_loader:
            states, masks, actions, values, val_classes, has_values, phases = batch_data

            states = states.to(device)
            masks = masks.to(device)
            actions = actions.to(device)
            values = values.to(device)
            val_classes = val_classes.to(device)
            has_values = has_values.to(device)
            phases = phases.to(device)

            batch_sz = actions.size(0)
            total_samples += batch_sz

            logits, pred_val = model(states, legal_mask=masks)
            loss_p = F.cross_entropy(logits, actions)
            total_policy_loss += loss_p.item() * batch_sz

            # Value Loss
            loss_v = torch.tensor(0.0, device=device)
            if has_values.sum() > 0:
                if pred_val.shape[-1] == 3:
                    loss_v = F.cross_entropy(pred_val[has_values], val_classes[has_values])
                else:
                    pred_v_sub = pred_val.squeeze(-1)[has_values]
                    target_v_sub = values[has_values]
                    loss_v = F.mse_loss(pred_v_sub, target_v_sub)
                n_v = has_values.sum().item()
                value_samples += n_v
                total_value_loss += loss_v.item() * n_v
                # Value 平衡准确率（宏平均召回）：BC 选型不能只看 Policy Top1 ——
                # P3 入口判据是 Value 健康度，而"Policy Top1 最优"的轮次往往 Value 还很弱
                # （实测 2026-09-18：p1_v5 上 Top1 最优 = epoch 4，而 Value 头到后期才收敛）。
                if pred_val.shape[-1] == 3:
                    v_pred = pred_val[has_values].argmax(dim=-1)
                    v_true = val_classes[has_values]
                    v_pred_all.append(v_pred.detach().cpu())
                    v_true_all.append(v_true.detach().cpu())
                    # Value 标量（胜率−负率）与其 MAE 目标，用于与 train_rl 验收线对齐
                    pv = (torch.softmax(pred_val[has_values], dim=-1)[:, 0]
                          - torch.softmax(pred_val[has_values], dim=-1)[:, 2])
                    v_scalar_all.append(pv.detach().cpu())
                    v_target_all.append(values[has_values].detach().cpu())

            loss = loss_p + value_weight * loss_v
            total_loss += loss.item() * batch_sz

            # Top-1
            pred_top1 = logits.argmax(dim=-1)
            is_top1 = (pred_top1 == actions)
            correct_top1 += is_top1.sum().item()

            # Top-3
            _, top3_indices = logits.topk(3, dim=-1)
            is_top3 = (top3_indices == actions.unsqueeze(-1)).any(dim=-1)
            correct_top3 += is_top3.sum().item()

            # 分阶段统计
            for p_idx in (0, 1, 2):
                mask_p = (phases == p_idx)
                p_cnt = mask_p.sum().item()
                if p_cnt > 0:
                    phase_counts[p_idx] += p_cnt
                    phase_top1[p_idx] += (is_top1 & mask_p).sum().item()

    avg_loss = total_loss / total_samples if total_samples else 0.0
    avg_p_loss = total_policy_loss / total_samples if total_samples else 0.0
    avg_v_loss = total_value_loss / value_samples if value_samples else 0.0
    top1_acc = correct_top1 / total_samples if total_samples else 0.0
    top3_acc = correct_top3 / total_samples if total_samples else 0.0

    # Value 平衡准确率（宏平均召回；与 train_rl 的 Value 验收口径一致）+ MAE
    val_balanced_acc = 0.0
    val_mae = 0.0
    if v_true_all:
        y_true = torch.cat(v_true_all).numpy()
        y_pred = torch.cat(v_pred_all).numpy()
        recalls = [float((y_pred[y_true == c] == c).mean()) if (y_true == c).any() else 0.0
                   for c in range(3)]
        val_balanced_acc = sum(recalls) / 3.0
        s_pred = torch.cat(v_scalar_all).numpy()
        s_true = torch.cat(v_target_all).numpy()
        val_mae = float(np.abs(s_pred - s_true).mean())

    return {
        "val_loss": avg_loss,
        "policy_loss": avg_p_loss,
        "value_loss": avg_v_loss,
        "top1_acc": top1_acc,
        "top3_acc": top3_acc,
        "val_value_balanced_acc": val_balanced_acc,
        "val_value_mae": val_mae,
        "phase_top1": {
            "opening": phase_top1[0] / phase_counts[0] if phase_counts[0] else 0.0,
            "midgame": phase_top1[1] / phase_counts[1] if phase_counts[1] else 0.0,
            "endgame": phase_top1[2] / phase_counts[2] if phase_counts[2] else 0.0,
        }
    }


def _save_checkpoint(model, optimizer, state, num_blocks: int, channels: int,
                     epoch: int, val_metrics: dict, select_metric: str,
                     out_path: str, v_top1: float, v_bal: float,
                     v_mae: float) -> None:
    """保存一个检查点并打印选择依据（供正常轮次与 fallback 复用，避免字段双写漂移）。"""
    torch.save({
        "model_state": state,
        "optimizer_state": optimizer.state_dict(),
        "num_blocks": num_blocks,
        "channels": channels,
        "in_channels": NUM_CHANNELS,
        "action_size": 3650,
        # 2026-09-18：架构开关必须落盘（缺席会被 load_from_file 当成 False ⇒
        # 标量旁路的 value_scalar.* 静默丢失，等于白训）
        "scalar_skip": bool(model.scalar_skip),
        "epoch": epoch,
        "val_top1": v_top1,
        "val_top3": val_metrics.get("top3_acc", 0.0),
        "val_value_balanced_acc": v_bal,
        "val_value_mae": v_mae,
        "select_metric": select_metric,
        "val_metrics": val_metrics,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, out_path)
    print(f"  --> [Checkpointed] 保存最佳模型至 {out_path} "
          f"(Epoch {epoch}, Val Top1: {v_top1*100:.2f}%, "
          f"Value平衡acc: {v_bal:.4f}, ValueMAE: {v_mae:.4f}, "
          f"选择依据: {select_metric})")


def train_bc(train_npz: str = f"{DEFAULT_P1_DIR}/train.npz",
             val_npz: str = f"{DEFAULT_P1_DIR}/val.npz",
             out_path: str = "models/bc_best.pt",
             epochs: int = 20, batch_size: int = 256,
             lr: float = 1e-3, value_weight: float = 0.5,
             num_blocks: int = 6, channels: int = 128,
             device: Optional[str] = None, seed: int = 2026,
             select_metric: str = "policy_top1",
             scalar_skip: bool = False) -> dict:
    """执行行为克隆主训练循环。

    `select_metric`（2026-09-18 新增，默认保持既有行为）：
      - "policy_top1"（默认）：按验证集 Policy Top-1 保存最佳；与历史一致。
      - "value_balacc"：按验证集 **Value 平衡准确率** 保存最佳。
      - "value_accept"：在 `value_balacc` 基础上**加 MAE 作为并列打破**（acc 更优优先；
        acc 差 ≤ 0.01 时取 MAE 更低者）。

    ⚠️ `value_accept` **为什么不再吃"验收线阈值"**：曾用 `--accept-min-acc/--accept-max-mae`
    按验收线筛轮次，但那些阈值是**测试集刻度**的，而 val 的"恒 Draw" MAE 是 0.5518
    （test 是 0.4517，因为 val 和棋占 44.8%、test 占 54.8%）⇒ 拿它筛 val 轮次必然空转
    （实测 15 轮全部"不合格"）。用相对比较（acc 优先、MAE 并列打破）就没有跨划分刻度问题。
    需要按划分标定的绝对阈值请用 `scripts/audit_value_dataset_splits.py` 先看基线。
    """
    # 1. 种子与设备
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # ⚠️ 2026-09-18：**必须**开确定性，否则"同一个 seed 两次跑"会得到完全不同的权重
    # （实测 bc_v5.pt 与同种子重跑只有 10/106 张量逐位相同、最大绝对差 194、
    #  且最佳轮次都不同 —— cuDNN/cuBLAS 非确定性 kernel 所致）。
    # 后果：任何"某基座已过线"的结论都会不可复现，多 seed 稳健性也无从度量。
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if device is None:
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device_str = device
    dev = torch.device(device_str)
    print(f"[Train BC] 训练设备: {dev}, 批大小: {batch_size}, 轮数: {epochs}, 初始学习率: {lr}"
          f"（确定性模式: cudnn.deterministic=True）")

    # 2. 数据加载
    train_ds = NpzReplayDataset(train_npz)
    val_ds = NpzReplayDataset(val_npz)
    print(f"[Train BC] 训练集样本数: {len(train_ds)}, 验证集样本数: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              pin_memory=(dev.type == "cuda"), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            pin_memory=(dev.type == "cuda"))

    # 3. 初始化网络与优化器
    model = JunqiNet(in_channels=NUM_CHANNELS, num_blocks=num_blocks,
                     channels=channels, scalar_skip=scalar_skip).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    best_top1 = -1.0
    best_metrics = {}
    history = []
    best_score = -1.0                     # 按 select_metric 追踪的最佳值
    best_bal = -1.0                       # value_accept：当前最佳平衡准确率
    best_mae = float("inf")               # value_accept：当前最佳轮次的 MAE

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_p_loss = 0.0
        train_v_loss = 0.0
        train_correct_top1 = 0
        train_total = 0
        v_samples = 0

        ep_start = time.time()

        for batch_data in train_loader:
            states, masks, actions, values, val_classes, has_values, _ = batch_data

            states = states.to(dev)
            masks = masks.to(dev)
            actions = actions.to(dev)
            values = values.to(dev)
            val_classes = val_classes.to(dev)
            has_values = has_values.to(dev)

            optimizer.zero_grad()
            logits, pred_val = model(states, legal_mask=masks)

            # Policy Loss
            loss_p = F.cross_entropy(logits, actions)

            # Value Loss (仅在有效胜负样本上计算)
            loss_v = torch.tensor(0.0, device=dev)
            if has_values.sum() > 0:
                if pred_val.shape[-1] == 3:
                    loss_v = F.cross_entropy(pred_val[has_values], val_classes[has_values])
                else:
                    loss_v = F.mse_loss(pred_val.squeeze(-1)[has_values], values[has_values])
                n_v = has_values.sum().item()
                v_samples += n_v
                train_v_loss += loss_v.item() * n_v

            loss = loss_p + value_weight * loss_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            batch_sz = actions.size(0)
            train_total += batch_sz
            train_loss += loss.item() * batch_sz
            train_p_loss += loss_p.item() * batch_sz
            train_correct_top1 += (logits.argmax(dim=-1) == actions).sum().item()

        scheduler.step()
        ep_duration = time.time() - ep_start

        # 评估验证集
        val_metrics = evaluate_model(model, val_loader, dev, value_weight=value_weight)

        t_top1 = train_correct_top1 / train_total if train_total else 0.0
        t_loss = train_loss / train_total if train_total else 0.0
        t_p_loss = train_p_loss / train_total if train_total else 0.0
        t_v_loss = train_v_loss / v_samples if v_samples else 0.0
        v_top1 = val_metrics["top1_acc"]
        v_top3 = val_metrics["top3_acc"]
        v_loss = val_metrics["val_loss"]
        v_bal = float(val_metrics.get("val_value_balanced_acc", 0.0))
        v_mae = float(val_metrics.get("val_value_mae", 0.0))

        log_entry = {
            "epoch": epoch,
            "train_loss": t_loss,
            "train_policy_loss": t_p_loss,
            "train_value_loss": t_v_loss,
            "train_top1": t_top1,
            "val_loss": v_loss,
            "val_top1": v_top1,
            "val_top3": v_top3,
            "val_value_balanced_acc": v_bal,
            "val_value_mae": v_mae,
            "val_phase_top1": val_metrics["phase_top1"],
            "lr": optimizer.param_groups[0]["lr"],
            "time_sec": ep_duration
        }
        history.append(log_entry)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({ep_duration:.1f}s) - "
              f"Train Loss: {t_loss:.4f} (P: {t_p_loss:.4f}, V: {t_v_loss:.4f}), Top1: {t_top1*100:.2f}% | "
              f"Val Loss: {v_loss:.4f}, Top1: {v_top1*100:.2f}%, Top3: {v_top3*100:.2f}%, "
              f"Value平衡acc: {v_bal:.4f}, ValueMAE: {v_mae:.4f} | "
              f"Phase Top1: (开:{val_metrics['phase_top1']['opening']*100:.1f}%, "
              f"中:{val_metrics['phase_top1']['midgame']*100:.1f}%, "
              f"残:{val_metrics['phase_top1']['endgame']*100:.1f}%)")

        if select_metric == "value_balacc":
            improve = v_bal > best_score
        elif select_metric == "value_accept":
            # acc 优先（差 > 0.01 才算更优）；acc 并列时取 MAE 更低者
            improve = (v_bal > best_bal + 0.01) or (
                v_bal >= best_bal - 0.01 and v_mae < best_mae)
        else:
            improve = v_top1 > best_score
        if improve:
            if select_metric == "value_accept":
                best_bal = max(best_bal, v_bal)
                best_mae = v_mae if v_bal >= best_bal - 0.01 else best_mae
            best_score = (v_bal if select_metric == "value_balacc"
                          else v_top1 if select_metric == "policy_top1" else best_bal)
            best_top1 = v_top1
            best_metrics = val_metrics
            best_metrics["epoch"] = epoch
            _save_checkpoint(model, optimizer, model.state_dict(), num_blocks,
                             channels, epoch, val_metrics, select_metric, out_path,
                             v_top1, v_bal, v_mae)

    total_time = time.time() - start_time
    print(f"\n[Train BC] 训练完成！总耗时: {total_time:.1f}s, 最佳 Val Top1: "
          f"{best_top1*100:.2f}% (Epoch {best_metrics.get('epoch', 0)}), "
          f"该轮 Value 平衡acc: {best_metrics.get('val_value_balanced_acc', 0.0):.4f}")

    # 保存训练历史
    hist_path = os.path.splitext(out_path)[0] + "_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"best_metrics": best_metrics, "history": history}, f, indent=2, ensure_ascii=False)

    return {
        "best_val_top1": best_top1,
        "best_metrics": best_metrics,
        "total_time_sec": total_time,
        "model_path": out_path
    }


def main():
    parser = argparse.ArgumentParser(description="军棋翻棋行为克隆 (BC) 训练")
    parser.add_argument("--train-npz", default=f"{DEFAULT_P1_DIR}/train.npz", help="训练集 npz 路径")
    parser.add_argument("--val-npz", default=f"{DEFAULT_P1_DIR}/val.npz", help="验证集 npz 路径")
    parser.add_argument("--out", default="models/bc_best.pt", help="输出模型路径")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    parser.add_argument("--value-weight", type=float, default=0.5, help="Value 损失权重")
    parser.add_argument("--blocks", type=int, default=6, help="ResNet 残差块数量")
    parser.add_argument("--channels", type=int, default=128, help="网络隐藏通道数")
    parser.add_argument("--device", default=None, help="训练设备 (cuda:0 / cpu)")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    parser.add_argument("--scalar-skip", action="store_true",
                        help="启用显式标量旁路（17 维公共信息标量直连 Value 头；"
                             "实测依据：同信息线性模型 AUC 0.86/0.96 ≫ 卷积网络 0.72/0.79）")
    parser.add_argument("--select-metric", default="policy_top1",
                        choices=("policy_top1", "value_balacc", "value_accept"),
                        help="检查点选择依据：policy_top1（默认，与历史一致）、"
                             "value_balacc（Value 平衡准确率）或 value_accept"
                             "（acc 优先、MAE 并列打破；不用跨划分的绝对阈值）")

    args = parser.parse_args()
    train_bc(
        train_npz=args.train_npz,
        val_npz=args.val_npz,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        value_weight=args.value_weight,
        num_blocks=args.blocks,
        channels=args.channels,
        device=args.device,
        seed=args.seed,
        select_metric=args.select_metric,
        scalar_skip=args.scalar_skip,
    )


if __name__ == "__main__":
    main()
