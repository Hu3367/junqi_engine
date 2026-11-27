"""Build Trajectory-SWA V4 candidate strictly using train/val splits (zero test touch).

Combines the shared-basin V4 trajectory checkpoints (v4_0, v4_1_distill, v4_1_rl,
v4_2_distill, v4_2_rl) via validation-guided Model Soup / SWA + exact BatchNorm
running-statistics recalibration on train splits, preserving 100% single-network
architecture and zero touch on datasets/p1_v6_62ch/test.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.net import JunqiNet
from junqi.p2_dual_distill import evaluate_value_health, load_p1_arrays


def recalibrate_bn(net: JunqiNet, train_states: np.ndarray, device: str = "cuda", batch_size: int = 512) -> None:
    bn_layers = [m for m in net.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if not bn_layers:
        return
    saved_mom = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None
    net.train()
    with torch.no_grad():
        for b0 in range(0, len(train_states), batch_size):
            xb = torch.from_numpy(train_states[b0: b0 + batch_size]).float().to(device)
            net(xb)
    for m, mom in zip(bn_layers, saved_mom):
        m.momentum = mom
    net.eval()


@torch.no_grad()
def eval_blunder_val(net: JunqiNet, bval: Dict[str, np.ndarray], device: str = "cuda") -> Dict[str, float]:
    net.eval()
    st = bval["states"]
    mk = bval["masks"].astype(bool)
    idx_a = bval["teacher_act_indices"]
    sc_a = bval["teacher_act_scores"]
    best_s = bval["teacher_best_score"]

    regrets: List[float] = []
    blunders = 0
    top1 = 0
    for b0 in range(0, len(st), 256):
        xb = torch.from_numpy(st[b0: b0 + 256]).float().to(device)
        mb = torch.from_numpy(mk[b0: b0 + 256]).to(device)
        logits, _ = net(xb, mb)
        preds = logits.argmax(dim=-1).cpu().numpy()
        for i, pa in enumerate(preds):
            row_i = b0 + i
            ia = idx_a[row_i]
            sa = sc_a[row_i]
            bs = float(best_s[row_i])
            valid = ia >= 0
            ia_v = ia[valid]
            sa_v = sa[valid]
            if len(ia_v) == 0:
                continue
            best_act = int(ia_v[int(np.argmax(sa_v))])
            if int(pa) == best_act:
                top1 += 1
            hit = np.where(ia_v == int(pa))[0]
            ps = float(sa_v[int(hit[0])]) if len(hit) > 0 else float(sa_v.min())
            reg = max(0.0, bs - ps)
            regrets.append(reg)
            if reg >= 15.0:
                blunders += 1
    n = max(1, len(regrets))
    return {
        "top1": round(top1 / n, 4),
        "mean_regret": round(float(np.mean(regrets)), 3),
        "blunder_rate": round(blunders / n, 4),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpts = {
        "v4_0": "models/v4_0_62ch_rail_attn.pt",
        "v4_1_dist": "models/v4_1_distill_cand.pt",
        "v4_1_rl": "models/v4_1_62ch_rail_attn.pt",
        "v4_2_dist": "models/v4_2_distill_cand.pt",
        "v4_2_rl": "models/v4_2_62ch_rail_attn.pt",
    }
    sds = {}
    base_net = None
    for k, p in ckpts.items():
        net = JunqiNet.load_from_file(p, device="cpu")
        sds[k] = {pn: pv.detach().clone().float() for pn, pv in net.state_dict().items()}
        if base_net is None:
            base_net = net

    # Load ONLY train & val sets (strictly ZERO touch on p1_v6_62ch/test!)
    p1_val = load_p1_arrays("datasets/p1_v6_62ch", "val")
    p1_tr = load_p1_arrays("datasets/p1_v6_62ch", "train")
    with np.load("datasets/blunder_bank_w2_62ch/val.npz") as d_bv:
        b_val = {k: d_bv[k].copy() for k in d_bv.files}
    with np.load("datasets/blunder_bank_w2_62ch/train.npz") as d_bt:
        b_tr_states = d_bt["states"].copy()

    rng = np.random.default_rng(2026)
    p1_sub = p1_tr["x"][rng.choice(len(p1_tr["x"]), size=min(6000, len(p1_tr["x"])), replace=False)]
    bn_calib_states = np.concatenate([p1_sub, b_tr_states], axis=0)
    assert float(np.abs(bn_calib_states[:, 35]).max()) == 0.0

    recipes = [
        ("soup_balanced", {"v4_0": 0.15, "v4_1_dist": 0.20, "v4_1_rl": 0.25, "v4_2_dist": 0.15, "v4_2_rl": 0.25}),
        ("soup_rl_heavy", {"v4_0": 0.10, "v4_1_dist": 0.15, "v4_1_rl": 0.35, "v4_2_dist": 0.10, "v4_2_rl": 0.30}),
        ("soup_head_split", {"trunk": {"v4_0": 0.20, "v4_1_dist": 0.25, "v4_1_rl": 0.20, "v4_2_dist": 0.15, "v4_2_rl": 0.20},
                             "val_head": {"v4_0": 0.00, "v4_1_dist": 0.00, "v4_1_rl": 0.45, "v4_2_dist": 0.00, "v4_2_rl": 0.55}}),
    ]

    cand_net = JunqiNet.load_from_file(ckpts["v4_2_rl"], device=device)

    best_score = -1e9
    best_name = ""
    best_sd = None
    results = []

    for rname, weights in recipes:
        new_sd = {}
        for pn in sds["v4_0"].keys():
            if "num_batches_tracked" in pn:
                new_sd[pn] = sds["v4_2_rl"][pn].clone().long()
                continue
            is_vhead = pn.startswith(("val_conv", "val_bn", "val_fc", "scalar_fc"))
            wmap = weights["val_head" if is_vhead else "trunk"] if "trunk" in weights else weights
            acc = torch.zeros_like(sds["v4_0"][pn])
            for ck, cw in wmap.items():
                if cw > 0:
                    acc += float(cw) * sds[ck][pn]
            new_sd[pn] = acc
        cand_net.load_state_dict(new_sd, strict=True)
        recalibrate_bn(cand_net, bn_calib_states, device=device)

        vh_val = evaluate_value_health(cand_net, p1_val["x"], p1_val["y"], p1_val["v"], device=device)
        bv_res = eval_blunder_val(cand_net, b_val, device=device)
        # Selection strictly on validation splits (p1_val + blunder_val)
        val_ok = (not vh_val["collapse_warning"]) and vh_val["balanced_acc"] >= 0.46 and vh_val["auc"] >= 0.81
        sel = (
            (100.0 if val_ok else 0.0)
            + 50.0 * float(vh_val["auc"])
            + 30.0 * float(vh_val["balanced_acc"])
            - 20.0 * float(vh_val["mae"])
            - 0.6 * float(bv_res["mean_regret"])
            - 40.0 * float(bv_res["blunder_rate"])
        )
        row = {
            "recipe": rname,
            "p1_val": {
                "auc": round(float(vh_val["auc"]), 4),
                "balanced_acc": round(float(vh_val["balanced_acc"]), 4),
                "mae": round(float(vh_val["mae"]), 4),
                "collapse": bool(vh_val["collapse_warning"]),
            },
            "blunder_val": bv_res,
            "val_score": round(sel, 3),
        }
        results.append(row)
        print(f"[SWA-Val] {rname}: p1_val={row['p1_val']} | blunder_val={bv_res} | score={sel:.3f}", flush=True)
        if sel > best_score:
            best_score = sel
            best_name = rname
            best_sd = {k: v.detach().cpu().clone() for k, v in cand_net.state_dict().items()}

    cand_net.load_state_dict(best_sd, strict=True)
    out_path = "models/v4_2_swa_62ch_rail_attn.pt"
    cand_net.save(out_path)
    with open("reports/v4_2_swa_val_selection.json", "w", encoding="utf-8") as f:
        json.dump({"selected_recipe": best_name, "out_path": out_path, "candidates": results}, f, indent=2, ensure_ascii=False)
    print(f"[SWA-Done] Selected {best_name} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
